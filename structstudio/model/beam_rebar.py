"""The bars of a concrete beam, as a property of the beam itself (Design > Concrete Frame Design >
Beam Rebar, 2026-12-09).

A beam's bars are given span by span: a *span* is the part of a beam line between two supports,
a *cantilever* the part beyond the last one (:mod:`structstudio.model.beam_lines`).  Each frame
of a span carries the bars of the whole span (``Frame.rebar``, a :class:`SpanRebar`) - one
frame for most spans, several when a span is drawn in pieces; the data is kept along the frame's
own direction (``start``: the support at the frame's I end), so a frame drawn the other way
carries it mirrored, and a copied frame takes its bars with it.

A span has three zones - the start support, the midspan and the end support (a cantilever: one,
its whole length) - each a :class:`BeamZone` (top and bottom layers, stirrups).  What each end
of a span is follows from the structure (:func:`end_info`): a support that takes moment (the
beam goes on over it, is built into a column or wall, or sits on a fixed support) or a pinned
end (the beam's end released, a pinned support, or a girder carrying it - its torsion not
counted on); the user may set it otherwise.  The top bars at a support that takes moment reach
into the span by the typical details' rules; over a support where the beam goes on they are one
set of bars with the next span's (a support's two sides are checked to agree).

There are no rebar sets for beams any more: the *tag* (``label``) is a beam's name in the
drawings, shared by the spans with the same details (Auto Tag) or typed.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .base import q, qlist
from .reinforcement import (BeamZone, MIN_CLEAR, clear_rule, corner_sizes, layer_fit, layers_room, missing_data,
                            section_shape, set_lengths, lengths_text, zone_for)

SPAN_ZONES = ("start", "mid", "end")
ZONE_TITLES = {"start": "Start support", "mid": "Midspan", "end": "End support"}
CANTILEVER_TITLE = "Cantilever"
MOMENT, PINNED, FREE = "moment", "pinned", "free"
KIND_TITLES = {MOMENT: "moment", PINNED: "pinned", FREE: "free"}
# the closer stirrups at the supports: a zone of their own, apart from how far the top bars reach
STIRRUP_ZONES = [("2h", "2h from face (ACI 18.6.4.1)"), ("L/4", "L/4"), ("L/5", "L/5"), ("L/3", "L/3"),
                 ("bars", "= top bars"), ("custom", "Custom")]
STIRRUP_FRACTION = {"L/4": 0.25, "L/5": 0.2, "L/3": 1.0 / 3.0}
# how far the top bars over a support reach into the span (from the support's centre line): by
# the typical details (``auto``), a part of the span, or a length of your own
REACH_RULES = [("auto", "Typical (L/4 end, L/3 interior)"),
               ("L/4", "L/4"), ("0.3L", "0.3L"), ("L/3", "L/3"), ("L/5", "L/5"), ("custom", "Custom")]
REACH_FRACTION = {"L/4": 0.25, "0.3L": 0.3, "L/3": 1.0 / 3.0, "L/5": 0.2}
# where the extra bottom bars of the midspan stop: a part of the span from each support, as
# far as the top bars reach (as drawn before), or a length of your own
BOTTOM_CUT_RULES = [("L/8", "L/8"), ("0.15L", "0.15L"), ("L/5", "L/5"), ("L/10", "L/10"),
                    ("top", "= top bars"), ("custom", "Custom")]
BOTTOM_FRACTION = {"L/8": 0.125, "0.15L": 0.15, "L/5": 0.2, "L/10": 0.1}
# ACI 318-19 9.7.3.8.1: at least 1/3 of the largest positive moment bars run on along the bottom
# into a simple support, 1/4 into the other supports
BOTTOM_INTO_PINNED, BOTTOM_INTO_MOMENT = 1.0 / 3.0, 1.0 / 4.0


# (2026-12-15) the ends of a bar placed by hand: straight, or a hook bent 90 / 180 degrees - down,
# up or in (across, towards the middle of the beam); "" a direction: towards the middle of the
# depth (top bars down, bottom bars up)
HOOK_KINDS = [("", "Straight"), ("90", "90° hook"), ("180", "180° hook")]
HOOK_DIRS = [("", "Auto"), ("down", "Down"), ("up", "Up"), ("in", "In")]


@dataclass
class BeamBar:
    """(2026-12-15) A longitudinal bar of a beam placed by hand: its centre in the section
    (``y2`` up from mid-depth, ``y3`` across from the web's centre line - to the right seen along
    the frame; model length units), its size, and where it runs along the beam line:

    * ``zone`` "start" | "mid" | "end": placed in that section - it runs as far as that section's
      bars (a top bar - y2 > 0 - as the top bars of the zone, a bottom bar as its bottom bars);
    * ``zone`` "": its own length, ``start`` to ``end`` from the middle of its span along the
      frame (model length units) - on past a support into the next span if so long.

    Each end straight or hooked (``start_hook`` / ``end_hook``: "", "90", "180") and the hook's
    direction (``start_dir`` / ``end_dir``: "" auto, "down", "up", "in")."""

    y2: float = q("length", 0.0)
    y3: float = q("length", 0.0)
    size: str = ""
    zone: str = ""
    start: float = q("length", 0.0)
    end: float = q("length", 0.0)
    start_hook: str = ""
    end_hook: str = ""
    start_dir: str = ""
    end_dir: str = ""

    def flipped(self) -> "BeamBar":
        """The same bar seen from the other end of its span."""
        return BeamBar(self.y2, -self.y3, self.size, _FLIP.get(self.zone, self.zone), -self.end, -self.start,
                       self.end_hook, self.start_hook, self.end_dir, self.start_dir)

    def signature(self) -> tuple:
        own = not self.zone
        return (round(self.y2, 9), round(self.y3, 9), self.size, self.zone,
                round(self.start, 9) if own else 0.0, round(self.end, 9) if own else 0.0,
                self.start_hook, self.end_hook, self.start_dir if self.start_hook else "",
                self.end_dir if self.end_hook else "")

    def is_top(self) -> bool:
        return self.y2 >= 0.0

    def hook_dir(self, side: int) -> str:
        """The direction of the hook at end ``side`` (0 start, 1 end): its own, else towards the
        middle of the depth."""
        d = self.start_dir if side == 0 else self.end_dir
        return d or ("down" if self.is_top() else "up")


@dataclass
class BeamTie:
    """(2026-12-15) A stirrup / tie of a beam placed by hand: the centres of the bars it holds, in
    order (``y2`` up from mid-depth, ``y3`` across - as :class:`BeamBar`); ``closed``: a hoop round
    them (3 or more), else a cross tie from the first to the second (135-degree hooks).  Its
    ``size`` and ``spacing``; along the beam line as a bar placed by hand: at a section (``zone``:
    that section's stirrups' reach) or its own ``start`` / ``end`` from the middle of its span."""

    y2: List[float] = qlist("length", list)
    y3: List[float] = qlist("length", list)
    closed: bool = True
    size: str = ""
    spacing: float = q("length", 0.15)
    zone: str = ""
    start: float = q("length", 0.0)
    end: float = q("length", 0.0)

    def flipped(self) -> "BeamTie":
        return BeamTie(list(self.y2), [-v for v in self.y3], self.closed, self.size, self.spacing,
                       _FLIP.get(self.zone, self.zone), -self.end, -self.start)

    def signature(self) -> tuple:
        own = not self.zone
        return (tuple(round(v, 9) for v in self.y2), tuple(round(v, 9) for v in self.y3), self.closed, self.size,
                round(self.spacing, 9), self.zone, round(self.start, 9) if own else 0.0,
                round(self.end, 9) if own else 0.0)


@dataclass
class SpanRebar:
    """The bars of one span (or cantilever) of a beam line, along the frame that carries it.

    ``zones``: "start", "mid", "end" (a cantilever: "mid" only).  ``end_zone`` / ``support_zone``:
    how far the top bars reach from a support into the span, as a fraction of the span (the
    typical details: 0.25 L from a support at the end of the line, L/3 of the longer span from
    a support the beam goes on over).  ``start_kind`` / ``end_kind``: "" - as the structure
    gives it, or "moment" / "pinned" set by the user.  ``locked``: the bars are given (checked
    with them); unlocked - the span is to be designed, its bars kept aside."""

    long_material: str = ""
    tie_material: str = ""
    cover: float = q("length", 0.0)
    aggregate: float = q("length", 0.0)  # nominal maximum aggregate size (0: 20 mm assumed)
    cover_own: bool = False  # the cover overridden here (else the project's: rebar_defaults)
    corner_top: str = ""
    corner_bottom: str = ""
    zones: Dict[str, BeamZone] = field(default_factory=dict)
    end_zone: float = 0.25
    support_zone: float = 1.0 / 3.0
    start_kind: str = ""
    end_kind: str = ""
    locked: bool = True
    label: str = ""  # the tag: the beam's name in the drawings and reports
    tag_locked: bool = False
    # the zones of the stirrups at the supports (each zone's stirrup size, legs and spacing): a
    # rule of :data:`STIRRUP_ZONES` - apart from the reach of the top bars
    stirrup_zone: str = "2h"
    stirrup_len: float = q("length", 0.0)  # (stirrup_zone "custom": from the support's face)
    # how far the top bars reach from each support (:data:`REACH_RULES`; "custom": the length,
    # from the support's centre line) and where the extra bottom bars of the midspan stop
    # (:data:`BOTTOM_CUT_RULES`)
    start_reach: str = "auto"
    start_reach_len: float = q("length", 0.0)
    end_reach: str = "auto"
    end_reach_len: float = q("length", 0.0)
    bottom_cut: str = "L/8"
    bottom_cut_len: float = q("length", 0.0)
    # (2026-12-09) master sections and the sections that are the same as one: ``masters`` the
    # zones (keys as the zones') that others may follow; ``same_as`` zone -> "frame:zone" of
    # the master, that zone named as the master frame's own (start = its I end) - so it reads
    # the same whichever way either frame is drawn
    masters: List[str] = field(default_factory=list)
    same_as: Dict[str, str] = field(default_factory=dict)
    # (2026-12-15) the bars placed by hand (each its own place, length and ends), with the bars
    # of the sections
    hand_bars: List[BeamBar] = field(default_factory=list)
    # (2026-12-15) the 4 corner bars (2 top, 2 bottom, through the span) part of the sections'
    # 1st layers - off: the 1st layers are bars like the others (the corners placed by hand)
    corners: bool = True
    # (2026-12-15) the stirrups / ties placed by hand
    hand_ties: List[BeamTie] = field(default_factory=list)

    def zone(self, key: str) -> BeamZone:
        z = self.zones.get(key)
        if z is None:
            z = self.zones[key] = BeamZone()
        return z

    def flipped(self) -> "SpanRebar":
        """The same bars seen from the other end (start and end swapped)."""
        r = copy.deepcopy(self)
        z = dict(r.zones)
        r.zones = {}
        for k, v in z.items():
            r.zones[{"start": "end", "end": "start"}.get(k, k)] = v
        r.start_kind, r.end_kind = self.end_kind, self.start_kind
        r.start_reach, r.end_reach = self.end_reach, self.start_reach
        r.start_reach_len, r.end_reach_len = self.end_reach_len, self.start_reach_len
        r.masters = [_FLIP.get(k, k) for k in self.masters]
        r.same_as = {_FLIP.get(k, k): v for k, v in self.same_as.items()}  # (the master's own: as is)
        r.hand_bars = [b.flipped() for b in self.hand_bars]
        r.hand_ties = [t.flipped() for t in self.hand_ties]
        return r

    def signature(self) -> tuple:
        """What the bars are (for comparing the details of two spans)."""
        return (self.long_material, self.tie_material, round(self.cover, 9), round(self.aggregate, 9),
                tuple(corner_sizes(self)),
                tuple((k, self.zones[k].signature()) for k in sorted(self.zones) if not self.zones[k].is_empty()),
                round(self.end_zone, 9), round(self.support_zone, 9), self.stirrup_zone,
                round(self.stirrup_len, 9) if self.stirrup_zone == "custom" else 0.0,
                self.start_reach, round(self.start_reach_len, 9) if self.start_reach == "custom" else 0.0,
                self.end_reach, round(self.end_reach_len, 9) if self.end_reach == "custom" else 0.0,
                self.bottom_cut, round(self.bottom_cut_len, 9) if self.bottom_cut == "custom" else 0.0) + \
            ((tuple(sorted(b.signature() for b in self.hand_bars)),) if self.hand_bars else ()) + \
            (() if self.corners else ("no corner bars",)) + \
            ((tuple(sorted(t.signature() for t in self.hand_ties)),) if self.hand_ties else ())


REBAR_SPAN_TYPES = (BeamBar, BeamTie, SpanRebar)


# ------------------------------------------------------------------------------- spans
@dataclass
class Span:
    """Segment ``index`` of beam line ``line``: its frames, kind (span | cantilever) and length."""

    line: object
    index: int

    @property
    def segment(self):
        return self.line.segments[self.index]

    @property
    def kind(self) -> str:
        return self.segment.kind

    @property
    def frames(self) -> List[str]:
        return self.line.segment_frames(self.index)

    @property
    def length(self) -> float:
        return self.segment.length

    def key(self) -> tuple:
        return (self.line.frames[0], self.index)


def spans_of(model, frames: Sequence[str], lines=None) -> Tuple[List[Span], List[str]]:
    """The spans holding ``frames`` (each once, in line order) and the frames that are in none
    (not a beam, or a beam line with no support)."""
    from .beam_lines import beam_lines
    lines = beam_lines(model, frames) if lines is None else lines
    out, seen, lost = [], set(), []
    by_frame = {}
    for ln in lines:
        for f in ln.frames:
            by_frame[f] = ln
    for f in frames:
        ln = by_frame.get(f)
        k = ln.segment_index(f) if ln is not None else -1
        if k < 0:
            lost.append(f)
            continue
        if (id(ln), k) not in seen:
            seen.add((id(ln), k))
            out.append(Span(ln, k))
    order = {id(ln): i for i, ln in enumerate(lines)}
    out.sort(key=lambda s: (order.get(id(s.line), 0), s.index))
    return out, lost


def _forward(model, line, frame: str) -> bool:
    i = line.frames.index(frame)
    return model.frames[frame].point_i == line.points[i]


_FLIP = {"start": "end", "end": "start"}


def zone_ref(model, span: Span, zk: str) -> str:
    """The name of zone ``zk`` (along the line) of ``span`` as a master: "frame:zone", the zone
    as its first frame's own."""
    f = span.frames[0]
    return f"{f}:{zk if _forward(model, span.line, f) else _FLIP.get(zk, zk)}"


def resolve_ref(model, line, ref: str):
    """(span, zone along ``line``) a master's name points at on ``line``, or None."""
    f, _, zk = str(ref).partition(":")
    if f not in getattr(line, "frames", []) or not zk:
        return None
    for i in range(len(line.segments)):
        sp = Span(line, i)
        if f in sp.frames:
            return sp, (zk if _forward(model, line, f) else _FLIP.get(zk, zk))
    return None


def follow_masters(model, line) -> List[str]:
    """Every span of ``line`` whose section is the same as a master takes the master's bars; a
    link to a section that is no longer a master is dropped (the bars kept).  The spans changed
    (titles)."""
    changed = []
    for i in range(len(line.segments)):
        sp = Span(line, i)
        r = read_span(model, sp)
        if r is None or not r.same_as:
            continue
        hit = False
        for zk, ref in list(r.same_as.items()):
            got = resolve_ref(model, line, ref)
            mr = read_span(model, got[0]) if got else None
            if got is None or mr is None or got[1] not in mr.masters or got[1] not in mr.zones:
                del r.same_as[zk]
                hit = True
                continue
            want = mr.zones[got[1]]
            if zk not in r.zones or r.zones[zk].signature() != want.signature():
                r.zones[zk] = copy.deepcopy(want)
                hit = True
        if hit:
            write_span(model, sp, r)
            changed.append(span_title(model, sp))
    return changed


def read_span(model, span: Span) -> Optional[SpanRebar]:
    """The bars of ``span`` along its line (from its first frame with bars), or None."""
    for f in span.frames:
        r = getattr(model.frames[f], "rebar", None)
        if r is not None:
            return copy.deepcopy(r) if _forward(model, span.line, f) else r.flipped()
    return None


def write_span(model, span: Span, r: Optional[SpanRebar]) -> None:
    """Every frame of ``span`` carries ``r`` (given along the line; None: no bars - designed)."""
    for f in span.frames:
        fr = model.frames[f]
        if r is None:
            fr.rebar = None
        else:
            fr.rebar = copy.deepcopy(r) if _forward(model, span.line, f) else r.flipped()


def span_title(model, span: Span) -> str:
    fr = span.frames
    name = fr[0] if len(fr) == 1 else f"{fr[0]} ... {fr[-1]}"
    return ("Cantilever " if span.kind == "cantilever" else "Span ") + name


# ---------------------------------------------------------------- what each end of a span is
def _released(fr, point: str) -> bool:
    """The beam's end at ``point`` is released for its major moment (M3, no spring)."""
    if fr.point_i == point:
        rel, spring = fr.releases_i, fr.fixity_i_rot
    elif fr.point_j == point:
        rel, spring = fr.releases_j, fr.fixity_j_rot
    else:
        return False
    return bool(rel and len(rel) > 5 and rel[5]) and not (spring and len(spring) > 2 and spring[2] > 0)


def _what_holds(model, point: str, line_frames) -> Tuple[str, str]:
    """(kind, name) of a column / wall at ``point`` - for the reason given."""
    for n, f in model.frames.items():
        if f.type == "Column" and point in (f.point_i, f.point_j):
            return "column", n
    for n, a in model.areas.items():
        if a.type == "Wall" and point in a.points:
            return "wall", n
    return "", ""


def _girder_at(model, point: str, line_frames) -> str:
    for n, f in model.frames.items():
        if f.type == "Beam" and n not in line_frames and point in (f.point_i, f.point_j):
            return n
    return ""


def _rotation_fixed(model, line, point: str) -> bool:
    """A restraint at ``point`` holds the rotation the line bends about (horizontal, across it)."""
    p = model.points.get(point)
    r = tuple(p.restraints or ()) if p is not None else ()
    if len(r) < 5:
        return False
    a, b = model.points.get(line.points[0]), model.points.get(line.points[-1])
    ux, uy = (b.x - a.x, b.y - a.y) if a is not None and b is not None else (1.0, 0.0)
    n = math.hypot(ux, uy) or 1.0
    ax, ay = -uy / n, ux / n  # (the axis the beam bends about)
    return (abs(ax) < 1e-6 or bool(r[3])) and (abs(ay) < 1e-6 or bool(r[4]))


def end_info(model, span: Span, r: Optional[SpanRebar] = None) -> List[dict]:
    """What the two ends of ``span`` are, along its line: [start, end], each {"kind": moment |
    pinned | free, "why": the reason, "auto": the kind the structure gives, "auto_why",
    "support": the beam_lines Support or None, "next": the span beyond the support or None}."""
    ln, k = span.line, span.index
    g = ln.segments[k]
    sup = {round(s.station, 9): s for s in ln.supports}
    frames = span.frames
    mine = set(ln.frames)
    out = []
    for side, station in ((0, g.start), (1, g.end)):
        s = sup.get(round(station, 9))
        info = {"support": s, "next": None}
        if s is None:
            info.update(kind=FREE, why="cantilever tip", auto=FREE, auto_why="cantilever tip")
            out.append(info)
            continue
        f = frames[0] if side == 0 else frames[-1]
        point = s.point
        j = k - 1 if side == 0 else k + 1
        nxt = Span(ln, j) if 0 <= j < len(ln.segments) and \
            abs((ln.segments[j].end if side == 0 else ln.segments[j].start) - station) < 1e-9 else None
        info["next"] = nxt
        if g.kind == "cantilever":
            kind, why = MOMENT, "cantilever support"
        elif _released(model.frames[f], point):
            kind, why = PINNED, f"{f} released for moment (M3)"
        elif nxt is not None and not _released(model.frames[(nxt.frames[-1] if side == 0 else nxt.frames[0])], point):
            kind = MOMENT
            why = ("continues into cantilever " if nxt.kind == "cantilever" else
                   "continues into ") + nxt.frames[0 if side == 1 else -1]
        elif s.kind in ("column", "wall"):
            what, name = _what_holds(model, point, mine)
            kind, why = MOMENT, (f"built into {what} {name}" if name else f"built into a {s.kind}")
        elif s.kind == "restraint":
            if _rotation_fixed(model, ln, point):
                kind, why = MOMENT, f"fixed support {point}"
            else:
                kind, why = PINNED, f"pinned support {point}"
        else:
            gname = _girder_at(model, point, mine)
            kind, why = PINNED, (f"rests on girder {gname} (simple support)" if gname
                                 else "rests on a beam (simple support)")
        # (from the model only - its releases, restraints and supports; set there, not here)
        info.update(auto=kind, auto_why=why, kind=kind, why=why)
        out.append(info)
    return out


def zone_layout(model, span: Span, r: Optional[SpanRebar] = None, ends=None) -> List[Tuple[str, float, float]]:
    """[(zone, start station, end station)] of ``span`` along its line: a cantilever one zone
    (all of it); a span its start support, midspan and end support - the top bars reaching
    ``end_zone`` x L from a support at the end of the line or a pinned end, ``support_zone`` x
    the longer of the two spans from a support the beam goes on over, and the greater of
    ``support_zone`` x L and the cantilever's length from the support of a cantilever (the two
    reaches shared in proportion where they would meet)."""
    g = span.segment
    if g.kind == "cantilever":
        return [("mid", g.start, g.end)]
    ends = ends or end_info(model, span, r)
    ez = r.end_zone if r is not None else 0.25
    sz = r.support_zone if r is not None else 1.0 / 3.0
    L = g.length

    def reach(info, rule="auto", length=0.0):
        if rule == "custom" and length > 0:
            return min(length, L)
        if rule in REACH_FRACTION:
            return REACH_FRACTION[rule] * L
        nxt = info["next"]
        if info["kind"] != MOMENT or nxt is None:
            return ez * L
        if nxt.kind == "cantilever":
            return min(max(sz * L, nxt.length), L)
        return min(sz * max(L, nxt.length), 0.5 * L)
    if r is not None:
        ra = reach(ends[0], r.start_reach, r.start_reach_len)
        rb = reach(ends[1], r.end_reach, r.end_reach_len)
    else:
        ra, rb = reach(ends[0]), reach(ends[1])
    if ra + rb > L:
        ra, rb = L * ra / (ra + rb), L * rb / (ra + rb)
    out = [("start", g.start, g.start + ra)]
    if L - ra - rb > 1e-9:
        out.append(("mid", g.start + ra, g.end - rb))
    out.append(("end", g.end - rb, g.end))
    return out


def stirrup_layout(model, span: Span, r: Optional[SpanRebar] = None, faces=(0.0, 0.0),
                   ends=None) -> List[Tuple[str, float, float]]:
    """[(zone, start station, end station)] of the stirrups of ``span`` along its line - the
    zones of the closer stirrups at its supports by their own rule (``r.stirrup_zone``): 2h
    from the support's face (``faces``: the half widths of the two supports along the line, line
    units; h the span's depth), a fraction of the span from the support, or as far as the top
    bars reach; a cantilever one zone (shared in proportion where two would meet)."""
    g = span.segment
    if g.kind == "cantilever":
        return [("mid", g.start, g.end)]
    from .seismic import seismic_on
    if not seismic_on(model):  # (no seismic detailing: each section's stirrups over its own zone)
        return zone_layout(model, span, r, ends)
    rule = r.stirrup_zone if r is not None else "2h"
    if rule not in STIRRUP_FRACTION and rule not in ("2h", "custom"):
        return zone_layout(model, span, r, ends)
    L = g.length
    if rule == "custom":
        la, lb = faces[0] + r.stirrup_len, faces[1] + r.stirrup_len
    elif rule == "2h":
        sec = model.frame_sections.get(model.frames[span.frames[0]].section)
        h = (sec.t3 or 0.0) if sec is not None else 0.0
        la, lb = faces[0] + 2 * h, faces[1] + 2 * h
    else:
        la = lb = STIRRUP_FRACTION[rule] * L
    if la + lb > L:
        la, lb = L * la / (la + lb), L * lb / (la + lb)
    out = [("start", g.start, g.start + la)]
    if L - la - lb > 1e-9:
        out.append(("mid", g.start + la, g.end - lb))
    out.append(("end", g.end - lb, g.end))
    return out


def bottom_layout(model, span: Span, r: Optional[SpanRebar] = None, ends=None) -> List[Tuple[str, float, float]]:
    """[(zone, start station, end station)] of the bottom bars of ``span``: the midspan's
    bottom bars between the cut-offs (``r.bottom_cut`` from each support's centre line), the
    supports' bottom bars from there to the support - apart from the top bars' reach; a
    cantilever one zone."""
    g = span.segment
    if g.kind == "cantilever":
        return [("mid", g.start, g.end)]
    rule = r.bottom_cut if r is not None else "L/8"
    if rule == "top" or (rule == "custom" and not (r is not None and r.bottom_cut_len > 0)):
        return zone_layout(model, span, r, ends)
    L = g.length
    c = min(r.bottom_cut_len, 0.45 * L) if rule == "custom" else BOTTOM_FRACTION.get(rule, 0.125) * L
    return [("start", g.start, g.start + c), ("mid", g.start + c, g.end - c), ("end", g.end - c, g.end)]


def zone_keys(span: Span) -> List[str]:
    return ["mid"] if span.kind == "cantilever" else list(SPAN_ZONES)


def facing_zone(span: Span, side: int) -> str:
    """The zone of ``span`` at its end ``side`` (0 start, 1 end) - its top bars are the support's."""
    return "mid" if span.kind == "cantilever" else ("start" if side == 0 else "end")


# ---------------------------------------------------------------------------- the checks
def _area(layers, sizes) -> float:
    return sum(b.area(sizes) for b in layers)


def span_fit_problems(model, r: SpanRebar, section: str, keys=None, titles=None) -> List[str]:
    """Where the bars of ``r`` do not fit ``section`` (depth: the layers; width: each layer's
    clear gaps) - one line per zone and layer."""
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    shape = section_shape(model, section)
    if shape is None or "b" not in shape:
        return []

    def d(sz):
        return sizes[sz].diameter * L if sz in sizes else 0.0
    cover = r.cover * L
    out = []
    for key in (keys or [k for k in SPAN_ZONES if k in r.zones]):
        z = r.zones.get(key)
        if z is None or z.is_empty():
            continue
        title = (titles or {}).get(key, ZONE_TITLES.get(key, key)).lower()
        tl, bl = z.top_layers(), z.bottom_layers()
        ok, room = layers_room(shape["h"], cover, d(z.stirrup_size), [max(b.diameters(d)) for b in tl if b.total()],
                               [max(b.diameters(d)) for b in bl if b.total()])
        if not ok:
            out.append(f"{section}: {title} - layers do not fit in the depth "
                       f"({float(f'{-room * 1000:.3g}'):g} mm over)")
        for side, lst in (("top", tl), ("bottom", bl)):
            for i, layer in enumerate(lst):
                if not layer.total():
                    continue
                fits, gap, need = layer_fit(shape["b"], cover, d(z.stirrup_size), layer.diameters(d), r.aggregate * L)
                if not fits:
                    where = side if i == 0 else f"{side} layer {i + 1}"
                    out.append(f"{section}: {title} {where} {layer.text()} - clear gap "
                               f"{float(f'{max(gap, 0) * 1000:.3g}'):g} mm < {float(f'{need * 1000:.3g}'):g} mm "
                               f"({clear_rule('Beam', r.aggregate * L)})")
    return out


def span_leg_problems(model, r: SpanRebar, section: str, keys=None) -> List[str]:
    """(2026-12-09) The zones whose stirrup has more legs than middle bars to hang them on (the
    1st top and bottom layers, one above the other: ``leg_bars``)."""
    from .reinforcement import layer_xs, leg_bars, legs_problem
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    shape = section_shape(model, section)
    if shape is None or "b" not in shape:
        return []

    def d(sz):
        return sizes[sz].diameter * L if sz in sizes else 0.0
    out = []
    for key in (keys or [k for k in SPAN_ZONES if k in r.zones]):
        z = r.zones.get(key)
        if z is None or z.is_empty() or z.stirrup_legs <= 2:
            continue
        tl, bl = z.top_layers(), z.bottom_layers()
        t1 = tl[0].diameters(d) if tl else []
        pairs = leg_bars(shape["b"], r.cover * L, d(z.stirrup_size), t1, bl[0].diameters(d) if bl else [])
        xs1 = layer_xs(shape["b"], r.cover * L, d(z.stirrup_size), t1) if t1 else [0.0]
        p = legs_problem(z.stirrup_legs, pairs, xs1[0], xs1[-1])
        if p:
            out.append(f"{section}: {ZONE_TITLES.get(key, key).lower()} - {p}")
    return out


def bottom_into_support(model, r: SpanRebar, ends) -> List[str]:
    """The ends whose bottom bars are fewer than ACI 318-19 9.7.3.8.1 asks of the midspan's
    (1/3 into a pinned support, 1/4 into one that takes moment) - one line each."""
    sizes = model.rebar_sizes
    mid = r.zones.get("mid")
    if mid is None:
        return []
    need_of = _area(mid.bottom_layers(), sizes)
    out = []
    for side, key in ((0, "start"), (1, "end")):
        z = r.zones.get(key)
        if z is None or not need_of or ends[side]["kind"] == FREE:
            continue
        frac = BOTTOM_INTO_PINNED if ends[side]["kind"] == PINNED else BOTTOM_INTO_MOMENT
        have = _area(z.bottom_layers(), sizes)
        if have < frac * need_of * (1 - 1e-9):
            out.append(f"{ZONE_TITLES[key].lower()}: bottom {z.bottom_text() or 'none'} is less than "
                       f"{'1/3' if frac > 0.3 else '1/4'} of the midspan's {mid.bottom_text()} "
                       f"(ACI 318-19 9.7.3.8.1: into a {'simple' if frac > 0.3 else 'continuous'} support)")
    return out


def support_mismatch(model, span: Span, r: SpanRebar, ends) -> List[Tuple[str, str]]:
    """The supports that take moment where the next span's top bars differ from ``span``'s: the
    top bars over a support are one set of bars - [(the next span's first frame, what)]."""
    out = []
    for side in (0, 1):
        info = ends[side]
        nxt = info["next"]
        if info["kind"] != MOMENT or nxt is None:
            continue
        o = read_span(model, nxt)
        if o is None:
            continue
        mine = r.zones.get(facing_zone(span, side))
        theirs = o.zones.get(facing_zone(nxt, 1 - side))
        a = tuple(b.signature() for b in mine.top_layers()) if mine is not None else ()
        b = tuple(b.signature() for b in theirs.top_layers()) if theirs is not None else ()
        if a != b:
            out.append((nxt.frames[0], f"top bars {mine.top_text() if mine else '-'} here, "
                                       f"{theirs.top_text() if theirs else '-'} in {span_title(model, nxt)}"))
    return out


def span_problems(model, lines=None) -> List[tuple]:
    """The problems of the beams' bars: (severity, code, message, [frames]) - bars over a span
    that differ between its frames, the two sides of a support that differ, bars that do not
    fit, bottom bars into a support short of ACI 318-19 9.7.3.8.1, data missing, bars on a
    beam that is not concrete."""
    from .beam_lines import beam_lines
    from .reinforcement import is_concrete_frame
    have = [n for n, f in model.frames.items() if isinstance(getattr(f, "rebar", None), SpanRebar)]
    if not have:
        return []
    out = []
    for n in have:
        f = model.frames[n]
        if f.type != "Beam":
            out.append(("warning", "REBAR_NOT_BEAM", f"{f.type} {n} carries beam bars: only beams take them "
                                                    "(Remove Rebar from Selection)", [n]))
        elif not is_concrete_frame(model, n):
            out.append(("warning", "REBAR_SET_NOT_CONCRETE", f"Beam {n} carries bars but its section {f.section} is "
                                                            "not concrete", [n]))
    lines = beam_lines(model, have) if lines is None else lines
    spans, lost = spans_of(model, [n for n in have if model.frames[n].type == "Beam"], lines)
    for n in lost:
        out.append(("warning", "REBAR_NO_SPAN", f"Beam {n} carries bars but is in no span (its beam line has no "
                                               "support)", [n]))
    seen_pairs = set()
    for sp in spans:
        frames = sp.frames
        r = read_span(model, sp)
        title = span_title(model, sp)
        # one set of bars over the span: every frame the same
        sigs = set()
        for f in frames:
            x = model.frames[f].rebar
            if x is None:
                sigs.add(None)
            else:
                sigs.add((x if _forward(model, sp.line, f) else x.flipped()).signature())
        if len(sigs) > 1:
            out.append(("warning", "REBAR_SPAN_MISMATCH",
                        f"{title}: its frames carry different bars (or some none) - a span has one set of bars "
                        f"(Beam Rebar on the span gives them to all its frames)", frames))
        if r is None:
            continue
        ends = end_info(model, sp, r)
        lack = missing_data("Beam", r, model.materials)
        if lack:
            out.append(("warning", "REBAR_SET_INCOMPLETE", f"{title}: no {', '.join(lack)}", frames))
        for sz in sorted({s for z in r.zones.values() for s in z.sizes()} | {r.corner_top, r.corner_bottom} - {""}):
            if sz not in model.rebar_sizes:
                out.append(("warning", "REBAR_MARK_SIZE", f"{title}: bar size {sz} is not defined (Define > "
                                                          "Reinforcing Bar Sizes)", frames))
        for sec in sorted({model.frames[f].section for f in frames}):
            for p in span_fit_problems(model, r, sec, zone_keys(sp)):
                out.append(("warning", "REBAR_BARS_DONT_FIT", f"{title}: the bars do not fit - {p}", frames))
            for p in span_leg_problems(model, r, sec, zone_keys(sp)):
                out.append(("warning", "REBAR_STIRRUP_LEGS", f"{title}: {p}", frames))
            from .seismic import span_seismic_problems
            for p in span_seismic_problems(model, sp, r, sec):
                out.append(("warning", "REBAR_SEISMIC_SPACING", f"{title}: {p}", frames))
        if sp.kind == "span":
            for p in bottom_into_support(model, r, ends):
                out.append(("warning", "REBAR_BOTTOM_INTO_SUPPORT", f"{title}: {p}", frames))
        for p in corner_hold_problems(model, sp, r):
            out.append(("warning", "REBAR_STIRRUP_CORNER", f"{title}: {p}", frames))
        if r.hand_bars:  # (2026-12-15: the bars placed by hand - each line once, by the span they belong to)
            for _key, fr, msg in hand_bar_problems(model, sp.line):
                if _key == sp.key():
                    out.append(("warning", "REBAR_HAND_BAR", msg, fr))
        if r.hand_ties:
            for _key, fr, msg in hand_tie_problems(model, sp.line):
                if _key == sp.key():
                    out.append(("warning", "REBAR_HAND_TIE", msg, fr))
        for nxt_first, what in support_mismatch(model, sp, r, ends):
            pair = tuple(sorted((frames[0], nxt_first)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            out.append(("warning", "REBAR_SUPPORT_MISMATCH",
                        f"{title}: over the support the top bars differ from the next span's ({what}) - they "
                        f"are one set of bars", frames + [nxt_first]))
    return out


# ----------------------------------------------------------------------- copying the bars
def same_size(model, a: str, b: str) -> bool:
    """Frame sections ``a`` and ``b`` are of one size (the same shape and dimensions)."""
    sa, sb = model.frame_sections.get(a), model.frame_sections.get(b)
    if sa is None or sb is None:
        return False
    if a == b:
        return True
    dims = ("t3", "t2", "tf", "tw")
    return sa.shape == sb.shape and all(abs((getattr(sa, d, 0) or 0) - (getattr(sb, d, 0) or 0)) < 1e-9 for d in dims)


def copy_to_spans(model, source: Span, targets: Sequence[Span]) -> dict:
    """The bars of ``source`` given to each of ``targets`` of the same section size - mirrored
    when its ends match the target's better that way (a continuous end to a continuous end);
    {"done": [(span, mirrored, [ends that differ])], "skipped": [(span, why)]}."""
    from .reinforcement import not_concrete_reason
    r = read_span(model, source)
    out = {"done": [], "skipped": []}
    if r is None:
        return out
    src_sec = model.frames[source.frames[0]].section
    src_ends = [e["kind"] for e in end_info(model, source, r)]
    for t in targets:
        if t.key() == source.key():
            continue
        secs = {model.frames[f].section for f in t.frames}
        why = next((w for w in (not_concrete_reason(model, f) for f in t.frames) if w), "")
        if why:  # (before anything is written: a steel or aluminium member never gets bars, CD07)
            out["skipped"].append((t, why))
            continue
        if not all(same_size(model, src_sec, s) for s in secs):
            out["skipped"].append((t, f"another size ({', '.join(sorted(secs))}; the bars are of {src_sec})"))
            continue
        if t.kind != source.kind:
            out["skipped"].append((t, f"a {t.kind}, the bars are of a {source.kind}"))
            continue
        auto = [e["auto"] for e in end_info(model, t)]
        plain = sum(a == b for a, b in zip(src_ends, auto))
        mirror = sum(a == b for a, b in zip(src_ends[::-1], auto))
        flip = mirror > plain
        rr = r.flipped() if flip else copy.deepcopy(r)
        rr.masters, rr.same_as = [], {}  # (masters and links are of the source's own line)
        # (2026-12-15) a bar placed by hand with its own length: each end kept as far from the
        # support it is nearer to as it was (a span of another length)
        Ls, Lt = source.length, t.length
        if abs(Ls - Lt) > 1e-9:
            for b in rr.hand_bars:
                if not b.zone:
                    b.start, b.end = (_keep_from_support(b.start, Ls, Lt), _keep_from_support(b.end, Ls, Lt))
        rr.start_kind = rr.end_kind = ""  # (the ends: as the target's structure gives them)
        rr.label, rr.tag_locked = "", False
        write_span(model, t, rr)
        ends = (src_ends[::-1] if flip else src_ends)
        diff = [("start" if i == 0 else "end") + f" ({KIND_TITLES[auto[i]]} here, {KIND_TITLES[ends[i]]} in the "
                                                 f"source)" for i in (0, 1) if ends[i] != auto[i]]
        out["done"].append((t, flip, diff))
    return out


def _keep_from_support(x: float, Ls: float, Lt: float) -> float:
    """A place ``x`` from the middle of a span ``Ls`` long, at the same distance from the support
    it is nearer to in a span ``Lt`` long."""
    if x <= 0:
        return (x + Ls / 2) - Lt / 2
    return Lt / 2 - (Ls / 2 - x)


# ----------------------------------------------------------------------------- the tags
def auto_tag_spans(model, prefix: str = "B", by_floor: bool = False, first_floor: int = 1,
                   used: Optional[set] = None) -> int:
    """The tags of the beams for the drawings: the spans with the same details - one section
    size, the same ends and the same bars - share one; B1, B2 ... from the smallest section up
    (then the least steel, then the place); ``by_floor``: a run per floor with its number in
    front.  Locked tags are kept and given to the spans with the same details.  The number of
    spans whose tag changed."""
    from .beam_lines import beam_lines
    have = [n for n, f in model.frames.items() if getattr(f, "rebar", None) is not None and f.type == "Beam"]
    if not have:
        return 0
    lines = beam_lines(model, have)
    spans, _lost = spans_of(model, have, lines)
    stories = sorted(model.stories.values(), key=lambda st: st.elevation)
    floor_of = {st.name: first_floor + i for i, st in enumerate(stories)}
    sizes = model.rebar_sizes
    info = []
    for sp in spans:
        r = read_span(model, sp)
        if r is None:
            continue
        sec = model.frame_sections.get(model.frames[sp.frames[0]].section)
        dims = (sec.shape, round(sec.t3 or 0, 9), round(sec.t2 or 0, 9), round(sec.tw or 0, 9),
                round(sec.tf or 0, 9)) if sec is not None else ("",)
        area = (sec.t2 or 0) * (sec.t3 or 0) if sec is not None else 0.0
        ends = tuple(e["kind"] for e in end_info(model, sp, r))
        st = model.frames[sp.frames[0]].story
        floor = floor_of.get(st) if by_floor else None
        steel = sum(_area(z.top_layers() + z.bottom_layers(), sizes) for z in r.zones.values())
        p = model.points.get(sp.line.points[0])
        place = (round(p.z, 6), round(p.y, 6), round(p.x, 6)) if p is not None else (0, 0, 0)
        # (a span seen from either end is the same detail)
        sig = min(r.signature() + (ends,), r.flipped().signature() + (ends[::-1],))
        info.append((sp, r, dims, area, steel, place, floor, (sp.kind,) + sig))
    info.sort(key=lambda t: (t[6] or 0, t[3], t[2], t[4], t[5]))
    groups: List[list] = []
    for t in info:
        for g in groups:
            h = g[0]
            if h[2] == t[2] and h[6] == t[6] and h[7] == t[7]:
                g.append(t)
                break
        else:
            groups.append([t])
    used = set(used or ())
    used |= {t[1].label for t in info if t[1].tag_locked and t[1].label}
    counters: Dict[str, int] = {}
    changed = 0
    for g in groups:
        locked = [t[1].label for t in g if t[1].tag_locked and t[1].label]
        if locked:
            tag = locked[0]
        else:
            head = f"{g[0][6]}{prefix}" if g[0][6] is not None else prefix
            i = counters.get(head, 1)
            while f"{head}{i}" in used:
                i += 1
            tag = f"{head}{i}"
            counters[head] = i + 1
            used.add(tag)
        for sp, r, *_rest in g:
            if r.tag_locked or r.label == tag:
                continue
            r.label = tag
            write_span(model, sp, r)
            changed += 1
    return changed


def tag_conflicts(model, lines=None) -> List[Tuple[str, List[str]]]:
    """Tags given to spans whose details differ: [(tag, [first frame of each span])]."""
    from .beam_lines import beam_lines
    have = [n for n, f in model.frames.items() if getattr(f, "rebar", None) is not None and f.type == "Beam"]
    if not have:
        return []
    spans, _ = spans_of(model, have, beam_lines(model, have) if lines is None else lines)
    by: Dict[str, dict] = {}
    for sp in spans:
        r = read_span(model, sp)
        if r is None or not r.label:
            continue
        sec = model.frames[sp.frames[0]].section
        sig = (sec, min(r.signature(), r.flipped().signature()))
        by.setdefault(r.label, {}).setdefault(sig, []).append(sp.frames[0])
    return [(tag, [f for fs in d.values() for f in fs]) for tag, d in sorted(by.items()) if len(d) > 1]


# ------------------------------------------------------------- the beams' bars in a table
def span_rows(model) -> List[dict]:
    """A row for each span with bars, in line order: kind (Beam), the frames, tag, locked, story,
    section, length, the two ends, the three zones (top / bottom, stirrups) and the development
    / lap lengths."""
    from .beam_lines import beam_lines
    have = [n for n, f in model.frames.items() if getattr(f, "rebar", None) is not None and f.type == "Beam"]
    if not have:
        return []
    L = model.units.factor("length")
    spans, _ = spans_of(model, have, beam_lines(model, have))
    rows = []
    for sp in spans:
        r = read_span(model, sp)
        if r is None:
            continue
        ends = end_info(model, sp, r)
        secs = sorted({model.frames[f].section for f in sp.frames})
        row = {"kind": "Beam", "span": span_title(model, sp), "frames": sp.frames, "tag": r.label,
               "locked": bool(r.locked), "story": str(model.frames[sp.frames[0]].story or ""),
               "sections": ", ".join(secs), "length": sp.length * L,
               "ends": " / ".join(KIND_TITLES[e["kind"]] for e in ends)}
        for key in SPAN_ZONES:
            z = r.zones.get(key) if (sp.kind == "span" or key == "mid") else None
            if z is None:
                row[key] = ""
                continue
            spc = z.stirrup_spacing * L * 1000.0
            row[key] = (f"T {z.top_text() or '-'}; B {z.bottom_text() or '-'}; "
                        f"{z.stirrup_legs}L-{z.stirrup_size}@{spc:.0f}")
        row["lap"] = lengths_text(set_lengths(model, "Beam", r, secs), 1000.0, "mm", "Beam")
        rows.append(row)
    return rows


# ---------------------------------------------------- the beam rebar sets of earlier versions
def convert_beam_sets(model) -> dict:
    """Beam rebar sets (before 2026-12-09) become the bars of each span they were on: every
    span of a set gets the set's bars at its positions (its start support, midspan, end
    support; a cantilever the cantilever's), materials, cover, reaches, status and tag - no bar
    is changed.  The beams then carry no set and the beam sets are removed.  {"spans": number
    converted, "sets": [names], "left": [frames of a set in no span - their set kept]}."""
    from .beam_lines import beam_lines
    from .reinforcement import segment_tags
    table = model.design.beam_reinforcement
    users = [n for n, f in model.frames.items() if f.reinforcement and f.type != "Column"]
    out = {"spans": 0, "sets": sorted(table), "left": []}
    if not table and not users:
        return out
    lines = beam_lines(model, users) if users else []
    done = set()
    for ln in lines:
        tags = segment_tags(model.frames, ln)
        parts = ln.zones_of(lambda i: ((table[tags[i]].end_zone, table[tags[i]].support_zone)
                                       if tags[i] in table else (0.25, 1.0 / 3.0)))
        for k, g in enumerate(ln.segments):
            name = tags[k]
            sr = table.get(name) if name else None
            sp = Span(ln, k)
            done |= set(sp.frames)
            if sr is None:
                continue
            r = SpanRebar(long_material=sr.long_material, tie_material=sr.tie_material, cover=sr.cover,
                          aggregate=sr.aggregate, corner_top=sr.corner_top, corner_bottom=sr.corner_bottom,
                          end_zone=sr.end_zone, support_zone=sr.support_zone, locked=sr.locked, label=sr.label,
                          tag_locked=sr.tag_locked, stirrup_zone="bars",  # (its stirrups as they were drawn)
                          bottom_cut="top")  # (and its bottom bars)
            sec = model.frames[sp.frames[0]].section
            for pos, a, b, kk in parts:
                if kk != k:
                    continue
                z = zone_for(sr, pos, sec)
                if z is None:
                    continue
                if g.kind == "cantilever":
                    key = "mid"
                elif pos in ("mid", "mid_int"):
                    key = "mid"
                elif abs(a - g.start) < 1e-9:
                    key = "start"
                else:
                    key = "end"
                r.zones[key] = copy.deepcopy(z)
            write_span(model, sp, r)
            out["spans"] += 1
    for n in users:
        if n in done:
            model.frames[n].reinforcement = None
        else:
            out["left"].append(n)
    kept = {model.frames[n].reinforcement for n in out["left"]}
    for name in list(table):
        if name not in kept:
            del table[name]
    from .rebar_defaults import mark_own_covers
    mark_own_covers(model, done)  # (a set's cover other than the project's: the beams' own)
    return out


# --------------------------------------------------------------------- for the elevation
def grid_crossings(model, line) -> List[Tuple[float, str]]:
    """[(station, name)] where the model's grid lines cross ``line`` in plan (straight grid
    lines; the line taken from its first to its last point), in line order."""
    from .grids import _segment_crossing, grid_geometry
    pts = [model.points.get(p) for p in line.points]
    if not pts or pts[0] is None or pts[-1] is None:
        return []
    a, b = (pts[0].x, pts[0].y), (pts[-1].x, pts[-1].y)
    dx, dy = b[0] - a[0], b[1] - a[1]
    plan = math.hypot(dx, dy)
    if plan < 1e-9:
        return []
    ext = 1e-6 * plan
    a_, b_ = (a[0] - dx / plan * ext, a[1] - dy / plan * ext), (b[0] + dx / plan * ext, b[1] + dy / plan * ext)
    out = []
    for p, q, name, _sys in grid_geometry(model).lines:
        c = _segment_crossing(a_, b_, p, q)
        if c is None:
            continue
        t = ((c[0] - a[0]) * dx + (c[1] - a[1]) * dy) / (plan * plan)
        st = max(0.0, min(1.0, t)) * line.length
        out.append((round(st, 9), name))
    out.sort()
    merged = []
    for st, name in out:  # (two systems' lines at one place: one mark, both names)
        if merged and abs(merged[-1][0] - st) < 1e-6 * max(1.0, line.length):
            merged[-1] = (merged[-1][0], merged[-1][1] + "/" + name)
        else:
            merged.append((st, name))
    return merged


# ------------------------------------------------------------- bars placed by hand (2026-12-15)
def hand_extent(model, span: Span, r: SpanRebar, bar: BeamBar, ends=None) -> Tuple[float, float]:
    """(start, end) stations of a bar placed by hand along its line: placed in a section - that
    section's top (or bottom) bars' reach; its own length - from the middle of its span."""
    g = span.segment
    if bar.zone:
        parts = zone_layout(model, span, r, ends) if bar.is_top() else bottom_layout(model, span, r, ends)
        for zk, a, b in parts:
            if zk == bar.zone:
                return a, b
        return g.start, g.end
    mid = (g.start + g.end) / 2
    return mid + bar.start, mid + bar.end


def drop_corners(r: SpanRebar) -> None:
    """(2026-12-15) The 4 corner bars taken out of ``r``: the 2 corner bars of each section's 1st
    top and bottom layers (their first group less 2); the 1st layers then bars like the others."""
    from .reinforcement import BarLayer
    for z in r.zones.values():
        for attr in ("top", "bottom"):
            gs = getattr(z, attr).groups()
            if gs and gs[0][0] >= 2:
                n, sz = gs[0]
                setattr(z, attr, BarLayer.of(*(([(n - 2, sz)] if n > 2 else []) + gs[1:])))
    r.corners = False
    r.corner_top = r.corner_bottom = ""


def add_corners(r: SpanRebar, top: str, bottom: str) -> None:
    """(2026-12-15) The 4 corner bars put back: 2 of ``top`` / ``bottom`` at the head of each
    section's 1st layers (as they were before :func:`drop_corners`)."""
    from .reinforcement import BarLayer
    for z in r.zones.values():
        if z.is_empty():
            continue
        for attr, c in (("top", top), ("bottom", bottom)):
            if c:
                setattr(z, attr, BarLayer.of((2, c), *getattr(z, attr).groups()))
    r.corners = True
    r.corner_top, r.corner_bottom = top, bottom


def corner_spots(model, r: SpanRebar, zone: BeamZone, section: str, db: float) -> List[tuple]:
    """The centres (y2 m, y3 m, name) of bars of diameter ``db`` in the 4 corners of the stirrup."""
    from .reinforcement import section_shape
    shape = section_shape(model, section)
    if not shape or "b" not in shape:
        return []
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    td = sizes[zone.stirrup_size].diameter * L if zone.stirrup_size in sizes else 0.0
    e2 = shape["h"] / 2 - r.cover * L - td - db / 2
    e3 = shape["b"] / 2 - r.cover * L - td - db / 2
    return [(e2, -e3, "top left"), (e2, e3, "top right"), (-e2, -e3, "bottom left"), (-e2, e3, "bottom right")]


def corner_hold_problems(model, sp: Span, r: SpanRebar, values=None) -> List[str]:
    """(2026-12-15) With the corner bars off: the sections where a corner of the stirrup holds no
    bar (a bar of the layers or one placed by hand, in that corner - its centre within 3 mm of
    where a bar of its size sits there)."""
    if r.corners:
        return []
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    vals = dict(values or {})
    vals.setdefault(sp.key(), r)
    hands = line_hand_bars(model, sp.line, vals)
    out = []
    ends = end_info(model, sp, r)
    for zk, a, b in zone_layout(model, sp, r, ends):
        z = r.zones.get(zk)
        if z is None or not z.stirrup_size:
            continue
        st = (a + b) / 2
        cut = section_at(model, sp.line, st, vals, hands)
        bars = [(p[0], p[1], p[2]) for p in cut["pattern"]]
        bars += [(e["bar"].y2 * L, e["bar"].y3 * L, sizes[e["bar"].size].diameter * L)
                 for e in cut["hand"] if e["bar"].size in sizes]
        empty = []
        for name_i in range(4):
            held = False
            for y2, y3, db in bars:
                spots = corner_spots(model, r, z, cut["section"], db)
                if spots and math.hypot(y2 - spots[name_i][0], y3 - spots[name_i][1]) <= 0.003 + 1e-9:
                    held = True
                    break
            if not held:
                empty.append(["top left", "top right", "bottom left", "bottom right"][name_i])
        if empty:
            where = CANTILEVER_TITLE if sp.kind == "cantilever" else ZONE_TITLES[zk]
            out.append(f"{where}: no bar in the stirrup's {', '.join(empty)} corner"
                       f"{'s' if len(empty) > 1 else ''} (corner bars off)")
    return out


def _value(model, sp: Span, values) -> Optional[SpanRebar]:
    """The bars of ``sp``: as edited (``values``, by span key - None there: no bars), else the
    model's."""
    if values is not None and sp.key() in values:
        return values[sp.key()]
    return read_span(model, sp)


def line_hand_bars(model, line, values: Optional[Dict[tuple, SpanRebar]] = None) -> List[dict]:
    """Every bar placed by hand on ``line``: [{"span", "r", "i" (its number - 1 in its span),
    "bar", "a", "b" (stations)}] - ``values``: the bars of some spans as edited (by span key)."""
    out = []
    for k in range(len(line.segments)):
        sp = Span(line, k)
        r = _value(model, sp, values)
        if r is None:
            continue
        ends = None
        for i, bar in enumerate(r.hand_bars):
            ends = ends or end_info(model, sp, r)
            a, b = hand_extent(model, sp, r, bar, ends)
            out.append({"span": sp, "r": r, "i": i, "bar": bar, "a": a, "b": b})
    return out


def mid_depth_offset(model, span: Span) -> float:
    """(2026-12-15) How far (m) mid-depth is above the point the span's bars placed by hand are
    placed from: 0, but a Section Designer section's (from its centroid) - its c2."""
    from .reinforcement import section_shape
    if not span.frames or span.frames[0] not in model.frames:
        return 0.0
    shape = section_shape(model, model.frames[span.frames[0]].section) or {}
    return shape.get("c2", 0.0)


def support_faces(model, span: Span) -> Tuple[float, float]:
    """The half widths (line units) of the supports at the two ends of ``span`` along its line
    (0 at a restraint or none)."""
    from ..app.reinforcement_dialogs import support_geometry
    L = model.units.factor("length")
    sups = support_geometry(model, span.line)
    g = span.segment

    def half(st):
        kind, w, _gd = sups.get(round(st, 9), ("", 0.0, 0.0))
        return (w / 2 / L) if kind and kind != "restraint" else 0.0
    return half(g.start), half(g.end)


def tie_extent(model, span: Span, r: SpanRebar, tie: BeamTie, ends=None, faces=None) -> Tuple[float, float]:
    """(start, end) stations of a stirrup / tie placed by hand: placed at a section - that
    section's stirrups' reach (``faces``: the supports' half widths, :func:`support_faces`); its
    own - from the middle of its span."""
    g = span.segment
    if tie.zone:
        if faces is None:
            faces = support_faces(model, span)
        off = 0.05 / model.units.factor("length")  # (as the stirrups: from 50 mm off a support's face)
        lo, hi = g.start + faces[0] + off, g.end - faces[1] - off
        for zk, a, b in stirrup_layout(model, span, r, faces, ends):
            if zk == tie.zone:
                return max(a, lo), min(b, hi)
        return lo, hi
    mid = (g.start + g.end) / 2
    return mid + tie.start, mid + tie.end


def tie_stations(a: float, b: float, spacing: float) -> List[float]:
    """The stations of ties at ``spacing`` from ``a`` to ``b`` (the first at a; as many as fit)."""
    if spacing <= 0 or b - a < -1e-9:
        return []
    n = int(math.floor((b - a) / spacing + 1e-9))
    return [a + i * spacing for i in range(n + 1)]


def line_hand_ties(model, line, values: Optional[Dict[tuple, SpanRebar]] = None) -> List[dict]:
    """Every stirrup / tie placed by hand on ``line``: [{"span", "r", "i", "tie", "a", "b"}]."""
    out = []
    for k in range(len(line.segments)):
        sp = Span(line, k)
        r = _value(model, sp, values)
        if r is None:
            continue
        ends = faces = None
        for i, tie in enumerate(r.hand_ties):
            ends = ends or end_info(model, sp, r)
            faces = faces or support_faces(model, sp)
            a, b = tie_extent(model, sp, r, tie, ends, faces)
            out.append({"span": sp, "r": r, "i": i, "tie": tie, "a": a, "b": b})
    return out


def ties_at(model, line, station: float, values: Optional[Dict[tuple, SpanRebar]] = None,
            hands: Optional[List[dict]] = None, ties: Optional[List[dict]] = None) -> List[dict]:
    """The stirrups / ties placed by hand at ``station``: [entry of :func:`line_hand_ties` with
    "pts" [(y2, y3)] m and "radii" m - the half diameter of the bar at each corner there (16 mm
    where none is)]."""
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    ties = line_hand_ties(model, line, values) if ties is None else ties
    here = [e for e in ties if e["a"] - 1e-9 <= station <= e["b"] + 1e-9]
    if not here:
        return []
    cut = section_at(model, line, station, values, hands)
    near = [(q[0], q[1], q[2]) for q in cut["pattern"]] + \
        [(o["bar"].y2 * L, o["bar"].y3 * L, sizes[o["bar"].size].diameter * L if o["bar"].size in sizes else 0.0)
         for o in cut["hand"]]
    out = []
    for e in here:
        t = e["tie"]
        pts = [(a * L, b * L) for a, b in zip(t.y2, t.y3)]
        radii = []
        for q2, q3 in pts:
            got = [db for a2, a3, db in near if math.hypot(a2 - q2, a3 - q3) <= 0.003 + 1e-9]
            radii.append((max(got) if got else 0.016) / 2)
        out.append(dict(e, pts=pts, radii=radii))
    return out


def hand_tie_problems(model, line, values: Optional[Dict[tuple, SpanRebar]] = None) -> List[tuple]:
    """What is wrong with the stirrups / ties placed by hand on ``line``: [(span key, frames,
    message)] - its size, its spacing, its length, a corner with no bar in it where it runs (at
    its ends and the middle: a bar's centre within 3 mm of the corner's)."""
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    ties = line_hand_ties(model, line, values)
    if not ties:
        return []
    hands = line_hand_bars(model, line, values)
    out = []
    for e in ties:
        t, sp = e["tie"], e["span"]
        name = f"{span_title(model, sp)}: tie by hand {e['i'] + 1}"

        def say(text):
            out.append((sp.key(), list(sp.frames), f"{name} - {text}"))
        if not t.size:
            say("no size")
        elif t.size not in sizes:
            say(f"bar size {t.size} is not defined (Define > Reinforcing Bar Sizes)")
        if t.spacing <= 0:
            say("no spacing")
        if len(t.y2) < 2 or len(t.y2) != len(t.y3) or (t.closed and len(t.y2) < 3):
            say("not round bars (a hoop holds 3 or more, a cross tie 2)")
            continue
        a, b = e["a"], e["b"]
        if b - a <= 1e-9:
            say("no length (its end is not past its start)")
            continue
        missing = set()
        for st in (a + 1e-6, (a + b) / 2, b - 1e-6):
            cut = section_at(model, line, st, values, hands)
            pts = [(p[0], p[1]) for p in cut["pattern"]]
            pts += [(o["bar"].y2 * L, o["bar"].y3 * L) for o in cut["hand"]]
            for j, (y2, y3) in enumerate(zip(t.y2, t.y3)):
                if not any(math.hypot(y2 * L - p2, y3 * L - p3) <= 0.003 + 1e-9 for p2, p3 in pts):
                    missing.add(j + 1)
        if missing:
            say(f"no bar in its corner{'s' if len(missing) > 1 else ''} {', '.join(map(str, sorted(missing)))} "
                f"somewhere along it")
    return out


def span_at(line, station: float) -> Optional[Span]:
    for k, g in enumerate(line.segments):
        if g.start - 1e-9 <= station <= g.end + 1e-9:
            return Span(line, k)
    return None


def zone_at(model, span: Span, r: SpanRebar, station: float, top: bool, ends=None) -> Optional[str]:
    """The zone whose top (``top``) or bottom bars are at ``station`` of ``span``."""
    parts = zone_layout(model, span, r, ends) if top else bottom_layout(model, span, r, ends)
    for zk, a, b in parts:
        if a - 1e-9 <= station <= b + 1e-9:
            return zk
    return None


def pattern_points(model, r: SpanRebar, zone: BeamZone, section: str, top: bool) -> List[tuple]:
    """The bars of a section's layers - top or bottom - in the section: [(y2 m up from
    mid-depth, y3 m across, db m, size)], as they are drawn (equal clear gaps, layers at their
    least gaps, a smaller bar on the stirrup side)."""
    from .reinforcement import hand_only_section, layer_gap, layer_xs, section_shape
    shape = section_shape(model, section)
    if not shape or "b" not in shape or hand_only_section(model, section):
        return []
    L = model.units.factor("length")
    sizes = model.rebar_sizes

    def d(sz):
        return sizes[sz].diameter * L if sz in sizes else 0.0
    b, h = shape["b"], shape["h"]
    cover = r.cover * L
    td = d(zone.stirrup_size)
    out, reach, last = [], cover + td, 0.0
    for layer in (zone.top_layers() if top else zone.bottom_layers()):
        dias = layer.diameters(d)
        names = layer.diameters(lambda sz: sz)
        if not dias or max(dias) <= 0:
            continue
        dmax = max(dias)
        if last:
            reach += layer_gap(last, dmax)
        axis = reach + dmax / 2
        reach += dmax
        last = dmax
        for x, dd, sz in zip(layer_xs(b, cover, td, dias), dias, names):
            depth = axis + (dmax - dd) / 2  # (a smaller bar on the stirrup side)
            out.append((h / 2 - depth if top else -h / 2 + depth, x, dd, sz))
    return out


def section_at(model, line, station: float, values: Optional[Dict[tuple, SpanRebar]] = None,
               hands: Optional[List[dict]] = None) -> dict:
    """The bars at ``station`` of ``line`` (a cut anywhere): {"span", "r", "section", "pattern":
    [(y2 m, y3 m, db m, size)], "hand": [entries of :func:`line_hand_bars` crossing it],
    "tie": the stirrup size there, "zones": (top zone, bottom zone)}."""
    sp = span_at(line, station)
    out = {"span": sp, "r": None, "section": "", "pattern": [], "hand": [], "tie": "", "zones": (None, None)}
    if sp is None:
        return out
    r = _value(model, sp, values)
    # (the frame of the span at the station: its section)
    fs = sp.frames
    sec = model.frames[fs[0]].section
    for f in fs:
        fa, fb = line.frame_stations(f)
        if fa - 1e-9 <= station <= fb + 1e-9:
            sec = model.frames[f].section
            break
    out["section"] = sec
    if r is None:
        return out
    out["r"] = r
    ends = end_info(model, sp, r)
    zt, zb = zone_at(model, sp, r, station, True, ends), zone_at(model, sp, r, station, False, ends)
    out["zones"] = (zt, zb)
    for top, zk in ((True, zt), (False, zb)):
        z = r.zones.get(zk) if zk else None
        if z is not None:
            out["pattern"] += pattern_points(model, r, z, sec, top)
    st = stirrup_layout(model, sp, r, (0.0, 0.0), ends)
    zs = next((zk for zk, a, b in st if a - 1e-9 <= station <= b + 1e-9), zt)
    z = r.zones.get(zs) if zs else None
    out["tie"] = z.stirrup_size if z is not None else ""
    hands = line_hand_bars(model, line, values) if hands is None else hands
    out["hand"] = [e for e in hands if e["a"] - 1e-9 <= station <= e["b"] + 1e-9]
    return out


def _support_room(model, line) -> Dict[float, float]:
    """{station: half the support's width along the line (model units)} at each support - the
    widest column / wall section there (0: a beam or a restraint)."""
    out = {}
    for s in line.supports:
        w = 0.0
        for f in model.frames.values():
            if f.type in ("Column", "Brace") and s.point in (f.point_i, f.point_j):
                sec = model.frame_sections.get(f.section)
                if sec is not None:
                    w = max(w, sec.t2 or 0.0, sec.t3 or 0.0)
        out[round(s.station, 9)] = w / 2
    return out


def hand_bar_problems(model, line, values: Optional[Dict[tuple, SpanRebar]] = None) -> List[tuple]:
    """What is wrong with the bars placed by hand on ``line``: [(span key, frames, message)] -
    its size, its length (none, past the ends of the line), outside the stirrups, closer to
    another bar than ACI 318-19 25.2.1 allows (or on it), a hook that does not fit in the beam
    (where it is not in a support)."""
    from .project_settings import standard_hook
    from .reinforcement import clear_need, clear_rule, outline_clearance, section_shape
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    hands = line_hand_bars(model, line, values)
    if not hands:
        return []

    def d(sz):
        return sizes[sz].diameter * L if sz in sizes else 0.0
    room = _support_room(model, line)
    out = []
    done_pairs = set()

    def name(e) -> str:
        return f"{span_title(model, e['span'])}: bar by hand {e['i'] + 1}"

    def say(e, text):
        out.append((e["span"].key(), list(e["span"].frames), f"{name(e)} - {text}"))
    lo = -room.get(round(line.segments[0].start, 9), 0.0) if line.segments else 0.0
    hi = line.length + (room.get(round(line.segments[-1].end, 9), 0.0) if line.segments else 0.0)
    for e in hands:
        bar, r = e["bar"], e["r"]
        if not bar.size:
            say(e, "no size")
            continue
        if bar.size not in sizes:
            say(e, f"bar size {bar.size} is not defined (Define > Reinforcing Bar Sizes)")
            continue
        db = d(bar.size)
        a, b = e["a"], e["b"]
        if b - a <= 1e-9:
            say(e, "no length (its end is not past its start)")
            continue
        if a < lo - 1e-6 or b > hi + 1e-6:
            say(e, "runs past the end of the beam line")
        y2, y3 = bar.y2 * L, bar.y3 * L
        # inside the stirrups of each span it runs through (each span's own section and cover)
        for k, g in enumerate(line.segments):
            if g.end <= a + 1e-9 or g.start >= b - 1e-9:
                continue
            cut = section_at(model, line, (max(a, g.start) + min(b, g.end)) / 2, values, hands)
            shape = section_shape(model, cut["section"])
            rr = cut["r"] or r
            if not shape or "b" not in shape:
                continue
            if "outline" in shape:  # (2026-12-15: a Section Designer outline - the stirrups placed by hand)
                td_ = max([d(t.size) for t in getattr(rr, "hand_ties", None) or []] or [d(cut["tie"])])
                need = rr.cover * L + td_ + db / 2
                got = outline_clearance(shape, y2, y3)
                if got < need - 1e-6:
                    say(e, f"outside the stirrups in {span_title(model, Span(line, k))} (its centre "
                           f"{max(got, 0.0) * 1000:.0f} mm from the nearest face, {need * 1000:.0f} mm needed)")
                continue
            inner = rr.cover * L + d(cut["tie"]) + db / 2
            e2, e3 = shape["h"] / 2 - inner, shape["b"] / 2 - inner
            if abs(y2) > e2 + 1e-6 or abs(y3) > e3 + 1e-6:
                say(e, f"outside the stirrups in {span_title(model, Span(line, k))} (its centre at most "
                       f"{e2 * 1000:.0f} mm up / down and {e3 * 1000:.0f} mm across)")
        # the clear gaps: at each section of the spans it runs through and at the middle of each
        # bar placed by hand there
        cuts = set()
        for k, g in enumerate(line.segments):
            if g.end <= a + 1e-9 or g.start >= b - 1e-9:
                continue
            sp = Span(line, k)
            rk = _value(model, sp, values) or r
            for zk, za, zb in zone_layout(model, sp, rk):
                cuts.add(round((za + zb) / 2, 9))
        cuts |= {round((o["a"] + o["b"]) / 2, 9) for o in hands}
        agg = r.aggregate * L
        for st in sorted(c for c in cuts if a - 1e-9 <= c <= b + 1e-9):
            cut = section_at(model, line, st, values, hands)
            others = [(p[0], p[1], p[2], None) for p in cut["pattern"]]
            others += [(o["bar"].y2 * L, o["bar"].y3 * L, d(o["bar"].size), o) for o in cut["hand"] if o is not e]
            for oy2, oy3, odb, o in others:
                if odb <= 0:
                    continue
                pair = (id(e["bar"]), id(o["bar"]) if o else (round(oy2, 6), round(oy3, 6)))
                if pair in done_pairs or (o is not None and (id(o["bar"]), id(e["bar"])) in done_pairs):
                    continue
                gap = math.hypot(y2 - oy2, y3 - oy3) - (db + odb) / 2
                need = clear_need(max(db, odb), "Beam", agg)
                if gap < need - 1e-6:
                    done_pairs.add(pair)
                    what = ("a bar of the section" if o is None else f"bar by hand {o['i'] + 1}"
                            if o["span"].key() == e["span"].key() else name(o))
                    if gap < -1e-6:
                        say(e, f"on {what} (they overlap)")
                    else:
                        say(e, f"{gap * 1000:.0f} mm clear of {what} < {need * 1000:.0f} mm "
                               f"({clear_rule('Beam', agg)})")
        # the hooks: one that is not in a support must fit in the beam
        for side, kind, st in ((0, bar.start_hook, a), (1, bar.end_hook, b)):
            if kind not in ("90", "180"):
                continue
            if any(abs(st - s_) <= w + 1e-9 for s_, w in room.items() if w > 0):
                continue  # (in a column: it goes on into it)
            cut = section_at(model, line, min(max(st, line.segments[0].start), line.segments[-1].end), values, hands)
            shape = section_shape(model, cut["section"])
            rr = cut["r"] or r
            if not shape or "b" not in shape:
                continue
            hk = standard_hook(db)
            R = (hk["bend"] + db) / 2
            need = (R + hk["ext90"] + db / 2) if kind == "90" else (2 * R + db / 2)
            inner_h = shape["h"] / 2 - rr.cover * L - d(cut["tie"])
            inner_b = shape["b"] / 2 - rr.cover * L - d(cut["tie"])
            dirn = bar.hook_dir(side)
            avail = {"down": y2 + inner_h, "up": inner_h - y2,
                     "in": (y3 + inner_b) if y3 >= 0 else (inner_b - y3)}.get(dirn, 0.0)
            if need > avail + 1e-6:
                say(e, f"its {kind}° hook at the {'start' if side == 0 else 'end'} does not fit in the beam "
                       f"({need * 1000:.0f} mm {dirn}, {max(avail, 0) * 1000:.0f} mm there; ACI 318-19 25.3.1)")
    return out
