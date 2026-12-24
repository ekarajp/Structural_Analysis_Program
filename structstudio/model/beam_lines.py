"""Beam lines: the continuous beams of a model, their supports and spans, and the positions of
the beam schedule (end support, midspan, interior support, support next to a cantilever,
cantilever) along them.

A beam line is a chain of Beam frames joined end to end in a straight line (within 10 degrees)
- one beam drawn in several pieces, or a continuous beam over several supports.  Its points
are supports where a column or a wall meets them, where the joint is restrained or has a
vertical spring (also through rigid links), and at the two ends of the line where it frames
into another beam.  Inside a line a crossing beam is a support only if it is deeper (a girder
carrying this beam); a beam framing into this line is carried by it and is no support.  The
parts between supports are spans; a part beyond the last support is a cantilever.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

COLLINEAR_DEG = 10.0


@dataclass
class Support:
    point: str
    station: float
    kind: str  # column | wall | restraint | beam
    position: str = ""  # end | interior | cant_supp


@dataclass
class Segment:
    start: float
    end: float
    kind: str  # span | cantilever

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class BeamLine:
    frames: List[str]  # in order along the line
    points: List[str]  # the joints in order (len(frames) + 1)
    stations: List[float]  # distance of each joint from the start
    supports: List[Support] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    story: Optional[str] = None
    closed: bool = False  # a ring: the start joint is also the end joint

    @property
    def length(self) -> float:
        return self.stations[-1] if self.stations else 0.0

    def positions(self) -> List[str]:
        """The schedule positions this line has, in schedule order."""
        from .reinforcement import BEAM_POSITIONS
        have = {p for p, _a, _b, _k in self.zones_of(lambda _i: (0.25, 1.0 / 3.0))}
        return [p for p in BEAM_POSITIONS if p in have]

    def frame_stations(self, frame: str) -> Tuple[float, float]:
        i = self.frames.index(frame)
        return self.stations[i], self.stations[i + 1]

    def segment_frames(self, i: int) -> List[str]:
        """The frames of segment ``i`` (a span or cantilever: between two supports, or a
        support and a free end)."""
        g = self.segments[i]
        out = []
        for k, f in enumerate(self.frames):
            a, b = self.stations[k], self.stations[k + 1]
            if a >= g.start - 1e-9 and b <= g.end + 1e-9:
                out.append(f)
        return out

    def segment_index(self, frame: str) -> int:
        """The segment holding ``frame`` (-1: none, a line without supports)."""
        a, b = self.frame_stations(frame)
        for i, g in enumerate(self.segments):
            if a >= g.start - 1e-9 and b <= g.end + 1e-9:
                return i
        return -1

    def zones(self, end_zone: float = 0.25, support_zone: float = 1.0 / 3.0) -> List[Tuple[str, float, float]]:
        """(position, start station, end station) along the line, as the typical beam details:
        the top bars reach ``end_zone`` x span from an end support (section 5),
        ``support_zone`` x the longer adjacent span from an interior support (section 2), and
        from a support next to a cantilever (section 4) the greater of ``support_zone`` x the
        span and the cantilever's length, the cantilever all of it; the rest of a span is its
        midspan - of an end span or a simple beam (section 1), or of an interior span (3)."""
        return [(p, a, b) for p, a, b, _ in self.zones_of(lambda _i: (end_zone, support_zone))]

    def zones_of(self, ratios) -> List[Tuple[str, float, float, int]]:
        """As ``zones`` with the reaches of each segment from ``ratios(segment index)`` ->
        (end_zone, support_zone) - the segments of a line may carry different tags - and the
        segment index of each part."""
        out: List[Tuple[str, float, float, int]] = []
        sup = {round(s.station, 9): s for s in self.supports}
        spans = [g for g in self.segments if g.kind == "span"]
        cants = [g for g in self.segments if g.kind == "cantilever"]
        for k, g in enumerate(self.segments):
            if g.kind == "cantilever":
                out.append(("cant_supp", g.start, g.end, k))
                continue
            end_zone, support_zone = ratios(k)
            a, b = sup.get(round(g.start, 9)), sup.get(round(g.end, 9))
            j = spans.index(g)

            def reach(s, other_span):
                if s is None:
                    return 0.0
                if s.position == "end":
                    return end_zone * g.length
                if s.position == "cant_supp":  # L3/3 or the cantilever, the greater
                    lc = max([c.length for c in cants if abs(c.start - s.station) < 1e-9
                              or abs(c.end - s.station) < 1e-9] or [0.0])
                    return min(max(support_zone * g.length, lc), g.length)
                longer = max(g.length, other_span.length if other_span is not None else 0.0)
                return min(support_zone * longer, 0.5 * g.length)
            prev_span = spans[j - 1] if j > 0 and spans[j - 1].end == g.start else None
            next_span = spans[j + 1] if j + 1 < len(spans) and spans[j + 1].start == g.end else None
            ra, rb = reach(a, prev_span), reach(b, next_span)
            if ra + rb > g.length:  # (the two reaches meet: shared in proportion)
                ra, rb = g.length * ra / (ra + rb), g.length * rb / (ra + rb)
            if ra > 0:
                out.append((a.position, g.start, g.start + ra, k))
            if g.length - ra - rb > 1e-9:
                end_span = any(s is not None and s.position == "end" for s in (a, b))
                out.append(("mid" if end_span else "mid_int", g.start + ra, g.end - rb, k))
            if rb > 0:
                out.append((b.position, g.end - rb, g.end, k))
        return out


def _xyz(model, n):
    p = model.points[n]
    return (p.x, p.y, p.z)


def _unit(a, b):
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    n = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    return (d[0] / n, d[1] / n, d[2] / n) if n > 0 else None, n


def _depth(model, f) -> float:
    sec = model.frame_sections.get(f.section)
    return float(getattr(sec, "t3", 0.0) or 0.0) if sec is not None else 0.0


def beam_lines(model, frames: Optional[Sequence[str]] = None) -> List[BeamLine]:
    """The beam lines of the model (``frames``: only the lines through these beams)."""
    beams = {n: f for n, f in model.frames.items()
             if f.type == "Beam" and f.point_i in model.points and f.point_j in model.points
             and f.point_i != f.point_j}
    inc: Dict[str, List[Tuple[str, str, tuple]]] = {}
    length: Dict[str, float] = {}
    for n, f in beams.items():
        a, b = _xyz(model, f.point_i), _xyz(model, f.point_j)
        u, L = _unit(a, b)
        if u is None:
            continue
        length[n] = L
        inc.setdefault(f.point_i, []).append((n, f.point_j, u))
        inc.setdefault(f.point_j, []).append((n, f.point_i, (-u[0], -u[1], -u[2])))
    cos_tol = math.cos(math.radians(COLLINEAR_DEG))
    partner: Dict[Tuple[str, str], str] = {}  # (frame, joint) -> the frame continuing it there
    for p, lst in inc.items():
        pairs = []
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                d = sum(x * y for x, y in zip(lst[i][2], lst[j][2]))
                if d < -cos_tol:
                    pairs.append((d, i, j))
        used = set()
        for _, i, j in sorted(pairs):
            if i in used or j in used:
                continue
            used |= {i, j}
            partner[(lst[i][0], p)] = lst[j][0]
            partner[(lst[j][0], p)] = lst[i][0]

    def other_end(n, p):
        f = beams[n]
        return f.point_j if p == f.point_i else f.point_i

    seen = set()
    lines: List[BeamLine] = []
    kinds = _support_kinds(model)

    def walk(start_frame, start_point):
        fr, pts = [], [start_point]
        n, p = start_frame, start_point
        while n is not None and n not in seen:
            seen.add(n)
            fr.append(n)
            p = other_end(n, p)
            pts.append(p)
            n = partner.get((n, p))
        return fr, pts

    # open lines from a free end
    for n in beams:
        if n in seen or n not in length:
            continue
        f = beams[n]
        for p in (f.point_i, f.point_j):
            if (n, p) not in partner:
                fr, pts = walk(n, p)
                lines.append(_make(model, beams, inc, fr, pts, length, kinds))
                break
    for n in beams:  # rings
        if n in seen or n not in length:
            continue
        fr, pts = walk(n, beams[n].point_i)
        line = _make(model, beams, inc, fr, pts, length, kinds)
        line.closed = True
        lines.append(line)
    if frames is not None:
        want = set(frames)
        lines = [ln for ln in lines if want & set(ln.frames)]
    return lines


def _support_kinds(model) -> Dict[str, str]:
    """Joint -> what holds it up (column / wall / restraint), also through rigid links."""
    from .springs import spring_directions
    kinds: Dict[str, str] = {}
    pts = model.points
    for f in model.frames.values():
        if f.type == "Column":
            # (a column holds a beam up where it comes up to it: its upper end - a column only
            # standing on the beam is a load on it, not a support; a level column: both ends)
            a, b = pts.get(f.point_i), pts.get(f.point_j)
            if a is None or b is None or abs(a.z - b.z) < 1e-9:
                for p in (f.point_i, f.point_j):
                    kinds.setdefault(p, "column")
            else:
                kinds.setdefault(f.point_j if b.z > a.z else f.point_i, "column")
    for a in model.areas.values():
        if a.type == "Wall" and a.section:
            for p in a.points:
                kinds.setdefault(p, "wall")
    for n, p in model.points.items():
        r = p.restraints or ()
        if (len(r) > 2 and r[2]) or (p.springs and p.springs[2] > 0) or (
                p.spring_property in model.point_spring_properties and spring_directions(model, p.spring_property)[2]):
            kinds.setdefault(n, "restraint")
    # rigid links pass the support on
    links: Dict[str, List[str]] = {}
    for f in model.frames.values():
        if f.type == "Rigid":
            links.setdefault(f.point_i, []).append(f.point_j)
            links.setdefault(f.point_j, []).append(f.point_i)
    for start in list(links):
        if start in kinds:
            continue
        stack, seen = [start], {start}
        while stack:
            q = stack.pop()
            if q in kinds:
                kinds[start] = kinds[q]
                break
            for r in links.get(q, []):
                if r not in seen:
                    seen.add(r)
                    stack.append(r)
    return kinds


def _make(model, beams, inc, fr, pts, length, kinds) -> BeamLine:
    st = [0.0]
    for n in fr:
        st.append(st[-1] + length[n])
    line = BeamLine(frames=fr, points=pts, stations=st, story=beams[fr[0]].story)
    mine = set(fr)
    depth = max(_depth(model, beams[n]) for n in fr)
    sups: List[Support] = []
    for k, p in enumerate(pts):
        kind = kinds.get(p)
        others = [o for o in inc.get(p, []) if o[0] not in mine]
        if kind is None and others:
            if k in (0, len(pts) - 1):
                kind = "beam"  # framing into another beam at its end
            else:
                # a beam passing through: a support if it is deeper (a girder carrying this line)
                through = [o for o in others if any(
                    sum(x * y for x, y in zip(o[2], o2[2])) < -math.cos(math.radians(COLLINEAR_DEG))
                    for o2 in others if o2 is not o)]
                if through and max(_depth(model, beams[o[0]]) for o in through) > depth * 1.001:
                    kind = "beam"
        if kind is not None:
            sups.append(Support(p, st[k], kind))
    line.supports = sups
    # segments: spans between supports, cantilevers beyond the outer ones
    segs: List[Segment] = []
    if sups:
        if sups[0].station > 1e-9:
            segs.append(Segment(0.0, sups[0].station, "cantilever"))
        for a, b in zip(sups, sups[1:]):
            if b.station - a.station > 1e-9:
                segs.append(Segment(a.station, b.station, "span"))
        if line.length - sups[-1].station > 1e-9:
            segs.append(Segment(sups[-1].station, line.length, "cantilever"))
    line.segments = segs
    for s in sups:
        left = any(g.end == s.station for g in segs)
        right = any(g.start == s.station for g in segs)
        kinds_here = {g.kind for g in segs if g.end == s.station or g.start == s.station}
        if "cantilever" in kinds_here:
            s.position = "cant_supp"
        elif left and right:
            s.position = "interior"
        else:
            s.position = "end"
    return line


def line_of(lines: Sequence[BeamLine], frame: str) -> Optional[BeamLine]:
    for ln in lines:
        if frame in ln.frames:
            return ln
    return None
