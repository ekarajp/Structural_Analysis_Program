"""The panels of a deck / precast floor as laid, and its check against the product's table
(Design > Deck / Precast Floor Check) - computed from the model, never stored.  The product
data and the table lookup are in :mod:`structstudio.model.deck`."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..model.deck import SUPERIMPOSED_TYPES, allowable_load


# ----------------------------------------------------------------------------- layout
@dataclass
class DeckPiece:
    """A span of a panel strip between two supports (or past the last one)."""

    u0: float  # along the span (local 1), from the polygon origin
    u1: float
    supports: Tuple[Optional[str], Optional[str]]  # frames at its ends (None: free end)
    clear: float = 0.0  # between the support faces
    n_spans: int = 1  # continuous spans of its run (metal deck)


@dataclass
class DeckPanel:
    index: int
    v0: float  # across the span (local 2)
    v1: float
    cut: bool  # narrower than the product
    outline: list  # 3D polygon (strip and floor)
    pieces: List[DeckPiece] = field(default_factory=list)


@dataclass
class DeckLayout:
    area: str
    origin: object
    e1: object
    e2: object
    width: float
    panels: List[DeckPanel] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _clip_halfplane(poly, v, keep_ge: bool):
    """Sutherland-Hodgman clip of a 2D polygon by the line y = v (keep y >= v or y <= v)."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina = a[1] >= v if keep_ge else a[1] <= v
        inb = b[1] >= v if keep_ge else b[1] <= v
        if ina:
            out.append(a)
        if ina != inb:
            t = (v - a[1]) / (b[1] - a[1])
            out.append((a[0] + t * (b[0] - a[0]), v))
    return out


def panel_bounds(vmin: float, vmax: float, width: float, layout_from: str = "start",
                 offset: float = 0.0) -> List[Tuple[float, float]]:
    """The strips [(v0, v1)] of panels of ``width`` across [vmin, vmax]: laid from the start
    (vmin + offset), from the end (vmax - offset) or centred (equal cut panels at both
    edges, moved by ``offset``)."""
    W = vmax - vmin
    if width <= 0 or W <= 0:
        return [(vmin, vmax)] if W > 0 else []
    if layout_from == "end":
        s = vmax - offset
    elif layout_from == "center":
        full = math.floor(W / width + 1e-9)
        s = vmin + 0.5 * (W - full * width) + offset
    else:
        s = vmin + offset
    k0 = math.floor((vmin - s) / width + 1e-9)
    lines, k = [], k0
    while True:
        x = s + k * width
        if x >= vmax - 1e-9 * max(W, 1.0):
            break
        lines.append(x)
        k += 1
    edges = sorted({min(max(x, vmin), vmax) for x in lines} | {vmin, vmax})
    tol = 1e-6 * max(width, 1e-9)
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > tol]


def _frame_width(model, fname: str) -> float:
    f = model.frames.get(fname)
    sec = model.frame_sections.get(f.section) if f is not None else None
    if sec is None:
        return 0.0
    return float(sec.t2 or sec.t3 or 0.0)


def deck_layout(model, aname: str) -> Optional[DeckLayout]:
    """The panels of deck floor ``aname`` (None: not a floor with a deck section): strips of
    the product's width across local 2, each one cut at the floor's edges, and along each
    strip its spans between the frames that cross it (beams, in the floor's plane)."""
    import numpy as np
    from ..mesh.geometry import shell_axes
    from ..mesh.panel_loads import clip_segment_to_polygon, load_frame_ends, receivers_in_panel
    a = model.areas.get(aname)
    sec = model.shell_sections.get(a.section) if a is not None and a.section else None
    d = getattr(sec, "deck", None) if sec is not None else None
    if d is None or a.type not in ("Floor", "Ramp") or a.is_opening:
        return None
    P = np.array([model.points[p].xyz for p in a.points], float)
    if len(P) < 3:
        return None
    try:
        ax = shell_axes(P, float(a.angle or 0.0))
    except Exception:
        return None
    o, e1, e2, n = P.mean(axis=0), ax[0], ax[1], ax[2]
    poly2 = [(float((p - o) @ e1), float((p - o) @ e2)) for p in P]
    v_all = [p[1] for p in poly2]
    vmin, vmax = min(v_all), max(v_all)
    lay = DeckLayout(aname, o, e1, e2, float(d.width))
    if d.width <= 0:
        lay.notes.append("the product has no panel width")
    tol = max(getattr(model.options, "merge_tolerance", 1e-3), 1e-9)
    to2 = lambda p3: np.array([(p3 - o) @ e1, (p3 - o) @ e2])  # noqa: E731
    P2 = np.array(poly2)
    recs = receivers_in_panel(P2, load_frame_ends(model), to2, 2.0 * tol, n, o)
    # (the frames across the span: along local 2, at least 10 degrees off local 1)
    across = [r for r in recs if abs((r.b - r.a)[1]) > 0.17 * np.linalg.norm(r.b - r.a)]
    umin, umax = float(P2[:, 0].min()), float(P2[:, 0].max())
    for i, (v0, v1) in enumerate(panel_bounds(vmin, vmax, float(d.width), d.layout_from, float(d.layout_offset))):
        part = _clip_halfplane(_clip_halfplane(poly2, v0, True), v1, False)
        outline = [o + e1 * x + e2 * y for x, y in part] if len(part) >= 3 else []
        cut = d.width > 0 and (v1 - v0) < float(d.width) * (1 - 1e-6)
        pan = DeckPanel(i, v0, v1, cut, outline)
        vm = 0.5 * (v0 + v1)
        A2, B2 = np.array([umin - 1.0, vm]), np.array([umax + 1.0, vm])
        for t0, t1 in clip_segment_to_polygon(A2, B2, P2):
            u0, u1 = A2[0] + (B2[0] - A2[0]) * t0, A2[0] + (B2[0] - A2[0]) * t1
            sup = []
            for r in across:
                dvec = r.b - r.a
                if abs(dvec[1]) < 1e-12:
                    continue
                s = (vm - r.a[1]) / dvec[1]
                if -1e-9 <= s <= 1 + 1e-9:
                    u = float(r.a[0] + s * dvec[0])
                    if u0 - tol <= u <= u1 + tol:
                        sup.append((u, r.name))
            sup.sort()
            merged = []
            for u, nm in sup:
                if merged and abs(u - merged[-1][0]) <= tol:
                    continue
                merged.append((u, nm))
            stops = [(u0, None)] + [s for s in merged if u0 + tol < s[0] < u1 - tol] + [(u1, None)]
            if merged and abs(merged[0][0] - u0) <= tol:
                stops[0] = (u0, merged[0][1])
            if merged and abs(merged[-1][0] - u1) <= tol:
                stops[-1] = (u1, merged[-1][1])
            run = []
            for (ua, fa), (ub, fb) in zip(stops[:-1], stops[1:]):
                if ub - ua <= tol:
                    continue
                clear = ub - ua - 0.5 * ((_frame_width(model, fa) if fa else 0.0) + (_frame_width(model, fb) if fb else 0.0))
                run.append(DeckPiece(float(ua), float(ub), (fa, fb), max(clear, 0.0)))
            spans = [p for p in run if p.supports[0] and p.supports[1]]
            for p in run:
                p.n_spans = len(spans) if d.kind == "metal_deck" else 1
            pan.pieces += run
        lay.panels.append(pan)
    if not across:
        lay.notes.append("no beam crosses the span (local 1) of the floor")
    return lay


# ------------------------------------------------------------------------------- check
@dataclass
class DeckCheck:
    area: str
    section: str
    panel: int
    piece: int
    span: float  # in the tables' basis
    n_spans: int
    load: float  # superimposed service load
    allowable: Optional[float]
    ratio: Optional[float]
    status: str  # OK | NG | No capacity | Cantilever | No support
    shore: bool = False
    how: str = ""
    cut: bool = False


def superimposed_load(model, aname: str) -> Tuple[float, List[Tuple[str, float]]]:
    """The superimposed gravity service load on floor ``aname`` (force / area): the area
    loads of the patterns of :data:`SUPERIMPOSED_TYPES` (each one at full value, unfactored)
    - its own area loads and the drawn load panels over it."""
    import numpy as np
    from ..mesh.panel_loads import _overlap3
    a = model.areas[aname]
    P = np.array([model.points[p].xyz for p in a.points], float)
    types = {n: getattr(p, "type", "") for n, p in model.load_patterns.items()}
    by: Dict[str, float] = {}
    for pl in model.panel_loads.values():
        if pl.area is not None and pl.area != aname:
            continue
        if pl.area is None:
            try:
                if _overlap3(np.asarray(pl.points, float), P) <= 1e-9 * max(1.0, float(np.ptp(P, axis=0).max()) ** 2):
                    continue
            except Exception:
                continue
        for lc in pl.loads:
            if types.get(lc.pattern) not in SUPERIMPOSED_TYPES:
                continue
            if lc.direction in ("Gravity", "GravityProjected"):
                v = max(float(lc.value_lower), float(lc.value_upper)) if lc.varying else float(lc.value)
            elif lc.direction == "Z":
                v = -(min(float(lc.value_lower), float(lc.value_upper)) if lc.varying else float(lc.value))
            else:
                continue
            if v > 0:
                by[lc.pattern] = by.get(lc.pattern, 0.0) + v
    return sum(by.values()), sorted(by.items())


def continuous_spans(model, layouts: Dict[str, "DeckLayout"]) -> None:
    """A metal deck runs on over the beams into the next floor of the same section (the
    same span direction): the spans of a run across several floor objects are counted
    together (``DeckPiece.n_spans``)."""
    import numpy as np
    ends = []  # (area, panel, piece, end 0/1, beam, 3D point)
    pieces = {}
    for an, lay in layouts.items():
        d = model.shell_sections[model.areas[an].section].deck
        if d.kind != "metal_deck":
            continue
        for pan in lay.panels:
            vm = 0.5 * (pan.v0 + pan.v1)
            for k, pc in enumerate(pan.pieces):
                key = (an, pan.index, k)
                pieces[key] = pc
                for e, (u, f) in enumerate(((pc.u0, pc.supports[0]), (pc.u1, pc.supports[1]))):
                    if f:
                        ends.append((key, e, f, lay.origin + lay.e1 * u + lay.e2 * vm, lay.e1,
                                     model.areas[an].section, 0.5 * lay.width))
    parent = {k: k for k in pieces}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for i, (ka, ea, fa, pa, da, sa, wa) in enumerate(ends):
        for kb, eb, fb, pb, db, sb, wb in ends[i + 1:]:
            if ka[0] == kb[0] and ka[1] == kb[1]:
                same_strip = True
            else:
                same_strip = False
            if fa != fb or sa != sb or abs(float(da @ db)) < 0.985:
                continue
            if not same_strip and float(np.linalg.norm(pa - pb)) > max(wa, wb):
                continue
            if same_strip and ka[2] == kb[2]:
                continue
            parent[find(ka)] = find(kb)
    groups: Dict[tuple, list] = {}
    for k, pc in pieces.items():
        groups.setdefault(find(k), []).append(pc)
    for g in groups.values():
        n = sum(1 for pc in g if pc.supports[0] and pc.supports[1])
        for pc in g:
            pc.n_spans = max(n, 1)


def deck_checks(model, areas: Optional[Sequence[str]] = None) -> List[DeckCheck]:
    """The check of every span of every panel of the deck floors (``areas``: these only)."""
    out = []
    names = list(areas) if areas is not None else list(model.areas)
    layouts = {}
    for an in names:
        lay = deck_layout(model, an)
        if lay is not None:
            layouts[an] = lay
    continuous_spans(model, layouts)
    for an, lay in layouts.items():
        a = model.areas[an]
        d = model.shell_sections[a.section].deck
        w, _ = superimposed_load(model, an)
        for pan in lay.panels:
            for k, pc in enumerate(pan.pieces):
                L = pc.clear if d.span_basis == "clear" else (pc.u1 - pc.u0)
                fa, fb = pc.supports
                if not fa and not fb:
                    out.append(DeckCheck(an, a.section, pan.index, k, L, 0, w, None, None, "No support", cut=pan.cut))
                    continue
                if not (fa and fb):
                    out.append(DeckCheck(an, a.section, pan.index, k, pc.u1 - pc.u0, 0, w, None, None, "Cantilever",
                                         cut=pan.cut))
                    continue
                allow, shore, how = allowable_load(d, L, pc.n_spans)
                if allow is None:
                    out.append(DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, None, None, "No capacity",
                                         shore, cut=pan.cut))
                    continue
                ratio = w / allow if allow > 0 else math.inf
                out.append(DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, allow, ratio,
                                     "OK" if ratio <= 1.0 + 1e-9 else "NG", shore, how, pan.cut))
    return out
