"""The panels of a deck / precast floor as laid, and its check against the product's table
(Design > Deck / Precast Floor Check) - computed from the model, never stored.  The product
data and the table lookup are in :mod:`structstudio.model.deck`."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..model.deck import SUPERIMPOSED_TYPES, allowable_load, deck_weight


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
    """The width of a support: a beam's t2, a wall's thickness (a wall's top edge)."""
    from ..mesh.panel_loads import is_wall_support, wall_of_support
    if is_wall_support(fname):
        w = model.areas.get(wall_of_support(fname))
        sec = model.shell_sections.get(w.section) if w is not None and w.section else None
        return float(getattr(sec, "thickness", 0.0) or 0.0) if sec is not None else 0.0
    f = model.frames.get(fname)
    sec = model.frame_sections.get(f.section) if f is not None else None
    if sec is None:
        return 0.0
    return float(sec.t2 or sec.t3 or 0.0)


def support_text(name: str) -> str:
    """A support as written for the user: a beam's name, "wall W1" for a wall's top edge."""
    from ..mesh.panel_loads import is_wall_support, wall_of_support
    return f"wall {wall_of_support(name)}" if is_wall_support(name) else str(name)


def deck_layout(model, aname: str, deck=None) -> Optional[DeckLayout]:
    """The panels of deck floor ``aname`` (None: not a floor with a deck section): strips of
    the product's width across local 2, each one cut at the floor's edges, and along each
    strip its spans between the frames that cross it (beams, in the floor's plane).
    ``deck``: this product in place of the section's (a product tried by the design)."""
    import numpy as np
    from ..mesh.geometry import shell_axes
    from ..mesh.panel_loads import clip_segment_to_polygon, load_ends_with_walls, receivers_in_panel
    a = model.areas.get(aname)
    sec = model.shell_sections.get(a.section) if a is not None and a.section else None
    d = getattr(sec, "deck", None) if sec is not None else None
    if d is not None and deck is not None:
        d = deck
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
    recs = receivers_in_panel(P2, load_ends_with_walls(model), to2, 2.0 * tol, n, o)  # (beams and walls' tops)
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
        lay.notes.append("no beam or wall crosses the span (local 1) of the floor")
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
    problems: List[str] = field(default_factory=list)  # a cut panel too narrow, a short bearing
    # strength and deflection (when the product gives phi Mn, phi Vn, E and I)
    mu_ratio: Optional[float] = None
    vu_ratio: Optional[float] = None
    defl_ratio: Optional[float] = None
    combo: str = ""
    notes: List[str] = field(default_factory=list)


def area_gravity_loads(model, aname: str, types=None) -> Dict[str, float]:
    """The gravity area loads on floor ``aname`` per pattern (force / area, down +): its own
    area loads and the drawn load panels over it; ``types``: only patterns of these types."""
    import numpy as np
    from ..mesh.panel_loads import _overlap3
    a = model.areas[aname]
    P = np.array([model.points[p].xyz for p in a.points], float)
    ptype = {n: getattr(p, "type", "") for n, p in model.load_patterns.items()}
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
            if types is not None and ptype.get(lc.pattern) not in types:
                continue
            if lc.direction in ("Gravity", "GravityProjected"):
                v = max(float(lc.value_lower), float(lc.value_upper)) if lc.varying else float(lc.value)
            elif lc.direction == "Z":
                v = -(min(float(lc.value_lower), float(lc.value_upper)) if lc.varying else float(lc.value))
            else:
                continue
            if v > 0:
                by[lc.pattern] = by.get(lc.pattern, 0.0) + v
    return by


DEAD_TYPES = ("Dead", "SuperDead")
LIVE_TYPES = ("Live", "ReducibleLive")
ROOF_TYPES = ("RoofLive", "Snow")


def combo_factor_sets(model, name: str, depth: int = 0) -> List[Dict[str, float]]:
    """The pattern factors of combination or case ``name``: one set per alternative (an
    envelope gives one per item; a linear add the sums of its items' alternatives)."""
    from ..model.loads import combo_kind
    if depth > 8:
        return []
    if name in model.load_combinations:
        c = model.load_combinations[name]
        parts = [[{p: f * it.scale for p, f in s.items()} for s in combo_factor_sets(model, it.name, depth + 1)]
                 for it in c.items]
        parts = [p for p in parts if p]
        if not parts:
            return []
        if combo_kind(c.type) == "linearadd":
            out = [{}]
            for alts in parts:
                new = []
                for base in out:
                    for s in alts:
                        d = dict(base)
                        for p, f in s.items():
                            d[p] = d.get(p, 0.0) + f
                        new.append(d)
                out = new[:64]
            return out
        return [s for alts in parts for s in alts]  # envelope / others: each item on its own
    case = model.load_cases.get(name)
    loads = getattr(case, "loads", None) if case is not None else None
    return [dict(loads)] if loads else []


def strength_combos(model) -> List[Tuple[str, Dict[str, float]]]:
    """[(name, {pattern: factor})] of the strength check: the combinations chosen in Design >
    Deck / Precast Floor Check (none chosen: all the model's), each alternative of an envelope
    on its own; the model has none: ACI 318-19 5.3.1 (a)-(c) from the patterns' types
    (1.4D; 1.2D + 1.6L + 0.5(Lr or S); 1.2D + 1.6(Lr or S) + 1.0L)."""
    chosen = [c for c in getattr(model.design, "deck_combos", []) or [] if c in model.load_combinations]
    names = chosen or list(model.load_combinations)
    out = []
    for n in names:
        for k, s in enumerate(combo_factor_sets(model, n)):
            out.append((n if k == 0 else f"{n} ({k + 1})", s))
    if out:
        return out
    ptype = {n: p.type for n, p in model.load_patterns.items()}
    D_ = [n for n, t in ptype.items() if t in DEAD_TYPES]
    L_ = [n for n, t in ptype.items() if t in LIVE_TYPES]
    R_ = [n for n, t in ptype.items() if t in ROOF_TYPES] or [None]
    out.append(("1.4D", {p: 1.4 for p in D_}))
    for r in R_:
        s = {p: 1.2 for p in D_}
        s.update({p: 1.6 for p in L_})
        if r:
            s[r] = 0.5
        out.append(("1.2D+1.6L" + (f"+0.5{r}" if r else ""), s))
        if r:
            s = {p: 1.2 for p in D_}
            s.update({p: 1.0 for p in L_})
            s[r] = 1.6
            out.append((f"1.2D+1.6{r}+1.0L", s))
    return out


def factored_load(model, aname: str, deck_weight: float) -> Tuple[float, str]:
    """(the largest factored gravity load on the floor (force / area), its combination): the
    area loads by pattern and the floor's own weight (product + concrete) in each pattern with a
    self weight multiplier."""
    loads = area_gravity_loads(model, aname)
    best, which = 0.0, ""
    for name, s in strength_combos(model):
        w = 0.0
        for p, f in s.items():
            w += f * loads.get(p, 0.0)
            pat = model.load_patterns.get(p)
            if pat is not None and pat.self_weight_multiplier:
                w += f * float(pat.self_weight_multiplier) * deck_weight
        if w > best:
            best, which = w, name
    return best, which


def service_loads(model, aname: str, deck_weight: float) -> Tuple[float, float]:
    """(sustained, live) service loads (force / area): the floor's weight and the dead /
    superimposed dead area loads; the live, roof live and snow area loads."""
    loads = area_gravity_loads(model, aname)
    ptype = {n: p.type for n, p in model.load_patterns.items()}
    sw = max([float(p.self_weight_multiplier) for p in model.load_patterns.values()] + [0.0])
    sus = sw * deck_weight + sum(v for p, v in loads.items() if ptype.get(p) in DEAD_TYPES)
    live = sum(v for p, v in loads.items() if ptype.get(p) in LIVE_TYPES + ROOF_TYPES)
    return sus, live


LAMBDA_DELTA = 2.0  # ACI 318-19 24.2.4.1: xi = 2.0 (5 years or more), no compression steel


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


def continuous_spans(model, layouts: Dict[str, "DeckLayout"], decks: Optional[dict] = None) -> None:
    """A metal deck runs on over the beams into the next floor of the same section (the
    same span direction): the spans of a run across several floor objects are counted
    together (``DeckPiece.n_spans``)."""
    import numpy as np
    ends = []  # (area, panel, piece, end 0/1, beam, 3D point)
    pieces = {}
    for an, lay in layouts.items():
        sn = model.areas[an].section
        d = (decks or {}).get(sn) or model.shell_sections[sn].deck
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


def _beyond(layouts, q, tol) -> bool:
    """Is 3D point ``q`` on a deck floor (of ``layouts``)?"""
    import numpy as np
    from ..mesh.panel_loads import point_in_poly2
    for lay in layouts.values():
        n = np.cross(lay.e1, lay.e2)
        if abs(float((q - lay.origin) @ n)) > tol:
            continue
        P2 = getattr(lay, "_poly2", None)
        if P2 is None:
            continue
        if point_in_poly2(np.array([(q - lay.origin) @ lay.e1, (q - lay.origin) @ lay.e2]), P2):
            return True
    return False


def _strength(model, an: str, d, pc, ck: "DeckCheck", weight: float) -> None:
    """The moment, shear and deflection of a span (CYPECAD's checks; when the product gives
    phi Mn, phi Vn, E and I): a unit simply supported over the span - a metal deck only on a
    single span (a continuous one: its tables) - under the largest factored load of the
    strength combinations (its own weight in the self weight patterns): Mu = wu l^2 / 8 with
    l = clear + h, at most the centres (ACI 318-19 6.2.5.2), Vu = wu (clear / 2 - h / 2) (at
    h / 2 from the face, 9.4.3.2 prestressed / 7.4.3.2); deflection 5 w l^4 / (384 E I) per
    metre (E I / panel width): live alone <= l / 360, (1 + lambda) sustained + live <= l /
    defl_total (Table 24.2.2, 24.2.4.1 lambda = 2.0; the camber of prestressed units is not
    counted - on the safe side)."""
    if not (d.phi_mn or d.phi_vn or (d.unit_E and d.unit_I)):
        return
    if d.kind == "metal_deck" and pc.n_spans > 1:
        ck.notes.append("continuous deck: Mu, Vu, deflection from the tables only")
        return
    h = float(d.h) + float(d.topping or 0.0)
    cc = pc.u1 - pc.u0
    clear = pc.clear if pc.clear > 0 else cc
    l = min(clear + h, cc)
    wu, which = factored_load(model, an, weight)
    ck.combo = which
    if d.phi_mn:
        Mu = wu * l * l / 8.0
        ck.mu_ratio = Mu / float(d.phi_mn)
        if ck.mu_ratio > 1.0 + 1e-9:
            ck.problems.append("Mu over phi Mn")
    if d.phi_vn:
        Vu = wu * max(clear / 2.0 - h / 2.0, 0.0)
        ck.vu_ratio = Vu / float(d.phi_vn)
        if ck.vu_ratio > 1.0 + 1e-9:
            ck.problems.append("Vu over phi Vn")
    if d.unit_E and d.unit_I and d.width > 0:
        EI = float(d.unit_E) * float(d.unit_I) / float(d.width)  # per metre of width
        sus, live = service_loads(model, an, weight)
        k = 5.0 * l ** 4 / (384.0 * EI)
        r_live = k * live / (l / 360.0)
        r_tot = k * ((1.0 + LAMBDA_DELTA) * sus + live) / (l / float(d.defl_total or 240.0))
        ck.defl_ratio = max(r_live, r_tot)
        if ck.defl_ratio > 1.0 + 1e-9:
            ck.problems.append("deflection over its limit")
    if ck.problems and ck.status == "OK":
        ck.status = "NG"


def deck_checks(model, areas: Optional[Sequence[str]] = None, decks: Optional[dict] = None) -> List[DeckCheck]:
    """The check of every span of every panel of the deck floors (``areas``: these only;
    ``decks``: {section: product} tried in place of the sections' own).  A span fails (NG)
    when its superimposed load is over the allowable one, or for a problem of the panel: a cut
    panel narrower than the product's narrowest (``min_width``), a precast unit whose bearing
    (half the beam's width where the floor goes on past the beam, else its whole width) is
    shorter than the product's ``min_bearing``."""
    import numpy as np
    out = []
    names = list(areas) if areas is not None else list(model.areas)
    decks = decks or {}
    layouts = {}
    for an in names:
        a = model.areas.get(an)
        lay = deck_layout(model, an, decks.get(a.section) if a is not None else None)
        if lay is not None:
            P = np.array([model.points[p].xyz for p in a.points], float)
            lay._poly2 = np.array([[(p - lay.origin) @ lay.e1, (p - lay.origin) @ lay.e2] for p in P])
            layouts[an] = lay
    continuous_spans(model, layouts, decks)
    tol = max(getattr(model.options, "merge_tolerance", 1e-3), 1e-9) * 2
    for an, lay in layouts.items():
        a = model.areas[an]
        d = decks.get(a.section) or model.shell_sections[a.section].deck
        w, _ = superimposed_load(model, an)
        mat = model.materials.get(model.shell_sections[a.section].material)
        wts = deck_weight(d, float(getattr(mat, "weight_density", 0.0) or 0.0) if mat is not None else 0.0)
        for pan in lay.panels:
            vm = 0.5 * (pan.v0 + pan.v1)
            narrow = []
            if pan.cut and d.min_width and (pan.v1 - pan.v0) < float(d.min_width) * (1 - 1e-9):
                narrow.append("cut panel narrower than the product's narrowest")
            for k, pc in enumerate(pan.pieces):
                probs = list(narrow)
                L = pc.clear if d.span_basis == "clear" else (pc.u1 - pc.u0)
                fa, fb = pc.supports
                if d.kind != "metal_deck" and d.min_bearing:
                    for u, f, sgn in ((pc.u0, fa, -1.0), (pc.u1, fb, 1.0)):
                        if not f:
                            continue
                        t2 = _frame_width(model, f)
                        q = lay.origin + lay.e1 * (u + sgn * (0.5 * t2 + 2 * tol)) + lay.e2 * vm
                        bearing = 0.5 * t2 if _beyond(layouts, q, tol) else t2
                        if bearing < float(d.min_bearing) * (1 - 1e-9):
                            probs.append(f"bearing on {support_text(f)} shorter than the product's minimum")
                if not fa and not fb:
                    out.append(DeckCheck(an, a.section, pan.index, k, L, 0, w, None, None, "No support", cut=pan.cut,
                                         problems=probs))
                    continue
                if not (fa and fb):
                    out.append(DeckCheck(an, a.section, pan.index, k, pc.u1 - pc.u0, 0, w, None, None, "Cantilever",
                                         cut=pan.cut, problems=probs))
                    continue
                allow, shore, how = allowable_load(d, L, pc.n_spans)
                if allow is None:
                    ck = DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, None, None, "No capacity",
                                   shore, cut=pan.cut, problems=probs)
                    _strength(model, an, d, pc, ck, wts)
                    if ck.mu_ratio is not None or ck.vu_ratio is not None:  # (a typed strength: its result)
                        ck.status = "NG" if ck.problems else "OK"
                    out.append(ck)
                    continue
                ratio = w / allow if allow > 0 else math.inf
                ok = ratio <= 1.0 + 1e-9 and not probs
                ck = DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, allow, ratio,
                               "OK" if ok else "NG", shore, how, pan.cut, probs)
                _strength(model, an, d, pc, ck, wts)
                out.append(ck)
    return out


# ------------------------------------------------------------------------ quantities
@dataclass
class DeckQuantity:
    section: str
    product: str
    full: int  # panels of the product's width (precast: units, one per span)
    cut: int
    length_full: float  # their total length along the span
    length_cut: float
    area: float  # floor covered


def deck_quantities(model) -> List[DeckQuantity]:
    """Panels per deck section: whole and cut, their count and total length (a metal deck:
    one panel per strip of a floor; precast units: one per span between two beams)."""
    out: Dict[str, DeckQuantity] = {}
    for an in model.areas:
        lay = deck_layout(model, an)
        if lay is None:
            continue
        sn = model.areas[an].section
        d = model.shell_sections[sn].deck
        q = out.setdefault(sn, DeckQuantity(sn, " ".join(x for x in (d.product, d.variant) if x) or "typed",
                                            0, 0, 0.0, 0.0, 0.0))
        for pan in lay.panels:
            units = [pc for pc in pan.pieces] if d.kind == "metal_deck" else \
                [pc for pc in pan.pieces if pc.supports[0] or pc.supports[1]] or pan.pieces
            if d.kind == "metal_deck":
                n, length = (1 if pan.pieces else 0), sum(pc.u1 - pc.u0 for pc in pan.pieces)
            else:
                n, length = len(units), sum(pc.u1 - pc.u0 for pc in units)
            if pan.cut:
                q.cut += n
                q.length_cut += length
            else:
                q.full += n
                q.length_full += length
            q.area += sum(pc.u1 - pc.u0 for pc in pan.pieces) * (pan.v1 - pan.v0)
    return list(out.values())


# ------------------------------------------------------------------------ selection
def suggest_products(model, catalogs=None) -> List[Tuple[str, str, Optional[str], str]]:
    """For each deck section from a catalog: [(section, its variant, the first variant of the
    same product and concrete that passes every span of its floors - None: none passes -,
    note)].  The variants are tried in the catalog's order, lightest first for a metal deck
    (sheet weight)."""
    from ..model import deck as D
    cats = D.catalogs() if catalogs is None else catalogs
    out = []
    used = {a.section for a in model.areas.values()}
    for sn, sec in model.shell_sections.items():
        d = getattr(sec, "deck", None)
        if d is None or sn not in used:
            continue
        if not d.product or d.edited:
            out.append((sn, d.variant, None, "typed product: no catalog line to choose from"))
            continue
        found = next(((p, c, pr) for p, c in cats if c["country"] == d.country and c["company"] == d.company
                      for pr in c["products"] if pr["name"] == d.product), None)
        if found is None:
            out.append((sn, d.variant, None, "the catalog of this product is not installed"))
            continue
        path, cat, prod = found
        topping = d.topping * model.units.factor("length") / D.LENGTH_UNITS[cat["units"]["length"]]
        variants = D.product_variants(prod)
        if prod["kind"] == "metal_deck":
            wt = {v.get("name"): float(v.get("weight") or 0) for v in prod.get("variants", [])}
            variants.sort(key=lambda v: wt.get(v, 0.0))
        pick = None
        for v in variants:
            nd = D.deck_from_product(cat, prod, v, round(topping, 6), model.units, path)
            if not nd.tables:
                continue
            for k in ("layout_from", "layout_offset", "shored", "min_width", "min_bearing", "allowable", "max_span"):
                setattr(nd, k, getattr(d, k))
            rows = [c for c in deck_checks(model, decks={sn: nd}) if c.section == sn]
            if rows and all(c.status in ("OK", "Cantilever") for c in rows):
                pick = v
                break
        out.append((sn, d.variant, pick, "" if pick else "no variant passes every span"))
    return out
