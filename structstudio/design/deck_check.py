"""The panels of a deck / precast floor as laid, and its check against the product's table
(Design > Deck / Precast Floor Check) - computed from the model, never stored.  The product
data and the table lookup are in :mod:`structstudio.model.deck`."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..model.deck import SUPERIMPOSED_TYPES, allowable_load, deck_weight
from . import precast as PC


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


def deck_angle(model, aname: str, direction) -> float:
    """(2026-12-16) The local-axes angle (degrees) of floor ``aname`` that lays its panels' span
    (local 1) along the horizontal ``direction`` (x, y, z)."""
    import numpy as np
    from ..mesh.geometry import shell_axes
    a = model.areas[aname]
    P = np.array([model.points[p].xyz for p in a.points], float)
    u = np.array(direction, float)
    u = u / np.linalg.norm(u)
    ax = shell_axes(P, 0.0)
    ang = math.degrees(math.atan2(float(u @ ax[1]), float(u @ ax[0])))
    for cand in (ang, -ang):
        e1 = shell_axes(P, cand)[0]
        if float(e1 @ u) > 1 - 1e-6:
            return round(cand, 6)
    return round(ang, 6)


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
    lf, off = d.layout_from, float(d.layout_offset or 0.0)
    if getattr(a, "deck_layout", None):  # (the floor's own arrangement)
        lf, off = a.deck_layout, (float(a.deck_offset or 0.0) if a.deck_layout == "manual" else 0.0)
    if lf == "manual":
        lf = "start"
    for i, (v0, v1) in enumerate(panel_bounds(vmin, vmax, float(d.width), lf, off)):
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
    # a typed precast unit's computed values (SI): phi_mn (N m / m), phi_vc (N / m), camber (m), cls
    calc: Dict[str, object] = field(default_factory=dict)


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


def precast_strength(model, d, material: str):
    """The computed strength of a typed (manual) precast product (SI), or None."""
    from . import precast as PC
    if not PC.designable(d):
        return None
    mat = model.materials.get(material)
    fc_top = float(getattr(mat, "fc", 0.0) or 0.0) if mat is not None else 0.0
    try:
        return PC.from_deck(d, model.units, fc_top)
    except ValueError:
        return None


def _precast(model, an: str, d, pc, ck: "DeckCheck", weight: float, ps) -> None:
    """A typed precast unit's own strength (owner's ask: computed from what was typed, like a steel
    member's): a simple span l = clear + h, at most the centres (6.2.5.2); Mu = wu l^2 / 8 against
    phi Mn, Vu at h/2 from the face against phi Vc there (Table 22.5.6.2 with that section's
    Vu dp / Mu); deflection per metre with the composite Ec I: live <= l / 360, and after the
    partitions (1 + lambda) x the superimposed dead + live <= l / defl_total (the unit's own weight
    and the topping's come with the camber, before them); the camber at erection (prestress
    less those weights, the unit alone) and the class of the bottom fibre (24.5.2.1) told.
    D/C: the largest of the three."""
    L, F = model.units.factor("length"), model.units.factor("force")
    A_ = F / L ** 2
    h = (float(d.h) + float(d.topping or 0.0)) * L
    cc = (pc.u1 - pc.u0) * L
    clear = pc.clear * L if pc.clear > 0 else cc
    l = min(clear + h, cc)
    wu, which = factored_load(model, an, weight)
    wu *= A_
    ck.combo = which
    Mu = wu * l * l / 8.0
    ck.mu_ratio = Mu / ps.phi_mn if ps.phi_mn > 0 else math.inf
    x = (l - clear) / 2.0 + h / 2.0
    Vu = wu * max(l / 2.0 - x, 0.0)
    vc = ps.phi_vc(x, l)
    ck.vu_ratio = Vu / vc if vc > 0 else math.inf
    sus, live = service_loads(model, an, weight)
    sw = max([float(p.self_weight_multiplier) for p in model.load_patterns.values()] + [0.0])
    sup = max(sus - sw * weight, 0.0) * A_
    live *= A_
    k = 5.0 * l ** 4 / (384.0 * ps.EI) if ps.EI > 0 else math.inf
    r_live = k * live / (l / 360.0)
    r_tot = k * ((1.0 + LAMBDA_DELTA) * sup + live) / (l / float(d.defl_total or 240.0))
    ck.defl_ratio = max(r_live, r_tot)
    for r, what in ((ck.mu_ratio, "Mu over phi Mn"), (ck.vu_ratio, "Vu over phi Vc"),
                    (ck.defl_ratio, "deflection over its limit")):
        if r > 1.0 + 1e-9:
            ck.problems.append(what)
    ck.ratio = max(ck.mu_ratio, ck.vu_ratio, ck.defl_ratio)
    w_own = weight * A_ * ps.b  # per panel
    M_own = w_own * l * l / 8.0
    M_sup = (sup + live) * ps.b * l * l / 8.0
    if d.shored:
        ft = ps.bottom_stress(0.0, M_own + M_sup)
    else:
        ft = ps.bottom_stress(M_own, M_sup)
    cls = ps.service_class(ft)
    up = ps.camber(l) - 5.0 * w_own * l ** 4 / (384.0 * ps.Ec * ps.I_unit) if ps.I_unit > 0 else 0.0
    ck.calc = {"phi_mn": ps.phi_mn, "phi_vc": vc, "camber": up, "cls": cls}
    if cls != "U":
        ck.notes.append(f"Class {cls} (bottom tension over 0.62 sqrt(f'c)): the deflection on the gross section is "
                        "not valid (24.2.3.9)")
    ck.notes += ps.notes
    ck.status = "NG" if ck.problems else "OK"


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
        designed = getattr(d, "design", True)
        ps = precast_strength(model, d, model.shell_sections[a.section].material) if designed else None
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
                if not designed:  # (owner's ask: not checked - it only carries its load)
                    out.append(DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, None, None, "Not checked",
                                         cut=pan.cut, problems=probs))
                    continue
                if ps is not None:  # a typed precast unit: its own computed strength
                    sc = PC.strand_check_deck(d, model.units)  # (20 Dec 2026: the strands' cover and spacing)
                    sprobs = ([f"strands: {x}" for x in sc.lines if ": NG" in x]
                              if sc is not None and not sc.ok else [])
                    ck = DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, None, None, "OK", cut=pan.cut,
                                   problems=probs + sprobs)
                    _precast(model, an, d, pc, ck, wts, ps)
                    out.append(ck)
                    continue
                allow, shore, how = allowable_load(d, L, pc.n_spans)
                if allow is None and getattr(d, "capacity", "table") == "chosen":
                    # (a capacity chosen that does not reach the span: the span fails, said why)
                    ck = DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, None, None, "NG", False, "",
                                   pan.cut, probs + [how])
                    _strength(model, an, d, pc, ck, wts)
                    out.append(ck)
                    continue
                if allow is None and how.startswith("no table for"):
                    # (20 Dec 2026) the catalog has tables, but only of the other way of building: no
                    # capacity is taken from them, and nothing turns this into OK
                    ck = DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, None, None, "No capacity",
                                   False, how, pan.cut, probs)
                    out.append(ck)
                    continue
                if allow is None:
                    ck = DeckCheck(an, a.section, pan.index, k, L, pc.n_spans, w, None, None, "No capacity",
                                   shore, cut=pan.cut, problems=probs)
                    if not d.tables and (d.edited or not d.product):
                        ck.notes.append("metal deck typed in: not designed here (a catalog's tables)"
                                        if d.kind == "metal_deck" else "give the strands and f'c of the units")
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


# ------------------------------------------------------------- top bars over the supports
@dataclass
class TopBars:
    """(2026-12-16) The top bars in the topping over a support where a precast floor runs on into
    the next span: the negative moment of the continuous floor (per metre of width), the bars it
    needs and how far they run past the support's centre each way.  SI: N, m (Mu in N m / m,
    areas in m2 / m)."""

    support: str
    areas: List[str]
    section: str
    left: float  # centre-to-centre spans each side
    right: float
    mu: float = 0.0
    combo: str = ""
    d: float = 0.0
    as_req: float = 0.0
    as_min: float = 0.0
    bar: str = ""
    spacing: float = 0.0
    as_prov: float = 0.0
    ext_left: float = 0.0
    ext_right: float = 0.0
    ld: float = 0.0
    status: str = "OK"
    notes: List[str] = field(default_factory=list)


def three_moment(L: Sequence[float], w: Sequence[float]) -> List[float]:
    """The moments at the supports of a continuous beam on pin supports, the ends free to turn
    (sagging +, hogging -): uniform loads ``w`` on spans ``L``, one EI throughout -
    M(i-1) L(i) + 2 M(i) (L(i) + L(i+1)) + M(i+1) L(i+1) = -(w(i) L(i)^3 + w(i+1) L(i+1)^3) / 4."""
    import numpy as np
    n = len(L)
    if n < 2:
        return [0.0, 0.0]
    A = np.zeros((n - 1, n - 1))
    b = np.zeros(n - 1)
    for i in range(1, n):
        r = i - 1
        A[r, r] = 2.0 * (L[i - 1] + L[i])
        if r > 0:
            A[r, r - 1] = L[i - 1]
        if r < n - 2:
            A[r, r + 1] = L[i]
        b[r] = -(w[i - 1] * L[i - 1] ** 3 + w[i] * L[i] ** 3) / 4.0
    M = np.linalg.solve(A, b)
    return [0.0] + [float(v) for v in M] + [0.0]


def _inflection(L: float, Ma: float, Mb: float, w: float, from_end: bool) -> float:
    """Distance from the end (``from_end``: the right one) where the moment of a span (ends Ma, Mb,
    uniform w) first changes sign from hogging; the whole span when it stays hogging."""
    import numpy as np
    xs = np.linspace(0.0, L, 401)
    M = Ma + (Mb - Ma) * xs / L + w * xs * (L - xs) / 2.0
    if from_end:
        xs, M = (L - xs)[::-1], M[::-1]
    if M[0] >= 0:
        return 0.0
    for k in range(1, len(xs)):
        if M[k] >= 0:
            t = -M[k - 1] / (M[k] - M[k - 1])
            return float(xs[k - 1] + t * (xs[k] - xs[k - 1]))
    return float(L)


def _precast_runs(model, layouts) -> List[List[tuple]]:
    """The runs of precast spans (a topping over the units) that go on over a support into the
    next span - the next piece of the strip, or of the next floor of the same section and span
    direction: [[(area, panel, piece)] in order along the span]."""
    import numpy as np
    ends, pieces, axes = [], {}, {}
    for an, lay in layouts.items():
        sn = model.areas[an].section
        d = model.shell_sections[sn].deck
        if d.kind == "metal_deck" or not d.topping or not getattr(d, "design", True):
            continue
        for pan in lay.panels:
            vm = 0.5 * (pan.v0 + pan.v1)
            for k, pc in enumerate(pan.pieces):
                if not (pc.supports[0] and pc.supports[1]):
                    continue
                key = (an, pan.index, k)
                pieces[key] = pc
                axes[key] = (lay.origin + lay.e1 * 0.5 * (pc.u0 + pc.u1) + lay.e2 * vm, lay.e1)
                for e, (u, f) in enumerate(((pc.u0, pc.supports[0]), (pc.u1, pc.supports[1]))):
                    ends.append((key, f, lay.origin + lay.e1 * u + lay.e2 * vm, lay.e1, sn, 0.5 * lay.width))
    nb: Dict[tuple, set] = {k: set() for k in pieces}
    for i, (ka, fa, pa, da, sa, wa) in enumerate(ends):
        for kb, fb, pb, db, sb, wb in ends[i + 1:]:
            if ka == kb or fa != fb or sa != sb or abs(float(da @ db)) < 0.985:
                continue
            if float(np.linalg.norm(pa - pb)) > max(wa, wb) + 1e-6:
                continue
            nb[ka].add((kb, fa))
            nb[kb].add((ka, fa))
    seen, runs = set(), []
    for k in pieces:
        if k in seen:
            continue
        comp, stack = [], [k]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            stack += [y for y, _ in nb[x]]
        if len(comp) < 2:
            continue
        o, e = axes[comp[0]]
        comp.sort(key=lambda x: float((axes[x][0] - o) @ e))
        runs.append(comp)
    return runs


def _span_loads(model, an: str, d, weight: float):
    """[(combination, w all spans, w live (patterned))] per metre width of floor ``an`` (force /
    area): the loads put on after the topping has set - the area loads (the floor's own weight
    too when it is shored)."""
    loads = area_gravity_loads(model, an)
    ptype = {n: p.type for n, p in model.load_patterns.items()}
    out = []
    for name, s in strength_combos(model):
        wd = wl = 0.0
        for p, f in s.items():
            v = f * loads.get(p, 0.0)
            if ptype.get(p) in LIVE_TYPES + ROOF_TYPES:
                wl += v
            else:
                wd += v
            pat = model.load_patterns.get(p)
            if d.shored and pat is not None and pat.self_weight_multiplier:
                wd += f * float(pat.self_weight_multiplier) * weight
        out.append((name, wd, wl))
    return out


def development_length(db: float, fy: float, fc: float, clear_spacing: float, clear_cover: float,
                       below: float) -> Tuple[float, str]:
    """ld of a deformed bar in tension, ACI 318-19 25.4.2.1 / Table 25.4.2.3 (SI): normalweight
    (lambda 1.0), uncoated (psi_e 1.0), psi_t 1.3 with more than 300 mm of concrete cast below the
    bar, psi_g by fy (Table 25.4.2.5), sqrt(f'c) at most 8.3 MPa (25.4.1.4)."""
    fy_m, rt = fy / 1e6, min(math.sqrt(fc / 1e6), 8.3)
    psi_t = 1.3 if below > 0.300 else 1.0
    psi_g = 1.0 if fy_m <= 420.0 + 1e-6 else (1.15 if fy_m <= 550.0 + 1e-6 else 1.3)
    small = db <= 0.0191 + 1e-9
    if clear_spacing >= 2.0 * db and clear_cover >= db:
        k, row = (2.1 if small else 1.7), "spacing >= 2 db, cover >= db"
    else:
        k, row = (1.4 if small else 1.1), "other cases"
    return max(fy_m * psi_t * psi_g / (k * rt) * db, 0.300), row


def deck_top_bars(model, bar: Optional[str] = None, material: Optional[str] = None) -> List[TopBars]:
    """(2026-12-16) The top bars over the supports of precast floors with a topping that run on
    into the next span (CYPECAD's negatives): per metre of width, the continuous floor on pin
    supports at the supports' centres (spans centre to centre, one EI) under the loads put on
    after the topping has set (the area loads; the floor's own weight too when shored), the
    strength combinations of the deck check, the live loads (live, roof live, snow) on all the
    spans and on the two spans next to the support (ACI 318-19 6.4.2(c)); the moment at the
    support's centre (not reduced to its face).  As: rectangular section 1 m wide, d = the unit's
    depth + the topping - the slab cover (to the bars' centre), the concrete of the section,
    phi 0.90 (tension-controlled checked: eps_t >= 0.005), at least 0.0018 x the topping
    (24.4.3.2); the bars ``bar`` of ``material`` (default: the project's rebar, a 12 mm bar or
    the nearest) at most min(3 h, 450 mm) apart (7.7.2.3); each way past the support's centre:
    the farthest point of inflection + max(d, 12 db, ln / 16) (7.7.3.8.4, taken for all the
    bars), and at least half the support + ld (25.4.2.1, Table 25.4.2.3)."""
    import numpy as np
    from ..model.deck import deck_weight
    from ..model.project_settings import default_material
    from ..model.rebar_defaults import default_cover
    L_ = model.units.factor("length")
    F_ = model.units.factor("force")
    S_ = model.units.factor("stress")
    A_ = model.units.factor("force") / model.units.factor("length") ** 2  # force / area -> N / m2
    material = material or getattr(model.design, "deck_top_material", "") or None
    bar = bar or getattr(model.design, "deck_top_bar", "") or None
    mat_name = material or default_material(model, "rebar")
    bm = model.materials.get(mat_name)
    sizes = model.rebar_sizes
    if not bar or bar not in sizes:
        bar = min(sizes, key=lambda n: (abs(sizes[n].diameter * L_ - 0.012), n)) if sizes else ""
    layouts = {}
    for an in model.areas:
        lay = deck_layout(model, an)
        if lay is not None:
            layouts[an] = lay
    out: Dict[tuple, TopBars] = {}
    for run in _precast_runs(model, layouts):
        pcs = [layouts[an].panels[pi].pieces[k] for an, pi, k in run]
        Ls = [(p.u1 - p.u0) * L_ for p in pcs]
        an0 = run[0][0]
        sn = model.areas[an0].section
        sec = model.shell_sections[sn]
        d = sec.deck
        mat = model.materials.get(sec.material)
        wts = {}
        for an, _pi, _k in run:
            if an not in wts:
                m_ = model.materials.get(model.shell_sections[model.areas[an].section].material)
                wts[an] = _span_loads(model, an, d, deck_weight(d, float(getattr(m_, "weight_density", 0.0) or 0.0)
                                                                 if m_ is not None else 0.0))
        n = len(pcs)
        ncombo = len(wts[an0])
        for j in range(1, n):  # interior support between span j-1 and j
            shared = [x for x in pcs[j - 1].supports if x and x in pcs[j].supports]
            if not shared:
                continue
            f = shared[0]
            best = (0.0, "", None)
            reach = [0.0, 0.0]
            for c in range(ncombo):
                wd = [wts[an][c][1] * A_ for an, _pi, _k in run]
                wl = [wts[an][c][2] * A_ for an, _pi, _k in run]
                for pattern in ("all", "adjacent"):
                    w = [wd[i] + (wl[i] if pattern == "all" or i in (j - 1, j) else 0.0) for i in range(n)]
                    M = three_moment(Ls, w)
                    if M[j] < -1e-9:
                        reach[0] = max(reach[0], _inflection(Ls[j - 1], M[j - 1], M[j], w[j - 1], True))
                        reach[1] = max(reach[1], _inflection(Ls[j], M[j], M[j + 1], w[j], False))
                    if -M[j] > best[0]:
                        best = (-M[j], wts[an0][c][0], pattern)
            if best[0] <= 0:
                continue
            key = (tuple(sorted({run[j - 1][0], run[j][0]})), f)
            row = out.get(key)
            if row is not None and row.mu >= best[0]:
                continue
            row = TopBars(f, list(key[0]), sn, Ls[j - 1], Ls[j], best[0],
                          f"{best[1]} (live: {'all spans' if best[2] == 'all' else 'the two spans'})")
            _design_top_bars(model, row, d, mat, bm, bar, mat_name, reach, pcs[j - 1], pcs[j], f, L_, S_)
            out[key] = row
    return sorted(out.values(), key=lambda r: (r.areas, str(r.support)))


def _design_top_bars(model, row: TopBars, d, mat, bm, bar, mat_name, reach, left, right, f, L_, S_) -> None:
    from ..model.rebar_defaults import default_cover
    from .interaction import beta1
    h = (float(d.h) + float(d.topping)) * L_
    top = float(d.topping) * L_
    cover = default_cover(model, "Slab") * L_
    row.d = h - cover
    fc = float(getattr(mat, "fc", 0.0) or 0.0) * S_ if mat is not None else 0.0
    fy = float(getattr(bm, "fy", 0.0) or 0.0) * S_ if bm is not None else 0.0
    if fc <= 0 or fy <= 0 or row.d <= 0:
        row.status = "NG"
        row.notes.append("no f'c of the section's concrete" if fc <= 0 else
                         (f"no fy of the bars ({mat_name or 'no rebar material'})" if fy <= 0 else "no depth"))
        return
    b = 1.0
    Rn = row.mu / (0.9 * b * row.d ** 2)
    k = 2.0 * Rn / (0.85 * fc)
    if k >= 1.0:
        row.status = "NG"
        row.notes.append("the section is too shallow for this moment")
        return
    row.as_req = 0.85 * fc / fy * (1.0 - math.sqrt(1.0 - k)) * b * row.d
    a = row.as_req * fy / (0.85 * fc * b)
    c = a / beta1(fc)
    eps_t = 0.003 * (row.d - c) / c if c > 0 else math.inf
    if eps_t < 0.005:
        row.status = "NG"
        row.notes.append(f"not tension-controlled (eps_t {eps_t:.4f} < 0.005)")
    row.as_min = 0.0018 * top * b
    need = max(row.as_req, row.as_min)
    rs = model.rebar_sizes.get(bar)
    if rs is None:
        row.status = "NG"
        row.notes.append("no bar size")
        return
    Ab, db = rs.area * L_ * L_, rs.diameter * L_
    smax = min(3.0 * h, 0.450)
    s = min(math.floor(Ab / need / 0.005 + 1e-9) * 0.005, smax)
    if s < max(2 * db, 0.05):
        row.status = "NG"
        row.notes.append(f"{bar} would be closer than {max(2 * db, 0.05) * 1000:.0f} mm: a larger bar")
        s = max(s, 1e-3)
    row.bar, row.spacing, row.as_prov = bar, s, Ab / s
    ld, why = development_length(db, fy, fc, s - db, cover - db / 2, top - cover)
    row.ld = ld
    ext = max(row.d, 12 * db)
    out = []
    for side, (reach_i, pc) in enumerate(((reach[0], left), (reach[1], right))):
        ln = pc.clear * L_ if pc.clear > 0 else (pc.u1 - pc.u0) * L_
        half = 0.5 * _frame_width(model, f) * L_
        e = max(reach_i + max(ext, ln / 16.0), half + ld)
        out.append(math.ceil(e / 0.05 - 1e-9) * 0.05)
    row.ext_left, row.ext_right = out
    if why != "spacing >= 2 db, cover >= db":
        row.notes.append(f"ld: {why}")
