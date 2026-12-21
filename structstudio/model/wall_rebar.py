"""The bars of a concrete wall, as a property of the wall itself (Detailing > Add/Edit Wall Rebar;
2026-12-22): the distributed web bars each way and, at each end, boundary bars with or without
boundary element ties - and the ACI 318-19 detailing checks of what is given.

Read from the standard's pages (ACI 318M-19, page images checked): Table 11.6.1 (p. 171), 11.7.2.1,
11.7.2.3, 11.7.3.1 (pp. 171-172), 18.10.2.1 and 18.10.2.2 (p. 318), 18.10.6.4 (b), (e), (f), (g)
and Table 18.10.6.4(g) (pp. 325-326), 18.10.6.5 and Table 18.10.6.5(b) (p. 330), 18.7.5.3 (pp. 308-309).
The ACI 318-19 errata were not on hand when this was written (to be checked).

What this module takes as its own reading (said in the messages): a wall is a special structural
wall (18.10) when the project's seismic detailing is Special, else Chapter 11 applies
(cast-in-place, deformed bars); the clauses whose trigger needs the forces (Vu against
0.04 phi alpha_c lambda sqrt(f'c) Acv, 0.083 and 0.17 lambda sqrt(f'c) Acv; whether special
boundary elements are required by 18.10.6.2 / 18.10.6.3; c for 18.10.6.4(a), (c)) are not
decided here - the checks take the side that needs no forces and say so; every boundary bar is
taken as held by a hoop corner or a crosstie; hu (18.10.6.4(b)) is taken as the wall's height
in its story; the critical section of Table 18.10.6.5(b) is taken at the bottom of a wall stack, the walls
starting less than lw above it within its reach (Mu/4Vu needs the forces);
bc1 = the boundary length less the cover at the wall's end, bc2 = the thickness less two covers
(Fig. R18.10.6.4b), Ag = lbe b and Ach = bc1 bc2 (R18.10.6.4)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .base import q

BOUNDARY = ("None", "Ties", "Special")
BOUNDARY_TEXT = {"None": "No boundary element", "Ties": "Boundary bars with ties",
                 "Special": "Special boundary element"}


@dataclass
class WallRebar:
    """``size`` @ ``spacing`` vertical and ``h_size`` @ ``h_spacing`` horizontal in each of
    ``curtains`` curtains (the web); ``boundary`` at each end of the wall: "None" (the web bars to
    the ends), "Ties" (``be_bars`` bars of ``be_size`` over ``be_length`` at each end, held by
    ties ``tie_size`` @ ``tie_spacing``) or "Special" (the same as a special boundary element of
    ACI 318-19 18.10.6.4, ``tie_legs`` legs across the thickness - 0: one per pair of bars).
    ``cover``: clear cover to the ties (0: the project's column cover)."""

    material: str = ""
    size: str = ""
    spacing: float = q("length", 0.2)
    curtains: int = 2
    h_size: str = ""
    h_spacing: float = q("length", 0.2)
    boundary: str = "None"
    be_length: float = q("length", 0.0)
    be_bars: int = 0
    be_size: str = ""
    tie_size: str = ""
    tie_spacing: float = q("length", 0.1)
    tie_legs: int = 0
    cover: float = q("length", 0.0)


WALL_REBAR_TYPES = (WallRebar,)


def wall_bars(model, area) -> Optional[WallRebar]:
    """The wall's bars: its own (``Area.wall_rebar``), else those a wall hinge of 22 Dec 2026 kept
    (before the bars were the wall's own), else None."""
    r = getattr(area, "wall_rebar", None)
    if r is not None:
        return r
    wh = getattr(area, "wall_hinge", None)
    if wh is not None and getattr(wh, "bar_size", ""):
        n = int(getattr(wh, "end_bars", 0) or 0)
        return WallRebar(material=wh.bar_material, size=wh.bar_size, spacing=wh.spacing, curtains=wh.curtains,
                         boundary="Ties" if n > 0 else "None", be_length=wh.end_length if n > 0 else 0.0,
                         be_bars=n, be_size=wh.end_bar_size)
    return None


def boundary_bars(r: WallRebar) -> Tuple[int, str, float]:
    """(number of bars, size, zone length) at each end - the boundary bars, none without a boundary."""
    if r.boundary in ("Ties", "Special") and r.be_bars > 0 and r.be_length > 0:
        return r.be_bars, r.be_size, r.be_length
    return 0, "", 0.0


# ------------------------------------------------------------------ geometry of walls
def wall_geometry(model, area) -> Optional[dict]:
    """A vertical rectangular wall's length, height, bottom and top z and plan ends (model units),
    or None (not four corners, not upright)."""
    pts = [model.points[p].xyz for p in area.points if p in model.points]
    if len(pts) != 4:
        return None
    zs = sorted(p[2] for p in pts)
    zb, zt = zs[0], zs[-1]
    if zt - zb <= 0:
        return None
    tol = 1e-6 * max(1.0, zt - zb)
    bot = [p for p in pts if abs(p[2] - zb) <= tol]
    top = [p for p in pts if abs(p[2] - zt) <= tol]
    if len(bot) != 2 or len(top) != 2:
        return None
    lw = math.dist(bot[0][:2], bot[1][:2])
    if lw <= 0:
        return None
    ends = tuple(sorted([(round(bot[0][0], 6), round(bot[0][1], 6)), (round(bot[1][0], 6), round(bot[1][1], 6))]))
    tends = tuple(sorted([(round(top[0][0], 6), round(top[0][1], 6)), (round(top[1][0], 6), round(top[1][1], 6))]))
    return {"lw": lw, "h": zt - zb, "zb": zb, "zt": zt, "ends": ends, "top_ends": tends}


def wall_stacks(model) -> Dict[str, dict]:
    """{wall: {"below": wall or None, "above": wall or None, "top": z of the stack's top, "base": z
    of its bottom}} - the walls on the same plan line one on another (same ends)."""
    geo = {n: wall_geometry(model, a) for n, a in model.areas.items() if a.type == "Wall"}
    geo = {n: g for n, g in geo.items() if g is not None}
    by_bottom = {}
    for n, g in geo.items():
        by_bottom.setdefault((g["ends"], round(g["zb"], 6)), n)
    above = {}
    for n, g in geo.items():
        if g["top_ends"] != g["ends"]:
            continue
        up = by_bottom.get((g["ends"], round(g["zt"], 6)))
        if up is not None and up != n:
            above[n] = up
    below = {v: k for k, v in above.items()}
    out = {}
    for n, g in geo.items():
        top, k, seen = g["zt"], n, {n}
        while k in above and above[k] not in seen:
            k = above[k]
            seen.add(k)
            top = geo[k]["zt"]
        base, k = g["zb"], n
        seen = {n}
        while k in below and below[k] not in seen:
            k = below[k]
            seen.add(k)
            base = geo[k]["zb"]
        out[n] = {"below": below.get(n), "above": above.get(n), "top": top, "base": base, **g}
    return out


# ------------------------------------------------------------------ checks
def _mm(v_m: float) -> str:
    return f"{v_m * 1000:.0f}"


def _grade_row(fy_mpa: float) -> int:
    """The row of Table 18.10.6.5(b) by the primary bars' fy (MPa): 420, 550 or 690."""
    return 420 if fy_mpa <= 420.0 + 1e-6 else 550 if fy_mpa <= 550.0 + 1e-6 else 690


# Table 18.10.6.5(b): (row) -> ((db multiple, mm) critical, (db multiple, mm) other locations)
T18_10_6_5B = {420: ((6, 150), (8, 200)), 550: ((5, 150), (6, 150)), 690: ((4, 150), (6, 150))}


def wall_rebar_problems(model, name: str, r: WallRebar, stacks: Optional[dict] = None) -> List[Tuple[str, str]]:
    """The detailing problems of wall ``name``'s bars ``r``: [(severity, message)] - "warning" a
    rule broken, "info" a rule that needs the forces, said once."""
    from .project_settings import detailing_code
    from .seismic import frame_kind, seismic_on
    out: List[Tuple[str, str]] = []
    a = model.areas.get(name)
    if a is None:
        return out
    if a.type != "Wall":
        return [("warning", f"{a.type} {name} carries wall bars: only walls take them (Remove Rebar from Selection)")]
    sizes, mats = model.rebar_sizes, model.materials
    lack = [w for w, ok in (("bar material", r.material in mats), ("vertical bar size", r.size in sizes),
                            ("horizontal bar size", r.h_size in sizes)) if not ok]
    if r.boundary in ("Ties", "Special"):
        lack += [w for w, ok in (("boundary bar size", r.be_size in sizes), ("tie size", r.tie_size in sizes)) if not ok]
    if lack:
        return [("warning", f"no {', '.join(lack)}")]
    code = detailing_code(model)
    if code != "ACI 318-19":
        return [("info", f"{code}: the wall rules are not checked (only ACI 318-19 is on hand)")]
    L = model.units.factor("length")
    S = model.units.factor("stress")
    sec = model.shell_sections.get(a.section)
    t = (getattr(sec, "thickness", 0.0) or 0.0) * L
    cmat = mats.get(getattr(sec, "material", "") or "")
    fc = (getattr(cmat, "fc", 0.0) or 0.0) * S / 1e6
    fy = (getattr(mats[r.material], "fy", 0.0) or 0.0) * S / 1e6
    if t <= 0 or fy <= 0:
        return [("warning", "the wall section has no thickness or the bars no fy")]
    st = (stacks if stacks is not None else wall_stacks(model)).get(name)
    lw = st["lw"] * L if st else 0.0
    special = seismic_on(model) and frame_kind(model) == "special"
    db_v, Ab_v = sizes[r.size].diameter * L, sizes[r.size].area * L * L
    Ab_h = sizes[r.h_size].area * L * L
    sv, sh = r.spacing * L, r.h_spacing * L
    if sv <= 0 or sh <= 0 or r.curtains < 1:
        return [("warning", "bar spacings and curtains must be positive")]
    rho_l = r.curtains * Ab_v / (sv * t)
    rho_t = r.curtains * Ab_h / (sh * t)
    if special:
        if rho_l + 1e-9 < 0.0025:
            out.append(("warning", f"vertical web ratio {rho_l:.4f} < 0.0025 (ACI 318-19 18.10.2.1)"))
        if rho_t + 1e-9 < 0.0025:
            out.append(("warning", f"horizontal web ratio {rho_t:.4f} < 0.0025 - allowed down to Table 11.6.1 only "
                                   "where Vu <= 0.083 lambda sqrt(f'c) Acv (ACI 318-19 18.10.2.1)"))
        for what, s in (("vertical", sv), ("horizontal", sh)):
            if s > 0.450 + 1e-6:
                out.append(("warning", f"{what} bars @{_mm(s)} > 450 mm (ACI 318-19 18.10.2.1)"))
        hw = (st["top"] - st["base"]) * L if st else 0.0
        if r.curtains < 2 and lw > 0 and hw / lw >= 2.0 - 1e-9:
            out.append(("warning", f"one curtain: two are needed where hw/lw = {hw / lw:.2f} >= 2 "
                                   "(ACI 318-19 18.10.2.2)"))
        elif r.curtains < 2:
            out.append(("info", "one curtain: two are needed where Vu > 0.17 lambda sqrt(f'c) Acv "
                                "(ACI 318-19 18.10.2.2)"))
    else:
        small = db_v <= 0.016 + 1e-6
        min_l = 0.0012 if (small and fy >= 420.0 - 1e-6) else 0.0015
        db_h = sizes[r.h_size].diameter * L
        min_t = 0.0020 if (db_h <= 0.016 + 1e-6 and fy >= 420.0 - 1e-6) else 0.0025
        if rho_l + 1e-9 < min_l:
            out.append(("warning", f"vertical web ratio {rho_l:.4f} < {min_l} (ACI 318-19 Table 11.6.1)"))
        if rho_t + 1e-9 < min_t:
            out.append(("warning", f"horizontal web ratio {rho_t:.4f} < {min_t} (ACI 318-19 Table 11.6.1)"))
        smax = min(3 * t, 0.450)
        for what, s, cl in (("vertical", sv, "11.7.2.1"), ("horizontal", sh, "11.7.3.1")):
            if s > smax + 1e-6:
                out.append(("warning", f"{what} bars @{_mm(s)} > {_mm(smax)} mm, the lesser of 3h and 450 mm "
                                       f"(ACI 318-19 {cl})"))
        if t > 0.250 + 1e-6 and r.curtains < 2:
            out.append(("warning", f"one curtain in a wall {_mm(t)} mm thick: two layers over 250 mm "
                                   "(ACI 318-19 11.7.2.3)"))
    n, bsz, lbe = boundary_bars(r)
    if r.boundary in ("Ties", "Special") and (n <= 0 or lbe <= 0):
        out.append(("warning", "a boundary needs its bars and its length"))
        return out
    lbe *= L
    if lw > 0 and 2 * lbe > lw + 1e-9:
        out.append(("warning", f"the two boundaries ({_mm(lbe)} mm each) are longer than the wall"))
        return out
    if not special:
        return out
    # --- special structural walls: the boundaries
    db_b = sizes[bsz].diameter * L if n else db_v
    Ab_b = sizes[bsz].area * L * L if n else 0.0
    row = _grade_row(fy)
    (kc, cc), (ko, co) = T18_10_6_5B[row]
    # (the critical section at the stack's base; this wall within lw above it - Mu/4Vu needs the forces)
    critical = st is not None and (st["zb"] - st["base"]) * L < lw - 1e-9
    if r.boundary == "None":
        # 18.10.6.5(b): the edge bars' ratio over 2.8/fy needs ties
        x = r.spacing * L  # (the end bars: one bar of each curtain within a bar spacing of the end)
        rho_e = r.curtains * Ab_v / (t * x) if x > 0 else 0.0
        if rho_e > 2.8 / fy + 1e-12:
            out.append(("warning", f"edge bar ratio {rho_e:.4f} > 2.8/fy = {2.8 / fy:.4f}: the edges need ties "
                                   "(ACI 318-19 18.10.6.5(b))"))
        out.append(("info", "special boundary elements: whether they are required needs the forces "
                            "(ACI 318-19 18.10.6.2, 18.10.6.3)"))
        return out
    cov = (r.cover or 0.0) * L
    if cov <= 0:
        from .rebar_defaults import default_cover
        cov = default_cover(model, "Column") * L
    d_tie, A_tie = sizes[r.tie_size].diameter * L, sizes[r.tie_size].area * L * L
    s_tie = r.tie_spacing * L
    rho_b = n * Ab_b / (lbe * t)
    if r.boundary == "Ties" and rho_b <= 2.8 / fy + 1e-12:
        out.append(("info", f"boundary bar ratio {rho_b:.4f} <= 2.8/fy: ties not required (ACI 318-19 18.10.6.5(b))"))
        return out
    # spacing: Table 18.10.6.5(b) (both kinds), and 18.10.6.4(e) for a special boundary element
    k, c_mm = (kc, cc) if critical else (ko, co)
    where = "at the critical section" if critical else "away from the critical section"
    tab = f"the lesser of {k}db and {c_mm} mm {where} (ACI 318-19 Table 18.10.6.5(b))"
    lim = [(min(k * db_b, c_mm * 1e-3), tab)]
    n_face = max(int(math.ceil(n / 2)), 1)
    span = lbe - 2 * (cov + d_tie) - db_b
    hx_l = span / (n_face - 1) if n_face > 1 else span
    hx_t = t - 2 * (cov + d_tie) - db_b
    hx = max(hx_l, hx_t)
    if r.boundary == "Special":
        least = min(lbe, t)
        lim.append((least / 3, "one-third of the boundary element's least dimension (ACI 318-19 18.10.6.4(e))"))
        if row == 420:
            lim.append((6 * db_b, "6db (ACI 318-19 18.7.5.3(b))"))
        elif row == 550:
            lim.append((5 * db_b, "5db (ACI 318-19 18.7.5.3(c))"))
        so = min(0.150, max(0.100, 0.100 + (0.350 - hx) / 3))
        lim.append((so, "so of Eq. 18.7.5.3 (ACI 318-19 18.7.5.3(d))"))
    s_max, why = min(lim, key=lambda x: x[0])
    if s_tie > s_max + 1e-6:
        out.append(("warning", f"boundary ties @{_mm(s_tie)} > {_mm(s_max)} mm: {why}"))
    if hx > 0.350 + 1e-6 and r.boundary == "Ties":
        out.append(("warning", f"bars held {_mm(hx)} mm apart > 350 mm (ACI 318-19 18.7.5.2(e))"))
    if r.boundary == "Special":
        H = st["h"] * L if st else 0.0
        if H > 0 and t + 1e-9 < H / 16:
            out.append(("warning", f"thickness {_mm(t)} mm < hu/16 = {_mm(H / 16)} mm, hu the story height "
                                   "(ACI 318-19 18.10.6.4(b))"))
        hx_max = min(0.350, 2 * t / 3)
        if hx > hx_max + 1e-6:
            out.append(("warning", f"bars held {_mm(hx)} mm apart > {_mm(hx_max)} mm, the lesser of 350 mm and "
                                   "2b/3 (ACI 318-19 18.10.6.4(f))"))
        if lbe - cov > 2 * t + 1e-6:
            out.append(("info", f"a hoop leg over 2b = {_mm(2 * t)} mm: use overlapping hoops "
                                "(ACI 318-19 18.10.6.4(f))"))
        bc1, bc2 = lbe - cov, t - 2 * cov
        if bc1 > 0 and bc2 > 0 and fc > 0:
            Ag, Ach = lbe * t, bc1 * bc2
            need = max(0.3 * (Ag / Ach - 1) * fc / fy, 0.09 * fc / fy)
            legs = r.tie_legs if r.tie_legs > 0 else n_face
            for leg_n, bc, what in ((legs, bc1, "along the wall"), (2, bc2, "across the thickness")):
                have = leg_n * A_tie / (s_tie * bc)
                if have + 1e-12 < need:
                    out.append(("warning", f"Ash/(s bc) {what} {have:.4f} < {need:.4f} (ACI 318-19 Table "
                                           "18.10.6.4(g))"))
        out.append(("info", "special boundary element: its length (c - 0.1 lw, c/2) and b >= 300 mm where "
                            "c/lw >= 3/8 need the forces (ACI 318-19 18.10.6.4(a), (c))"))
    return out


def wall_problems(model) -> List[tuple]:
    """(severity, code, message, [areas]) of every wall with bars (Check Model)."""
    out = []
    stacks = wall_stacks(model)
    for n, a in model.areas.items():
        r = getattr(a, "wall_rebar", None)
        if r is None:
            continue
        for sev, msg in wall_rebar_problems(model, n, r, stacks):
            out.append((sev, "WALL_REBAR", f"Wall {n}: {msg}", [n]))
    return out
