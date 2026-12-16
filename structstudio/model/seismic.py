"""Seismic detailing of concrete frames (2026-12-09): one switch for the project (Design > Concrete
Frame Design > View/Revise Preferences) - on, the beams take closer stirrups (hoops) over 2h from
each support's face and the columns closer ties over lo at each end, at no more than the spacing
ACI 318-19 allows for the frame chosen; off, neither (each beam section's stirrups over its own
zone, the columns' ties at one spacing).

Special moment frames: beams 18.6.4.1 (2h), 18.6.4.4 (s <= d/4, 6 db (5 db for fy above 420 MPa)
of the smallest longitudinal bar, 150 mm), 18.6.4.6 (d/2 elsewhere); columns 18.7.5.1 (lo),
18.7.5.3 (s <= b/4, 6 db (5 db), so = 100 + (350 - hx)/3 between 100 and 150 mm), 18.7.5.5 (6 db
(5 db), 150 mm beyond lo).  Intermediate: beams 18.4.2.4 (s <= d/4, 8 db (6 db), 24 dtie, 300 mm over 2h),
18.4.2.5 (d/2); columns 18.4.3.3 (so <= 8 db (6 db), 24 dtie, b/2, 300 mm over lo).  A guide to the
detailing, not a strength check."""
from __future__ import annotations

from typing import List, Optional, Tuple

FRAMES = [("special", "Special"), ("intermediate", "Intermediate")]
# (2026-12-15) the choice in Project Settings > Seismic, as ACI 318-19 names the frames: none
# (no seismic detailing - the default), intermediate (18.4), special (18.6 / 18.7)
LEVELS = [("none", "None"), ("intermediate", "Intermediate"), ("special", "Special")]
STEP = 0.025  # m: a spacing given is rounded down to this


def seismic_on(model) -> bool:
    p = getattr(model.design, "concrete_frame", None)
    return bool(getattr(p, "seismic", False))


def seismic_level(model) -> str:
    """"none", "intermediate" or "special" (:data:`LEVELS`)."""
    return frame_kind(model) if seismic_on(model) else "none"


def set_seismic_level(model, level: str) -> None:
    p = model.design.concrete_frame
    p.seismic = level in ("intermediate", "special")
    if p.seismic:
        p.seismic_frame = level


def frame_kind(model) -> str:
    p = getattr(model.design, "concrete_frame", None)
    k = getattr(p, "seismic_frame", "special")
    return k if k in dict(FRAMES) else "special"


def _fy_mpa(model, material: str) -> float:
    mat = model.materials.get(material) if material else None
    return (getattr(mat, "fy", 0.0) or 0.0) * model.units.factor("stress") / 1e6


def round_down(s: float) -> float:
    """A spacing (m) rounded down to 25 mm (at least 50 mm)."""
    return max(0.05, int(s / STEP + 1e-9) * STEP)


def beam_end_limit(model, d: float, db_min: float, tie_d: float, fy_mpa: float) -> Tuple[float, str]:
    """(the largest stirrup spacing over 2h at a support, m; the clause) - ``d`` the effective
    depth, ``db_min`` the smallest longitudinal bar (m)."""
    hi = fy_mpa > 420.0 + 1e-6
    if frame_kind(model) == "intermediate":
        s = min(d / 4, (6 if hi else 8) * db_min, 24 * tie_d, 0.300)
        return s, "ACI 318-19 18.4.2.4"
    return min(d / 4, (5 if hi else 6) * db_min, 0.150), "ACI 318-19 18.6.4.4"


def beam_mid_limit(model, d: float) -> Tuple[float, str]:
    return d / 2, ("ACI 318-19 18.4.2.5" if frame_kind(model) == "intermediate" else "ACI 318-19 18.6.4.6")


def column_end_limit(model, b_min: float, db: float, tie_d: float, hx: float, fy_mpa: float) -> Tuple[float, str]:
    """(the largest tie spacing over lo, m; the clause) - ``b_min`` the least side, ``hx`` the
    largest centre spacing of the bars the ties hold (m)."""
    hi = fy_mpa > 420.0 + 1e-6
    if frame_kind(model) == "intermediate":
        return min((6 if hi else 8) * db, 24 * tie_d, b_min / 2, 0.300), "ACI 318-19 18.4.3.3"
    so = min(0.150, max(0.100, 0.100 + (0.350 - hx) / 3))
    return min(b_min / 4, (5 if hi else 6) * db, so), "ACI 318-19 18.7.5.3"


def column_mid_limit(model, db: float, fy_mpa: float = 0.0) -> Optional[Tuple[float, str]]:
    """Beyond lo (special frames only), 18.7.5.5: the least of 150 mm, 6 db of the smallest
    Grade 420 longitudinal bar and 5 db of the smallest Grade 550 one."""
    if frame_kind(model) == "intermediate":
        return None
    hi = fy_mpa > 420.0 + 1e-6
    return min((5 if hi else 6) * db, 0.150), "ACI 318-19 18.7.5.5"


def _mm(v: float) -> str:
    return f"{v * 1000:.0f}"


def _over(value: float, limit: float) -> str:
    """'75 > 74.75' (mm): a value above its limit, with the fewest decimals at which the two
    read as different - never '75 > 75' (DS06: a limit of 74.75 mm was shown as 75)."""
    a = b = ""
    for nd in (0, 1, 2, 3):
        a, b = f"{value * 1000:.{nd}f}", f"{limit * 1000:.{nd}f}"
        if float(a) > float(b):
            break
    trim = lambda t: t.rstrip("0").rstrip(".") if "." in t else t  # noqa: E731  ("75.0" -> "75")
    return f"{trim(a)} > {trim(b)}"


# ---------------------------------------------------------------- beams
def beam_zone_limits(model, r, section: str, zk: str):
    """(limit m, clause) for the stirrups of zone ``zk`` of span bars ``r`` in ``section`` (a
    support's: over 2h; the midspan's: d/2), or None (no section, no bars)."""
    from .reinforcement import section_shape
    L = model.units.factor("length")
    shape = section_shape(model, section)
    z = r.zones.get(zk)
    if shape is None or "h" not in shape or z is None or z.is_empty():
        return None
    sizes = model.rebar_sizes

    def d_(sz):
        return sizes[sz].diameter * L if sz in sizes else 0.0
    td = d_(z.stirrup_size)
    dias = [x for lay in z.top_layers() + z.bottom_layers() for x in lay.diameters(d_) if x]
    if not dias:
        return None
    top = max((x for lay in z.top_layers()[:1] for x in lay.diameters(d_)), default=max(dias))
    d = shape["h"] - r.cover * L - td - top / 2
    if zk == "mid":
        return beam_mid_limit(model, d)
    return beam_end_limit(model, d, min(dias), td, _fy_mpa(model, r.long_material))


def span_seismic_problems(model, span, r, section: str, keys=None) -> List[str]:
    """The span's stirrups farther apart than the frame chosen allows (seismic detailing on)."""
    if not seismic_on(model) or r is None:
        return []
    from .beam_rebar import ZONE_TITLES, zone_keys
    L = model.units.factor("length")
    out = []
    for zk in (keys or zone_keys(span)):
        lim = beam_zone_limits(model, r, section, zk)
        z = r.zones.get(zk)
        if lim is None or z is None:
            continue
        s, clause = lim
        if z.stirrup_spacing * L > s + 1e-6:
            where = "cantilever" if span.kind == "cantilever" else ZONE_TITLES[zk].lower()
            out.append(f"{section}: {where} stirrups @{_over(z.stirrup_spacing * L, s)} mm ({clause})")
    return out


# ---------------------------------------------------------------- columns
def column_limits(model, frame: str, r):
    """((end limit m, clause), (beyond-lo limit or None), lo model units) for column ``frame``
    with bars ``r``, or None."""
    from .column_rebar import end_length_lo
    L = model.units.factor("length")
    sec = model.frame_sections.get(model.frames[frame].section)
    sizes = model.rebar_sizes
    if sec is None or not sec.t3 or r.bar_size not in sizes:
        return None
    db = sizes[r.bar_size].diameter * L
    td = sizes[r.tie_size].diameter * L if r.tie_size in sizes else 0.0
    c = r.cover * L
    from .reinforcement import is_round
    if is_round(sec):
        b_min = sec.t3 * L
        hx = 3.14159 * (b_min - 2 * c - 2 * td - db) / max(r.bars_total, 1)
    else:
        h2, h3 = sec.t3 * L, (sec.t2 or sec.t3) * L
        b_min = min(h2, h3)
        hx = max((h3 - 2 * c - 2 * td - db) / max(r.tie_legs_2 - 1, 1),
                 (h2 - 2 * c - 2 * td - db) / max(r.tie_legs_3 - 1, 1))
    fy = _fy_mpa(model, r.long_material)
    return column_end_limit(model, b_min, db, td, hx, fy), column_mid_limit(model, db, fy), end_length_lo(model, frame)


def column_end_ties(model, frame: str, r) -> Tuple[float, float, float]:
    """(end spacing, length at the bottom, length at the top) the column's closer ties have (model
    units): seismic detailing on - its own, or the frame's limit (rounded down to 25 mm) where not
    given, over lo at an end whose length is not given (the standard); off - none."""
    if r is None or not seismic_on(model):
        return 0.0, 0.0, 0.0
    from .column_rebar import end_length_lo
    L = model.units.factor("length")
    se = r.tie_spacing_end
    if not se:
        lim = column_limits(model, frame, r)
        se = round_down(lim[0][0]) / L if lim else 0.10 / L
    lo = end_length_lo(model, frame)
    return se, (r.end_length or lo), (getattr(r, "end_length_top", 0.0) or lo)


def column_seismic_problems(model, frame: str, r) -> List[str]:
    """The column's ties farther apart than the frame chosen allows, or a closer zone shorter
    than lo (seismic detailing on)."""
    if not seismic_on(model) or r is None:
        return []
    spiral = (getattr(r, "ties_kind", "") or "") == "spiral"
    if spiral and frame_kind(model) == "intermediate":
        return []  # (2026-12-16: a spiral to Chapter 10 - 25.7.3 - is allowed in place of the hoops, 18.4.3.2)
    lim = column_limits(model, frame, r)
    if lim is None:
        return []
    L = model.units.factor("length")
    (s_end, c_end), mid, lo = lim
    se, lb, lt = column_end_ties(model, frame, r)
    out = []
    if se * L > s_end + 1e-6:
        out.append(f"ties at the ends @{_over(se * L, s_end)} mm ({c_end})")
    clause = "ACI 318-19 18.4.3.3" if frame_kind(model) == "intermediate" else "ACI 318-19 18.7.5.1"
    for where, le in (("bottom", lb), ("top", lt)):
        if le + 1e-9 < lo:
            out.append(f"closer ties at the {where} over {_mm(le * L)} < lo {_mm(lo * L)} mm ({clause})")
    if mid is not None and r.tie_spacing * L > mid[0] + 1e-6:
        out.append(f"ties @{_over(r.tie_spacing * L, mid[0])} mm beyond lo ({mid[1]})")
    if spiral:  # (2026-12-16) special: rho_s over lo, Table 18.7.5.4 (d), (e) - (f) with Pu
        from .reinforcement import spiral_rho
        f = model.frames.get(frame)
        got = spiral_rho(model, r, f.section, (se if se > 0 else r.tie_spacing) * L) if f is not None else None
        if got is not None:
            d = 0.45 * (got["Ag"] / got["Ach"] - 1) * got["fc"] / got["fyt"]
            e = 0.12 * got["fc"] / got["fyt"]
            need = max(d, e)
            if got["rho"] < need - 1e-9:
                out.append(f"spiral rho_s over lo {got['rho'] * 100:.2f} % < {need * 100:.2f} % "
                           f"(Table 18.7.5.4 (d), (e); ACI 318-19 18.7.5.4)")
            if got["fc"] > 70.0 + 1e-6:
                out.append("spiral: f'c > 70 MPa - Table 18.7.5.4 (f) 0.35 kf Pu / (fyt Ach) also applies "
                           "(not checked: needs Pu)")
    return out
