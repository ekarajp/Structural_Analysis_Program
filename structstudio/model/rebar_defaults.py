"""The project's rebar defaults (Design > Concrete Frame Design > View/Revise Preferences,
2026-12-09): the clear cover of beams (to the stirrups) and of columns (to the ties).

A beam span's or a column's own bars (``SpanRebar`` / ``ColumnRebar``) follow the project's
cover unless ``cover_own`` is set (the cover overridden in the Rebar window): their ``cover``
is kept equal to the project's, so whatever reads it needs nothing more."""
from __future__ import annotations

from typing import List

# the covers used where the project gives none (m): beams to the stirrups, columns to the ties,
# slabs to their bars' centre (2026-12-10, the slab checks' effective depth)
DEFAULT_COVER = {"Beam": 0.030, "Column": 0.040, "Slab": 0.030}
_FIELD = {"Beam": "beam_cover", "Column": "column_cover", "Slab": "slab_cover"}


def default_cover(model, kind: str) -> float:
    """The project's cover for ``kind`` ("Beam" | "Column" | "Slab"), in model length units."""
    p = getattr(model.design, "concrete_frame", None)
    v = getattr(p, _FIELD[kind], None) if p is not None else None
    return v if v else DEFAULT_COVER[kind] / model.units.factor("length")


def _kind(r) -> str:
    from .beam_rebar import SpanRebar
    return "Beam" if isinstance(r, SpanRebar) else "Column"


def _own_bars(model):
    from .beam_rebar import SpanRebar
    from .column_rebar import ColumnRebar
    for n, f in model.frames.items():
        r = getattr(f, "rebar", None)
        if isinstance(r, (SpanRebar, ColumnRebar)):
            yield n, r


def cover_conflict(bars, project_cover: float) -> bool:
    """An API or imported member may have a stored cover but no corresponding override flag.

    Preserve the positive length already used by 3D and detailing until explicitly resolved.
    The zero used by new, uninitialised reinforcement still means the project default.
    """
    return (not getattr(bars, "cover_own", False) and bars.cover > 0 and
            abs(bars.cover - project_cover) > 1e-9 * max(1.0, project_cover))


def follow_project_cover(model, previous=None, conflicts=None) -> List[str]:
    """The members whose cover is not their own take the project's (after it changed): the
    frames changed. With previous defaults, leave pre-existing conflicts alone and
    report them. A direct call without previous defaults explicitly synchronises all.
    """
    out = []
    for n, r in _own_bars(model):
        if getattr(r, "cover_own", False):
            continue
        kind = _kind(r)
        c = default_cover(model, kind)
        if previous is not None and cover_conflict(r, previous[kind]):
            if conflicts is not None and cover_conflict(r, c):
                conflicts.append(n)
            continue
        if abs(r.cover - c) > 1e-12:
            r.cover = c
            out.append(n)
    return out


def mark_own_covers(model, frames=None) -> None:
    """Bars made before the project's cover was a setting (schema < 2.9, converted rebar sets):
    a cover other than the project's is the member's own."""
    for n, r in _own_bars(model):
        if frames is None or n in frames:
            c = default_cover(model, _kind(r))
            r.cover_own = bool(r.cover) and abs(r.cover - c) > 1e-9 * max(1.0, c)
            if not r.cover:
                r.cover = c
