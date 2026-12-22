"""(23 Dec 2026) Fibers of a section, to start the fibers of a hinge property from: any outline cut by a grid, each fiber
the part of the section in its cell - its exact area at its own centroid."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def _cut(P: List[Tuple[float, float]], axis: int, at: float, keep_over: bool) -> List[Tuple[float, float]]:
    """The part of a polygon on one side of a line parallel to an axis (Sutherland - Hodgman)."""
    out = []
    for a, b in zip(P, P[1:] + P[:1]):
        ina, inb = ((v[axis] >= at) == keep_over or v[axis] == at for v in (a, b))
        if ina:
            out.append(a)
        if ina != inb:
            t = (at - a[axis]) / (b[axis] - a[axis])
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def _moments(P) -> Tuple[float, float, float]:
    """(area, its first moments) of a polygon, positive whichever way it runs."""
    A = X = Y = 0.0
    for (x0, y0), (x1, y1) in zip(P, P[1:] + P[:1]):
        c = x0 * y1 - x1 * y0
        A, X, Y = A + c / 2, X + (x0 + x1) * c / 6, Y + (y0 + y1) * c / 6
    return (A, X, Y) if A >= 0 else (-A, -X, -Y)


def outline_fibers(solids, holes, n: int) -> List[Tuple[float, float, float]]:
    """[(x, y, area)] of a section's outline (loops of (x, y)) in about n x n cells of its bounding box."""
    solids, holes = ([[(float(x), float(y)) for x, y in P] for P in L] for L in (solids, holes or []))
    allp = np.array([v for P in solids for v in P])
    (x0, y0), (x1, y1) = allp.min(axis=0), allp.max(axis=0)
    xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
    total = sum(_moments(P)[0] for P in solids)
    out = []
    for i in range(n):
        strips = [[_cut(_cut(P, 0, xs[i], True), 0, xs[i + 1], False) for P in L] for L in (solids, holes)]
        for j in range(n):
            A = X = Y = 0.0
            for L, sg in zip(strips, (1.0, -1.0)):
                for P in L:
                    c = _cut(_cut(P, 1, ys[j], True), 1, ys[j + 1], False) if len(P) > 2 else []
                    if len(c) > 2:
                        a, mx, my = _moments(c)
                        A, X, Y = A + sg * a, X + sg * mx, Y + sg * my
            if A > 1e-9 * total:
                out.append((X / A, Y / A, A))
    return out


def fibers_of_section(model, name: str, n: int = 10) -> List[list]:
    """[[coordinate 2, coordinate 3, area, material]] of a frame section (model units), its own material throughout;
    ValueError when it has no outline."""
    from ...model.section_shapes import section_loops
    sec = model.frame_sections.get(name)
    got = section_loops(sec) if sec is not None else None
    if not got or not got[0]:
        raise ValueError(f"{name} has no outline")
    return [[y, x, a, sec.material] for x, y, a in outline_fibers(got[0], got[1], n)]


def fibers_of_member(model, frame: str, n: int = 10) -> List[list]:
    """[[coordinate 2, coordinate 3, area, material]] of a concrete column with its bars (model units) - as a fiber hinge
    from the member; ValueError when it cannot."""
    from .builder import member_fibers
    fr = model.frames[frame]
    conc, steel, (y, z, a), bars = member_fibers(model, fr, n)
    L = model.units.factor("length")
    out = [[float(p) / L, float(q) / L, float(r) / L ** 2, conc.name] for p, q, r in zip(y, z, a)]
    return out + [[float(p) / L, float(q) / L, float(r) / L ** 2, steel.name] for p, q, r in bars if r > 0]


def properties(fibers) -> dict:
    """Area, centroid (c3, c2) and I33, I22 about it, of fibers [[c2, c3, area, material]] - plain areas, each material's
    share too."""
    if not fibers:
        return {"A": 0.0, "c3": 0.0, "c2": 0.0, "I33": 0.0, "I22": 0.0, "by": {}}
    y, z, a = (np.array([float(f[k]) for f in fibers]) for k in range(3))
    A = float(a.sum()) or 1e-300
    c2, c3 = float(a @ y) / A, float(a @ z) / A
    by: dict = {}
    for f in fibers:
        by[f[3]] = by.get(f[3], 0.0) + float(f[2])
    return {"A": A, "c3": c3, "c2": c2, "I33": float(a @ (y - c2) ** 2), "I22": float(a @ (z - c3) ** 2), "by": by}
