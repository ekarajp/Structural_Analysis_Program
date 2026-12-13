"""Signed pressure integrals and transfer checks in the panel plane.

Coverage is geometric. Two opposite forces may have a zero resultant and
still act on uncovered areas. Report both signed vectors and the integral
of absolute pressure over the uncovered part, per original load item.
"""
from __future__ import annotations

import math

import numpy as np

from .polygon2d import clip_convex, signed_area, subtract_convex, triangulate


def _triangles(poly):
    return [poly[list(t)] for t in triangulate(poly)]


def _pieces(poly, host):
    """Convex pieces of a simple, possibly concave polygon inside another."""
    if host is None:
        return _triangles(poly)
    boundary = _triangles(host)
    return [pc for t in _triangles(poly) for b in boundary
            if len(pc := clip_convex(t, b)) >= 3]


def _signed_parts(pieces, pressure):
    """Yield (signed force, centre of pressure) per same-sign triangle.

    A linear pressure integrates exactly at a triangle's centroid. Clip to
    either side of its zero line *first* so that each force retains its sign.
    """
    for poly in pieces:
        values = [float(pressure(q)) for q in poly]
        for sign in (1., -1.):
            if not any(sign * v > 0 for v in values):
                continue
            nodes = []
            for i, (q, v) in enumerate(zip(poly, values)):
                prev = values[i - 1]
                if (v < 0 < prev) or (prev < 0 < v):
                    nodes.append((poly[i - 1] + (q - poly[i - 1]) * (prev / (prev - v)), 0.))
                if sign * v >= 0:
                    nodes.append((q, v))
            for j in range(2, len(nodes)):
                tri, vals = zip(nodes[0], nodes[j - 1], nodes[j])
                tri, vals = np.asarray(tri), np.asarray(vals)
                total = float(vals.sum())
                force = abs(signed_area(tri)) * total / 3.
                if force:
                    yield force, (tri.sum(axis=0) + vals @ tri / total) / 4.


def conserve_signs(points, forces, poly, host, pressure):
    """Keep the tributary distribution but conserve the two integrals separately."""
    exact = list(_signed_parts(_pieces(poly, host), pressure))
    for sign in (1., -1.):
        parts = [(f, c) for f, c in exact if f * sign > 0.]
        selected = sign * forces > 0.
        sampled = float(forces[selected].sum())
        if sampled:
            forces[selected] *= math.fsum(f for f, _ in parts) / sampled
        elif parts:
            # A small clipped sliver can miss every grid point. Give it to
            # the receiver at its own centre, never to the opposite sign.
            points = np.vstack([points, [c for _, c in parts]])
            forces = np.append(forces, [f for f, _ in parts])
    return points, forces


def _subtract(pieces, mask):
    return [part for pc in pieces for part in subtract_convex(pc, mask)]


def _bounds(xyz):
    return [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()]


def coverage(frame, polygon, pressure, receivers=None, region=None, holes=()):
    """Unsigned load, uncovered load, duplicated load and uncovered XYZ bounds.

    For a bound load its openings are outside the loaded region. For a free
    panel remove openings from each receiving surface, leaving any load
    there uncovered. Count overlaps separately to avoid masking a gap.
    """
    origin, e1, e2, _ = frame
    axes = np.array([e1, e2])

    def coords(p):
        return (np.asarray(p, float) - origin) @ axes.T

    def magnitude(pieces):
        return math.fsum(abs(f) for f, _ in _signed_parts(pieces, lambda q: pressure(origin + q @ axes)))

    pieces = _pieces(coords(polygon), None if region is None else coords(region))
    for hole in holes:  # convex, disjoint parts from holes_of
        pieces = _subtract(pieces, coords(hole))
    gross = magnitude(pieces)
    if receivers is None or not gross:
        return gross, 0., 0., []
    left, received = pieces, 0.
    for surface, openings in receivers:
        # Surface and panel need not be convex.
        masks = _pieces(coords(surface), coords(polygon))
        for hole in openings:
            masks = _subtract(masks, coords(hole))
        received += magnitude(masks)
        for mask in masks:
            if abs(signed_area(mask)) > 0:
                left = _subtract(left, mask)
    uncovered = magnitude(left)
    excess = max(0., received - (gross - uncovered))
    bounds = _bounds(origin + np.vstack(left) @ axes) if left else []
    return gross, uncovered, excess, bounds


def record(checks, panel, pattern, direction, app, car, gross, lost, excess, bounds, unit_force):
    """One decision shared by mesher warnings, equilibrium tables and exports."""
    if panel is None or checks is None:
        return
    items = checks.setdefault(panel, {}).setdefault(pattern, [])
    force = np.asarray(direction, float)
    # Keep the 0.1% transfer criterion for signed resultants. Use the same
    # absolute SI floor as equilibrium plus floating point roundoff on the
    # pre-cancellation scale. Actual coverage gaps are judged independently.
    noise = max(1e-9 / unit_force, 128 * np.finfo(float).eps * gross)
    gap = abs(app - car)
    ok = max(lost, excess) <= noise and gap <= max(noise, 1e-3 * abs(app))
    items.append({"Item": len(items) + 1, "AppliedXYZ": (force * app).tolist(),
                  "CarriedXYZ": (force * car).tolist(), "Gross": float(gross),
                  "Missing": float(lost), "Excess": float(excess), "Bounds": bounds,
                  "Difference": float(gap), "OK": bool(ok)})


def panel_status(am, panel, pattern, app, car):
    items = getattr(am, "panel_checks", {}).get(panel, {}).get(pattern, [])
    if not items:  # results from an older model have only the signed totals
        return {"OK": abs(app - car) <= 1e-3 * max(abs(app), 1e-9),
                "Gross": abs(app), "Missing": abs(app - car), "Excess": 0., "Items": []}
    status = {"OK": all(i["OK"] for i in items), "Items": items}
    for key in ("Gross", "Missing", "Excess"):
        status[key] = math.fsum(i[key] for i in items)
    for key in ("AppliedXYZ", "CarriedXYZ"):
        status[key] = np.sum([i[key] for i in items], axis=0).tolist()
    return status


def item_text(item):
    def xyz(v):
        return "(" + ", ".join(f"{x:.5g}" if x else "0" for x in v) + ")"
    text = (f"#{item['Item']} XYZ {xyz(item['AppliedXYZ'])} -> {xyz(item['CarriedXYZ'])}, "
            f"missing {item['Missing']:.6g}, excess {item['Excess']:.6g}")
    if item["Bounds"]:
        text += f", gap bounds {xyz(item['Bounds'][0])} to {xyz(item['Bounds'][1])}"
    return text
