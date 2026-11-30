"""Extruded view: frame members drawn with their real cross-section and areas
with their thickness (ETABS / SAP2000 "Extrude" display option).

Profiles are in the section's local 2-3 plane (CSI: depth ``t3`` along local 2,
width ``t2`` along local 3), decomposed into convex pieces so every piece
extrudes into a simple prism.  Members follow the local axes of the analysis
(:func:`~structstudio.mesh.geometry.frame_axes`, including the member angle)
and are placed by their cardinal point and joint offsets.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from . import vtk_lite as vtk
from vtkmodules.util import numpy_support

from ..mesh.geometry import frame_axes, polygon_normal
from ..model import Model

CIRCLE_SIDES = 20


def _rect(y2c: float, y3c: float, h2: float, w3: float) -> np.ndarray:
    a, b = h2 / 2.0, w3 / 2.0
    return np.array([[y2c - a, y3c - b], [y2c + a, y3c - b], [y2c + a, y3c + b], [y2c - a, y3c + b]])


def _circle(r: float, n: int = CIRCLE_SIDES) -> np.ndarray:
    t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def _ring(ro: float, ri: float, n: int = CIRCLE_SIDES) -> List[np.ndarray]:
    t = np.linspace(0.0, 2 * math.pi, n + 1)
    out = []
    for k in range(n):
        a, b = t[k], t[k + 1]
        out.append(np.array([[ro * math.cos(a), ro * math.sin(a)], [ro * math.cos(b), ro * math.sin(b)],
                             [ri * math.cos(b), ri * math.sin(b)], [ri * math.cos(a), ri * math.sin(a)]]))
    return out


def section_profile(sec) -> Optional[List[np.ndarray]]:
    """Convex pieces (each an (n, 2) array of (y2, y3)) of a frame section, or
    ``None`` when the section has no usable dimensions."""
    if sec is None:
        return None
    pieces = _profile(sec)
    if pieces is None:
        return None
    out = []
    for pc in pieces:  # counter-clockwise in (y2, y3): the prism faces point outward
        x, y = pc[:, 0], pc[:, 1]
        if 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) < 0:
            pc = pc[::-1]
        out.append(pc)
    return out


_LEGACY = {"Rectangular", "Circular", "Box", "Pipe"}  # drawn with their own few pieces


def _profile(sec) -> Optional[List[np.ndarray]]:
    import re

    from ..model.section_shapes import convex_pieces, shape_of
    sh = shape_of(sec)
    unequal_i = sh is not None and sh.key == "I" and ((sec.t2b and sec.t2b != sec.t2) or (sec.tfb and sec.tfb != sec.tf))
    if getattr(sec, "geometry", None) or (sh is not None and (sh.key not in _LEGACY and (sh.key != "I" or unequal_i))):
        pieces = convex_pieces(sec)  # Section Designer, T / L beams, channels, angles ... about the centroid
        if pieces:
            return pieces
    shape = (sec.shape or "").lower()
    words = set(re.findall(r"[a-z]+", shape))
    d = float(sec.t3 or 0.0)
    b = float(sec.t2 or 0.0)
    tf = float(sec.tf or 0.0)
    tw = float(sec.tw or 0.0)
    if "pipe" in words and d > 0:
        t = tw if 0 < tw < d / 2 else d / 10
        return _ring(d / 2, d / 2 - t)
    if words & {"circle", "circular", "round", "rod", "circ"} and d > 0:
        return [_circle(d / 2)]
    if d > 0 and b > 0 and tf > 0 and tw > 0:
        if words & {"box", "tube", "hss", "hollow"}:
            tf_, tw_ = min(tf, d / 2), min(tw, b / 2)
            return [_rect(d / 2 - tf_ / 2, 0, tf_, b), _rect(-d / 2 + tf_ / 2, 0, tf_, b),
                    _rect(0, -b / 2 + tw_ / 2, d - 2 * tf_, tw_), _rect(0, b / 2 - tw_ / 2, d - 2 * tf_, tw_)]
        if words & {"tee", "t"}:
            return [_rect(d / 2 - tf / 2, 0, tf, b), _rect(-tf / 2, 0, d - tf, tw)]
        if words & {"angle", "l"}:
            return [_rect(0, -b / 2 + tw / 2, d, tw), _rect(-d / 2 + tf / 2, tw / 2, tf, b - tw)]
        if words & {"channel", "c"}:
            return [_rect(0, -b / 2 + tw / 2, d, tw), _rect(d / 2 - tf / 2, tw / 2, tf, b - tw),
                    _rect(-d / 2 + tf / 2, tw / 2, tf, b - tw)]
        if not words & {"rectangular", "rectangle", "rect"}:  # I / wide flange (also General sections with flange dimensions)
            bb = float(getattr(sec, "t2b", None) or b)
            tfb = float(getattr(sec, "tfb", None) or tf)
            hw = max(d - tf - tfb, 1e-9)
            return [_rect(d / 2 - tf / 2, 0, tf, b), _rect(-d / 2 + tfb / 2, 0, tfb, bb),
                    _rect((tfb - tf) / 2, 0, hw, tw)]
    if d > 0 and b > 0:
        return [_rect(0, 0, d, b)]
    # General section without dimensions: the rectangle with the same A and I33
    A, I33 = float(sec.A or 0.0), float(sec.I33 or 0.0)
    if A > 0 and I33 > 0:
        dd = math.sqrt(12.0 * I33 / A)
        bb = A / dd
        if 0.02 < dd / bb < 50:
            return [_rect(0, 0, dd, bb)]
    if d > 0:
        return [_rect(0, 0, d, d)]
    return None


def cardinal_offset(pieces: Sequence[np.ndarray], cardinal: int) -> np.ndarray:
    """(y2, y3) of the cardinal point (CSI 1..11) of a profile; the member line
    passes through it.  1-3 bottom, 4-6 middle, 7-9 top; left = -3 side."""
    if cardinal in (10, 11, 0) or not pieces:
        return np.zeros(2)
    allp = np.vstack(pieces)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    row, col = divmod(cardinal - 1, 3)
    y2 = (lo[0], 0.5 * (lo[0] + hi[0]), hi[0])[row]
    y3 = (lo[1], 0.5 * (lo[1] + hi[1]), hi[1])[col]
    return np.array([y2, y3])


class _MeshBuilder:
    """Collects prism vertices / polygons into one vtkPolyData."""

    def __init__(self):
        self.pts: List[np.ndarray] = []
        self.cells: List[List[int]] = []
        # the solid of each cell ("SolidId", the cut faces of the view limits): every prism a solid
        # of its own (a convex piece of a section: a hollow box or pipe is cut as its walls, the
        # void stays open); the faces of an area with openings one solid (its holes stay holes)
        self.ids: List[int] = []
        self.next_id = 0
        self._face_item = None
        self.item = 0
        self.n = 0

    def prism(self, bottom: np.ndarray, top: np.ndarray):
        k = len(bottom)
        base = self.n
        self.pts.append(bottom)
        self.pts.append(top)
        self.n += 2 * k
        self.cells.append(list(range(base, base + k))[::-1])
        self.cells.append(list(range(base + k, base + 2 * k)))
        for i in range(k):
            j = (i + 1) % k
            self.cells.append([base + i, base + j, base + k + j, base + k + i])
        self.ids.extend([self.next_id] * (k + 2))
        self.next_id += 1

    def face(self, poly: np.ndarray, reverse: bool = False):
        base = self.n
        self.pts.append(np.asarray(poly, float))
        self.n += len(poly)
        ids = list(range(base, base + len(poly)))
        self.cells.append(ids[::-1] if reverse else ids)
        if self._face_item is None or self._face_item[0] != self.item:
            self._face_item = (self.item, self.next_id)
            self.next_id += 1
        self.ids.append(self._face_item[1])

    def quad(self, *corners):
        self.face(np.array(corners, float))

    def polydata(self, triangulate: bool = False) -> Optional[vtk.vtkPolyData]:
        if not self.pts:
            return None
        coords = np.ascontiguousarray(np.vstack(self.pts), dtype=float)
        pts = vtk.vtkPoints()
        pts.SetData(numpy_support.numpy_to_vtk(coords, deep=True))
        polys = vtk.vtkCellArray()
        for c in self.cells:
            polys.InsertNextCell(len(c))
            for i in c:
                polys.InsertCellPoint(i)
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetPolys(polys)
        if len(self.ids) == len(self.cells):
            sid = numpy_support.numpy_to_vtk(np.asarray(self.ids, dtype=np.int32), deep=True)
            sid.SetName("SolidId")
            poly.GetCellData().AddArray(sid)
        if triangulate:
            tf = vtk.vtkTriangleFilter()
            tf.SetInputData(poly)
            tf.Update()
            poly = tf.GetOutput()
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(poly)
        normals.SetFeatureAngle(30.0)
        normals.SplittingOn()
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOff()
        normals.Update()
        return normals.GetOutput()


def frame_ends(model: Model, f) -> Tuple[np.ndarray, np.ndarray]:
    """The member's end points with its joint offsets (global, or along its local axes
    when ``joint_offset_local``) - where it is drawn."""
    pi = np.array(model.points[f.point_i].xyz, float)
    pj = np.array(model.points[f.point_j].xyz, float)
    oi = np.array(f.joint_offset_i, float)
    oj = np.array(f.joint_offset_j, float)
    if getattr(f, "joint_offset_local", False) and (oi.any() or oj.any()):
        try:
            ax = frame_axes(pi, pj, f.angle)
            oi, oj = ax.T @ oi, ax.T @ oj
        except ValueError:
            pass
    return pi + oi, pj + oj


_PRISMS: dict = {}  # (ends, angle, cardinal point, profile) -> [(bottom ring, top ring)] of a member
_PRISMS_MAX = 400_000


def frame_solids(model: Model, names: Iterable[str]) -> Tuple[Optional[vtk.vtkPolyData], List[str]]:
    """Solid polydata of the frames with a usable section, and the names of the
    frames that have none (drawn as tubes by the caller)."""
    missing: List[str] = []
    profiles: dict = {}  # a section's profile and cardinal offsets are the same for all its frames
    offsets: dict = {}
    profile_keys: dict = {}
    solids = []  # (member key, prisms) in the order of ``names``
    for n in names:
        f = model.frames[n]
        if f.section not in profiles:
            profiles[f.section] = section_profile(model.frame_sections.get(f.section))
        pieces = profiles[f.section]
        a, b = frame_ends(model, f)
        if pieces is None or np.linalg.norm(b - a) <= 1e-12:
            missing.append(n)
            continue
        cp = f.display_cardinal
        if cp is None:
            cp = 8 if (f.type == "Beam" and model.grid_mode == "story") else f.cardinal_point
        # the prisms of a member depend only on its ends, angle, cardinal point and profile:
        # kept between the rebuilds of the picture (after a command all but a few members are
        # as they were)
        pk = profile_keys.get(f.section)
        if pk is None:
            pk = profile_keys[f.section] = tuple(pc.tobytes() for pc in pieces)
        key = (a.tobytes(), b.tobytes(), float(f.angle or 0.0), cp, pk)
        prisms = _PRISMS.get(key)
        if prisms is None:
            try:
                ax = frame_axes(a, b, f.angle)
            except ValueError:
                missing.append(n)
                continue
            off = offsets.get((f.section, cp))
            if off is None:
                off = offsets[(f.section, cp)] = cardinal_offset(pieces, cp)
            e2, e3 = ax[1], ax[2]
            prisms = []
            for pc in pieces:
                q = pc - off
                ring = q[:, 0:1] * e2 + q[:, 1:2] * e3
                prisms.append((a + ring, b + ring))
            if len(_PRISMS) >= _PRISMS_MAX:
                _PRISMS.clear()
            _PRISMS[key] = prisms
        solids.append((key, prisms))
    return _chunked_polydata(solids), missing


_SOLID_CHUNK = 256  # members per cached piece of the picture
_SOLID_CACHE: dict = {}  # tuple of member keys -> vtkPolyData of those members (normals done)
_SOLID_CACHE_MAX = 4000


def _chunked_polydata(solids, triangulate: bool = False) -> Optional[vtk.vtkPolyData]:
    """The prisms of the members as one polydata, made of pieces of _SOLID_CHUNK members
    kept between rebuilds: after a command only the pieces with a changed member are made
    again.  The members' prisms share no points, so the normals of a piece are those of
    the whole and the result is the same polydata (same points, cells and order)."""
    if not solids:
        return None
    pieces = []
    for i0 in range(0, len(solids), _SOLID_CHUNK):
        part = solids[i0:i0 + _SOLID_CHUNK]
        ck = (bool(triangulate),) + tuple(k for k, _ in part)
        pd = _SOLID_CACHE.get(ck)
        if pd is None:
            mb = _MeshBuilder()
            for item, (_k, ops) in enumerate(part):
                mb.item = item  # (each member / area a solid of its own: its cut face is its own)
                for op in ops:
                    if len(op) == 2:  # (bottom ring, top ring) of a prism
                        mb.prism(op[0], op[1])
                    else:  # ("face", polygon, reverse)
                        mb.face(op[1], reverse=op[2])
            pd = mb.polydata(triangulate=triangulate)
            if len(_SOLID_CACHE) >= _SOLID_CACHE_MAX:
                _SOLID_CACHE.clear()
            _SOLID_CACHE[ck] = pd
        pieces.append(pd)
    if len(pieces) == 1:
        out = vtk.vtkPolyData()
        out.DeepCopy(pieces[0])  # (the cached piece is never handed out to be changed)
        return out
    app = vtk.vtkAppendPolyData()
    for pd in pieces:
        app.AddInputData(pd)
    app.Update()
    out = vtk.vtkPolyData()
    out.ShallowCopy(app.GetOutput())  # (the append's own arrays: not those of the cached pieces)
    arr = out.GetCellData().GetArray("SolidId")
    if arr is not None:  # (the pieces count their solids from 0: one count for the whole)
        ids = numpy_support.vtk_to_numpy(arr)
        k0 = base = 0
        for pd in pieces:
            n = pd.GetNumberOfCells()
            if n:
                ids[k0:k0 + n] += base
                base = int(ids[k0:k0 + n].max()) + 1
            k0 += n
        arr.Modified()
    return out


def area_solids(model: Model, areas: Iterable) -> Optional[vtk.vtkPolyData]:
    """Areas with their thickness: floors hang below their plane (top of slab at the
    level, as in ETABS), walls are centred on theirs.  Openings drawn in a floor or
    a wall go right through the solid (the faces and the sides of the hole)."""
    from ..mesh import openings as opn
    from ..mesh import polygon2d as pg

    items = []  # (area key, ops) in the order of ``areas``: pieces kept between rebuilds
    index = None
    tol = max(float(model.options.merge_tolerance or 1e-3), 1e-6)
    for a in areas:
        sec = model.shell_sections.get(a.section or "")
        t = float(sec.thickness) if sec is not None and sec.thickness else 0.0
        P = np.array([model.points[p].xyz for p in a.points], float)
        if t <= 0 or len(P) < 3:
            continue
        nrm = polygon_normal(P)
        if a.type in ("Floor", "Ramp"):
            if nrm[2] < 0:
                nrm = -nrm
            lo, hi = -t * nrm, np.zeros(3)
        else:
            lo, hi = -0.5 * t * nrm, 0.5 * t * nrm
        if index is None:
            index = opn.OpeningIndex(model)
        holes = []
        if index:
            try:
                fr = pg.plane_frame(P)
                holes = index.holes(P, fr, tol, exclude=(a.name,))
            except ValueError:
                holes = []
        if not holes:
            items.append((("p", P.tobytes(), lo.tobytes(), hi.tobytes()), [(P + lo, P + hi)]))
            continue
        ops = []
        # faces: the shell with the holes left out; sides: the outline and the hole
        # edges inside the shell (an opening over the edge leaves a notch).  Every
        # face is oriented outward here (no neighbour to copy it from at the T-joints)
        up = (hi - lo) / np.linalg.norm(hi - lo)
        for piece in opn.fill_polygons(P, holes, tol):
            fn = polygon_normal(piece)
            flip = float(fn @ up) < 0
            ops.append(("face", piece + lo, not flip))
            ops.append(("face", piece + hi, flip))
        Q = pg.to_2d(P, fr)
        if pg.signed_area(Q) < 0:
            Q = Q[::-1]
        for (u0, u1), outward in _hole_boundary(Q, [H for _, H in holes], tol):
            p0, p1 = pg.to_3d([u0, u1], fr)
            o3 = pg.to_3d([outward], fr)[0] - pg.to_3d([(0.0, 0.0)], fr)[0]
            quad = np.array([p0 + lo, p1 + lo, p1 + hi, p0 + hi])
            if float(np.cross(quad[1] - quad[0], quad[2] - quad[0]) @ o3) < 0:
                quad = quad[::-1]
            ops.append(("face", quad, False))
        items.append((("h", P.tobytes(), lo.tobytes(), hi.tobytes(),
                       tuple((n, np.asarray(H, float).tobytes()) for n, H in holes)), ops))
    return _chunked_polydata(items, triangulate=True)


def _split_at(seg, polys) -> List[float]:
    """Parameters 0..1 where segment ``seg`` crosses the edges of ``polys``."""
    a, b = seg
    d = b - a
    ts = [0.0, 1.0]
    for Pq in polys:
        n = len(Pq)
        for i in range(n):
            c, e = Pq[i], Pq[(i + 1) % n] - Pq[i]
            den = d[0] * e[1] - d[1] * e[0]
            if abs(den) < 1e-14:
                continue
            w = c - a
            t = (w[0] * e[1] - w[1] * e[0]) / den
            u = (w[0] * d[1] - w[1] * d[0]) / den
            if 0.0 < t < 1.0 and -1e-12 <= u <= 1.0 + 1e-12:
                ts.append(t)
    return sorted(set(ts))


def _hole_boundary(Q: np.ndarray, holes: Sequence[np.ndarray], tol: float):
    """2-D edges of (shell minus holes) with their outward normal: the shell's edges
    outside every hole and the hole edges inside the shell (and outside the other
    holes).  ``Q`` and the holes run counter-clockwise."""
    from ..mesh import polygon2d as pg

    out = []
    rings = [(Q, None)] + [(H, k) for k, H in enumerate(holes)]
    for R, k in rings:
        n = len(R)
        others = [Q] + [H for j, H in enumerate(holes) if j != k] if k is not None else list(holes)
        for i in range(n):
            a, b = np.asarray(R[i], float), np.asarray(R[(i + 1) % n], float)
            ts = _split_at((a, b), others)
            for t0, t1 in zip(ts[:-1], ts[1:]):
                if t1 - t0 < 1e-9:
                    continue
                m = a + (b - a) * (0.5 * (t0 + t1))
                if any(pg.inside(m, H) for j, H in enumerate(holes) if j != k):
                    continue  # inside another hole
                if k is not None and not pg.inside(m, Q):
                    continue  # this hole's edge lies outside the shell
                e = b - a
                outward = np.array([e[1], -e[0]]) if k is None else np.array([-e[1], e[0]])
                out.append(((a + e * t0, a + e * t1), outward))
    return out
