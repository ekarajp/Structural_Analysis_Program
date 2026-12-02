"""The 3-D cut (View > 3D Cut Box, or by numbers from its menu): a box of X / Y / Z ranges
that a 3-D window shows.

Two ways (``cut``):

* cut away (default) - the members that cross the box are cut at its faces (clipping
  planes of the drawing), those wholly outside are left out;
* whole members - the members wholly inside the box are drawn, the rest are left out.

Only what the window draws changes: the model, its analysis and the other windows are
as they were.  The limits are kept in the window's settings (``ViewConfig.limits``) in
model units, ``None`` on a side for no limit there.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Set, Tuple

from PySide6 import QtCore, QtWidgets

Range = Optional[Tuple[Optional[float], Optional[float]]]
AXES = ("x", "y", "z")


@dataclass
class ViewLimits:
    x: Range = None
    y: Range = None
    z: Range = None
    cut: bool = True  # cut through the members at the faces (else: whole members inside only)
    on: bool = True  # (the window's header button turns them off and on again)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["ViewLimits"]:
        if not d:
            return None

        def rng(v):
            if v is None:
                return None
            lo, hi = v
            return (None if lo is None else float(lo), None if hi is None else float(hi))
        return cls(rng(d.get("x")), rng(d.get("y")), rng(d.get("z")), bool(d.get("cut", True)),
                   bool(d.get("on", True)))

    def to_dict(self) -> dict:
        return {"x": None if self.x is None else list(self.x), "y": None if self.y is None else list(self.y),
                "z": None if self.z is None else list(self.z), "cut": self.cut, "on": self.on}

    def any(self) -> bool:
        return any(r is not None and (r[0] is not None or r[1] is not None) for r in (self.x, self.y, self.z))

    def active(self) -> bool:
        return self.on and self.any()

    def scaled(self, f: float) -> "ViewLimits":
        """The same limits in other units (the model's length unit changed)."""
        def s(r):
            return None if r is None else tuple(None if v is None else v * f for v in r)
        return ViewLimits(s(self.x), s(self.y), s(self.z), self.cut, self.on)

    def bounds(self) -> Tuple[Tuple[float, float], ...]:
        """(lo, hi) on X, Y, Z: -inf / +inf where there is no limit."""
        out = []
        for r in (self.x, self.y, self.z):
            lo = r[0] if r is not None and r[0] is not None else float("-inf")
            hi = r[1] if r is not None and r[1] is not None else float("inf")
            out.append((lo, hi))
        return tuple(out)

    def text(self, k: float = 1.0, unit: str = "") -> str:
        """A short description (the window's header tip)."""
        parts = []
        for name, r in zip("XYZ", (self.x, self.y, self.z)):
            if r is None or (r[0] is None and r[1] is None):
                continue
            lo = "" if r[0] is None else f"{r[0] * k:g}"
            hi = "" if r[1] is None else f"{r[1] * k:g}"
            parts.append(f"{name} {lo}..{hi}")
        way = "cut away" if self.cut else "whole members inside"
        return f"{', '.join(parts)} {unit} ({way})".replace("  ", " ")


def _tol(model) -> float:
    try:
        return max(float(model.options.merge_tolerance), 1e-9)
    except Exception:
        return 1e-6


def _solid_pads(model) -> Tuple[Dict[str, float], Dict[str, float]]:
    """(frame -> size of its section, area -> its thickness): how far the solid of a member
    can reach beyond its axis / plane (Extruded view; more is harmless - the planes cut it)."""
    import numpy as np
    rad: Dict[str, float] = {}
    pf: Dict[str, float] = {}
    for n, f in model.frames.items():
        sn = f.section
        if sn not in rad:
            r = 0.0
            sec = model.frame_sections.get(sn)
            if sec is not None:
                try:
                    from ..model.section_shapes import section_outline_cached
                    for loop in section_outline_cached(sec) or []:
                        L = np.asarray(loop, float)
                        if L.size:
                            r = max(r, float(np.max(np.linalg.norm(L.reshape(-1, 2), axis=1))))
                except Exception:
                    r = 0.0
            rad[sn] = r
        pf[n] = 2.0 * rad[sn]  # (a member drawn off its axis - cardinal point, offsets: up to its size)
    pa: Dict[str, float] = {}
    for n, a in model.areas.items():
        sec = model.shell_sections.get(a.section) if a.section else None
        # (the whole thickness: a slab is drawn below its level, not about its mid-surface)
        pa[n] = float(getattr(sec, "thickness", 0.0) or 0.0) if sec is not None else 0.0
    return pf, pa


def hidden_sets(model, limits: Optional[ViewLimits], solid: bool = False) -> Tuple[Set[str], Set[str], Set[str]]:
    """(frames, areas, points) the limits leave out: outside the box (cut away) or not
    wholly inside it (whole members).  ``solid`` (the Extruded view, cut away): a member
    whose solid reaches into the box is kept though its axis / mid-surface is outside (a
    cut through the concrete of a column beside its axis: the column vanished)."""
    if limits is None or not limits.active():
        return set(), set(), set()
    (x0, x1), (y0, y1), (z0, z1) = limits.bounds()
    t = _tol(model)
    pts = model.points
    inside: Dict[str, bool] = {}
    for n, p in pts.items():
        inside[n] = (x0 - t <= p.x <= x1 + t) and (y0 - t <= p.y <= y1 + t) and (z0 - t <= p.z <= z1 + t)

    pf, pa = _solid_pads(model) if (solid and limits.cut) else ({}, {})

    def keep(names: Sequence[str], pad: float = 0.0) -> bool:
        ps = [pts[n] for n in names if n in pts]
        if not ps:
            return True
        if not limits.cut:
            return all(inside.get(n, False) for n in names if n in pts)
        if pad > 0.0:  # (the solid: within ``pad`` of its axis - kept when it reaches into the box)
            for lo, hi, vals in ((x0, x1, [p.x for p in ps]), (y0, y1, [p.y for p in ps]),
                                 (z0, z1, [p.z for p in ps])):
                if max(vals) < lo - t - pad or min(vals) > hi + t + pad:
                    return False
            return True
        # cut away: kept unless it lies wholly outside the limits on one side - or only
        # touches a face from outside (a beam that ends on the cut plane: nothing of it is seen)
        for lo, hi, vals in ((x0, x1, [p.x for p in ps]), (y0, y1, [p.y for p in ps]),
                             (z0, z1, [p.z for p in ps])):
            vmin, vmax = min(vals), max(vals)
            if vmax < lo - t or vmin > hi + t:
                return False
            if (vmax <= lo + t and vmin < lo - t) or (vmin >= hi - t and vmax > hi + t):
                return False
        return True
    hf = {n for n, f in model.frames.items() if not keep((f.point_i, f.point_j), pf.get(n, 0.0))}
    ha = {n for n, a in model.areas.items() if not keep(list(a.points), pa.get(n, 0.0))}
    hp = {n for n, ok in inside.items() if not ok}
    return hf, ha, hp


def clipping_planes(limits: Optional[ViewLimits]):
    """The planes that cut the drawing at the box (cut away), or None."""
    if limits is None or not limits.active() or not limits.cut:
        return None
    from . import vtk_lite as vtk
    planes = vtk.vtkPlaneCollection()
    for k, r in enumerate((limits.x, limits.y, limits.z)):
        if r is None:
            continue
        for v, sign in ((r[0], 1.0), (r[1], -1.0)):
            if v is None:
                continue
            o, n = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            o[k], n[k] = float(v), sign  # (the drawing on the side the normal points to is kept)
            pl = vtk.vtkPlane()
            pl.SetOrigin(*o)
            pl.SetNormal(*n)
            planes.AddItem(pl)
    return planes if planes.GetNumberOfItems() else None


def model_extent(model) -> Tuple[Tuple[float, float], ...]:
    """(lo, hi) of the joints on X, Y, Z (0, 0 for an empty model)."""
    ps = list(model.points.values())
    if not ps:
        return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    return ((min(p.x for p in ps), max(p.x for p in ps)), (min(p.y for p in ps), max(p.y for p in ps)),
            (min(p.z for p in ps), max(p.z for p in ps)))


from .numbers import get_number, set_number  # noqa: E402  (the forms' numbers: exact, in the locale)


class ViewLimitsDialog(QtWidgets.QDialog):
    """X / Y / Z from - to (each limit on its own), the Z range also by stories, and the way
    the box is shown.  ``values()``: a ViewLimits or None (Show All)."""

    def __init__(self, model, limits: Optional[ViewLimits], k: float = 1.0, unit: str = "",
                 window_title: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("3D Cut by Numbers" + (f" - {window_title}" if window_title else ""))
        self.model, self._k, self._unit = model, float(k or 1.0), unit
        self.cleared = False
        lim = limits or ViewLimits()
        ext = model_extent(model)
        lay = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel("Show only the part of the building inside these limits in this window "
                                "(3-D).  The model is not changed.")
        note.setWordWrap(True)
        lay.addWidget(note)
        box = QtWidgets.QGroupBox(f"Limits ({unit})" if unit else "Limits")
        g = QtWidgets.QGridLayout(box)
        g.addWidget(QtWidgets.QLabel("From"), 0, 2)
        g.addWidget(QtWidgets.QLabel("To"), 0, 3)
        self.checks: Dict[str, QtWidgets.QCheckBox] = {}
        self.lo: Dict[str, QtWidgets.QLineEdit] = {}
        self.hi: Dict[str, QtWidgets.QLineEdit] = {}
        for row, (ax, r, (e0, e1)) in enumerate(zip(AXES, (lim.x, lim.y, lim.z), ext), 1):
            cb = QtWidgets.QCheckBox(ax.upper())
            cb.setToolTip(f"Limit {ax.upper()} (unticked: the whole building along {ax.upper()})")
            lo, hi = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
            set_ = r is not None and (r[0] is not None or r[1] is not None)
            # a side with no limit stays empty (open: the model's extent only shown greyed) -
            # OK on the form as it is keeps it open; a limit set: kept to the last digit
            lo.setPlaceholderText(f"open ({self._show(e0)})")
            hi.setPlaceholderText(f"open ({self._show(e1)})")
            if set_ and r[0] is not None:
                set_number(lo, r[0] * self._k)
            if set_ and r[1] is not None:
                set_number(hi, r[1] * self._k)
            for e in (lo, hi):
                e.setMaximumWidth(110)
            cb.setChecked(bool(set_))
            cb.toggled.connect(lambda on, a=ax: self._enabled(a))
            self.checks[ax], self.lo[ax], self.hi[ax] = cb, lo, hi
            g.addWidget(cb, row, 0)
            g.addWidget(lo, row, 2)
            g.addWidget(hi, row, 3)
            self._enabled(ax)
        # Z by stories: the floor of the lower one (the story below's level) to the level of the upper one
        levels = list(model.levels()) if hasattr(model, "levels") else []
        self.levels = levels
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(QtWidgets.QLabel("Z by stories:"))
        self.story_lo, self.story_hi = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for name, z in levels:
            self.story_lo.addItem(name, z)
            self.story_hi.addItem(name, z)
        if levels:
            self.story_hi.setCurrentIndex(len(levels) - 1)
        srow.addWidget(self.story_lo)
        srow.addWidget(QtWidgets.QLabel("to"))
        srow.addWidget(self.story_hi)
        b_st = QtWidgets.QPushButton("Use")
        b_st.setToolTip("Z from the floor of the first story (the level below it) to the level of the second")
        b_st.clicked.connect(self._use_stories)
        srow.addWidget(b_st)
        srow.addStretch(1)
        for w in (self.story_lo, self.story_hi, b_st):
            w.setEnabled(bool(levels))
        g.addLayout(srow, 4, 0, 1, 4)
        lay.addWidget(box)
        way = QtWidgets.QGroupBox("Members across the limits")
        v = QtWidgets.QVBoxLayout(way)
        self.cut = QtWidgets.QRadioButton("Cut away at the limits (members across them are cut)")
        self.whole = QtWidgets.QRadioButton("Whole members only (those wholly inside the limits)")
        (self.cut if lim.cut else self.whole).setChecked(True)
        v.addWidget(self.cut)
        v.addWidget(self.whole)
        lay.addWidget(way)
        self.error = QtWidgets.QLabel("")
        self.error.setStyleSheet("color: #c0392b;")
        lay.addWidget(self.error)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.b_all = bb.addButton("Reset Box", QtWidgets.QDialogButtonBox.ResetRole)
        self.b_all.setToolTip("The box round all the building again: nothing cut")
        self.b_all.clicked.connect(self._show_all)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _show(self, v: float) -> str:
        from .numbers import format_number
        return format_number(v * self._k, ".6g")

    def _enabled(self, ax: str):
        on = self.checks[ax].isChecked()
        self.lo[ax].setEnabled(on)
        self.hi[ax].setEnabled(on)

    def _use_stories(self):
        i, j = sorted((self.story_lo.currentIndex(), self.story_hi.currentIndex()))
        if i < 0:
            return
        z_lo = self.levels[i - 1][1] if i > 0 else self.levels[i][1]  # (a story: from the level below it)
        z_hi = self.levels[j][1]
        set_number(self.lo["z"], z_lo * self._k)
        set_number(self.hi["z"], z_hi * self._k)
        self.checks["z"].setChecked(True)

    def _show_all(self):
        self.cleared = True
        self.accept()

    def values(self) -> Optional[ViewLimits]:
        """The limits in model units (ValueError for a number not read); None: Show All."""
        if self.cleared:
            return None
        out = {}
        for ax in AXES:
            if not self.checks[ax].isChecked():
                out[ax] = None
                continue
            vals = []
            for e in (self.lo[ax], self.hi[ax]):
                t = e.text().strip()
                if not t:
                    vals.append(None)
                    continue
                try:
                    vals.append(get_number(e) / self._k)
                except (TypeError, ValueError):
                    raise ValueError(f"{ax.upper()}: '{t}' is not a number") from None
            lo, hi = vals
            if lo is not None and hi is not None and lo > hi:
                lo, hi = hi, lo
            out[ax] = None if (lo is None and hi is None) else (lo, hi)
        lim = ViewLimits(out["x"], out["y"], out["z"], cut=self.cut.isChecked())
        return lim if lim.any() else None

    def _ok(self):
        try:
            self.values()
        except ValueError as e:
            self.error.setText(str(e))
            return
        self.accept()

    def sizeHint(self):  # noqa: N802 (Qt name)
        return QtCore.QSize(440, super().sizeHint().height())


def plane_list(limits: Optional[ViewLimits]):
    """[(origin, normal)] of the cut-away planes (the kept side: where the normal points)."""
    out = []
    if limits is None or not limits.active() or not limits.cut:
        return out
    for k, r in enumerate((limits.x, limits.y, limits.z)):
        if r is None:
            continue
        for v, sign in ((r[0], 1.0), (r[1], -1.0)):
            if v is None:
                continue
            o, n = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            o[k], n[k] = float(v), sign
            out.append((tuple(o), tuple(n)))
    return out


def cut_faces(solid, planes, eps: float):
    """The faces a solid drawing shows where the limits cut it: for every plane, the
    section of each solid (its cells carry "SolidId": a convex piece of a member's
    section, or an area with its openings) filled as it really is - the void of a
    hollow box / pipe and an opening stay open - a
    hair to the kept side of the plane (so the plane itself does not take it away) -
    and their outlines.  (polys, lines) vtkPolyData, or (None, None)."""
    import numpy as np
    from vtkmodules.util import numpy_support as ns
    from . import vtk_lite as vtk
    if solid is None or solid.GetNumberOfCells() == 0 or not planes:
        return None, None
    has_ids = solid.GetCellData().GetArray("SolidId") is not None
    app_p, app_l = vtk.vtkAppendPolyData(), vtk.vtkAppendPolyData()
    n_p = n_l = 0
    for o, n in planes:
        pl = vtk.vtkPlane()
        pl.SetOrigin(*o)
        pl.SetNormal(*n)
        cutter = vtk.vtkCutter()
        cutter.SetCutFunction(pl)
        cutter.SetInputData(solid)
        cutter.GenerateTrianglesOff()
        cutter.Update()
        cut = cutter.GetOutput()
        if cut.GetNumberOfCells() == 0:
            continue
        lines = cut.GetLines()
        conn = ns.vtk_to_numpy(lines.GetConnectivityArray()) if hasattr(lines, "GetConnectivityArray") else None
        offs = ns.vtk_to_numpy(lines.GetOffsetsArray()) if hasattr(lines, "GetOffsetsArray") else None
        if conn is None or offs is None or len(offs) < 2:
            continue
        pts = ns.vtk_to_numpy(cut.GetPoints().GetData())
        segs = [(int(conn[offs[i]]), int(conn[offs[i + 1] - 1])) for i in range(len(offs) - 1)]
        if has_ids and cut.GetCellData().GetArray("SolidId") is not None:
            sid = ns.vtk_to_numpy(cut.GetCellData().GetArray("SolidId"))
        else:
            sid = np.zeros(len(segs), dtype=int)
        shift = np.asarray(n, float) * eps
        # the outline: a segment two pieces share (inside the wall of a box / pipe, between
        # the flange and the web of an I) is no edge of the section - only the real ones
        q = np.round(pts / max(eps, 1e-12)).astype(np.int64)
        keyc: Dict[tuple, int] = {}
        for a, b in segs:
            ka, kb = tuple(q[a]), tuple(q[b])
            k2 = (ka, kb) if ka <= kb else (kb, ka)
            keyc[k2] = keyc.get(k2, 0) + 1
        edge = [(a, b) for a, b in segs if keyc[(tuple(q[a]), tuple(q[b])) if tuple(q[a]) <= tuple(q[b])
                                                else (tuple(q[b]), tuple(q[a]))] == 1]
        if edge:
            E = vtk.vtkPoints()
            E.SetData(ns.numpy_to_vtk(np.ascontiguousarray(pts + shift, dtype=float), deep=True))
            EL = vtk.vtkCellArray()
            for a, b in edge:
                EL.InsertNextCell(2)
                EL.InsertCellPoint(a)
                EL.InsertCellPoint(b)
            epd = vtk.vtkPolyData()
            epd.SetPoints(E)
            epd.SetLines(EL)
            app_l.AddInputData(epd)
            n_l += 1
        groups: Dict[int, list] = {}
        for k, sg in enumerate(segs):
            groups.setdefault(int(sid[k]), []).append(sg)
        for sgs in groups.values():
            used = sorted({i for sg in sgs for i in sg})
            index = {i: j for j, i in enumerate(used)}
            P = vtk.vtkPoints()
            P.SetData(ns.numpy_to_vtk(np.ascontiguousarray(pts[used] + shift, dtype=float), deep=True))
            L = vtk.vtkCellArray()
            for a, b in sgs:
                L.InsertNextCell(2)
                L.InsertCellPoint(index[a])
                L.InsertCellPoint(index[b])
            loop = vtk.vtkPolyData()
            loop.SetPoints(P)
            loop.SetLines(L)
            tri = vtk.vtkContourTriangulator()
            tri.SetInputData(loop)
            tri.Update()
            face = tri.GetOutput()
            if face.GetNumberOfCells():
                app_p.AddInputData(face)
                n_p += 1
    if not n_p and not n_l:
        return None, None
    polys = lines_out = None
    if n_p:
        app_p.Update()
        polys = vtk.vtkPolyData()
        polys.ShallowCopy(app_p.GetOutput())
    if n_l:
        app_l.Update()
        lines_out = vtk.vtkPolyData()
        lines_out.ShallowCopy(app_l.GetOutput())
    return polys, lines_out


class CutClip:
    """What is seen of a member across the cut-away box: its part inside the limits.
    (Picking and window selection take the visible part only - a click where a member
    was cut away does not take it.)"""

    def __init__(self, limits: ViewLimits, tol: float = 1e-9):
        self.b = limits.bounds()
        self.tol = float(tol)

    def inside(self, p) -> bool:
        t = self.tol
        return all(lo - t <= float(v) <= hi + t for v, (lo, hi) in zip(p, self.b))

    def seg(self, a, b):
        """The part of segment a-b inside the box: (a', b'), or None when all of it is cut away."""
        t0, t1 = 0.0, 1.0
        for k, (lo, hi) in enumerate(self.b):
            a_k, d = float(a[k]), float(b[k]) - float(a[k])
            for bound, sign in ((lo, 1.0), (hi, -1.0)):
                if bound in (float("-inf"), float("inf")):
                    continue
                # kept where sign * (x - bound) >= 0
                f0 = sign * (a_k - bound)
                df = sign * d
                if abs(df) < 1e-15:
                    if f0 < -self.tol:
                        return None
                    continue
                t = -f0 / df
                if df > 0:
                    t0 = max(t0, t)
                else:
                    t1 = min(t1, t)
                if t0 > t1 + 1e-12:
                    return None
        if t1 - t0 <= 1e-12:
            return None
        pa = tuple(float(a[k]) + (float(b[k]) - float(a[k])) * t0 for k in range(3))
        pb = tuple(float(a[k]) + (float(b[k]) - float(a[k])) * t1 for k in range(3))
        return pa, pb

    def poly(self, pts):
        """The part of polygon ``pts`` inside the box (Sutherland-Hodgman), or None."""
        out = [tuple(float(v) for v in p) for p in pts]
        for k, (lo, hi) in enumerate(self.b):
            for bound, sign in ((lo, 1.0), (hi, -1.0)):
                if bound in (float("-inf"), float("inf")) or not out:
                    continue
                src, out = out, []
                n = len(src)
                for i in range(n):
                    p, q = src[i], src[(i + 1) % n]
                    fp, fq = sign * (p[k] - bound), sign * (q[k] - bound)
                    if fp >= -self.tol:
                        out.append(p)
                    if (fp >= -self.tol) != (fq >= -self.tol) and abs(fp - fq) > 1e-15:
                        t = fp / (fp - fq)
                        out.append(tuple(p[j] + (q[j] - p[j]) * t for j in range(3)))
        return out if len(out) >= 3 else None
