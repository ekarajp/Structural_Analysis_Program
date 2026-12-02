"""3-D Cut: the view limits of a 3-D window, a box adjusted with the mouse.

The toolbar's 3D Cut Box button (View > 3D Cut Box) turns the cut of the active 3-D
window on and off: off, nothing is cut - all is seen; on, the box it had (all the
building at first) cuts the model.  While it is on, the box is drawn faintly with a
small handle in the middle of each face; near a handle the handle grows and shows its
double arrow (the way the face moves).  Dragging it moves that face along its axis and
cuts the model as it goes; near a grid line or a story level the face holds to it
(Shift: free).  The value is shown by the cursor; the cut faces are filled when the
mouse is let go.  The box is not drawn while another command (drawing, editing) runs,
nor after Esc / Hide Handles (the cut stays).  On a handle, right click: Reset Box,
This Face Back to the Building, Set by Numbers, Cut Away / Whole Members, Hide Handles,
Turn 3D Cut Off - the same as the window's "3D Cut" button.

Only what the window shows changes (``ViewConfig.limits``); the model is not changed.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from . import vtk_lite as vtk
from .view_limits import ViewLimits, model_extent

# the defaults (magenta: apart from the members' colours); Options > Graphics Colors >
# Interaction: "3D Cut Box" and "3D Cut Box - the handle under the cursor"
BOX_COLOR = (0.82, 0.12, 0.78)
HOT_COLOR = (1.0, 0.25, 0.95)


def colors():
    """(box and handles, the handle under the cursor) - the colours set in Options."""
    from . import scene
    return (tuple(scene.COLORS.get("cut_box", BOX_COLOR)), tuple(scene.COLORS.get("cut_box_hot", HOT_COLOR)))
HANDLE_PIXELS = 12  # how near (pixels) the cursor takes a handle
SNAP_PIXELS = 10  # how near a face holds to a grid line / level
FACES = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]  # (axis, 0 = low side / 1 = high side)


class CutBoxEditor:
    """The box, its handles and the dragging of a 3-D window (``vp``)."""

    def __init__(self, vp):
        self.vp = vp
        self.active = False
        self.hot: Optional[int] = None  # the face under the cursor
        self.drag: Optional[dict] = None
        self.ren = None
        self.actors: List = []
        self.label = None
        self.handles = True  # (Esc / Hide Handles: the box not drawn, the cut stays)

    def shown(self) -> bool:
        """The box drawn and its handles taken: on, handles not hidden, no other command running."""
        if not self.active or not self.handles:
            return False
        tool = getattr(self.vp.state, "tool", None)
        return tool is None or getattr(tool, "name", "select") == "select" or self.drag is not None

    # ----------------------------------------------------------------- the box
    def extent(self) -> List[float]:
        """The building's box with a margin: where a face with no limit lies."""
        (x0, x1), (y0, y1), (z0, z1) = model_extent(self.vp.doc.model)
        size = max(x1 - x0, y1 - y0, z1 - z0, 1.0)
        mg = 0.04 * size
        return [x0 - mg, x1 + mg, y0 - mg, y1 + mg, z0 - mg, z1 + mg]

    def bounds(self) -> List[float]:
        """The box: the limits where there are, else the building's box."""
        b = self.extent()
        lim = self.vp.view_limits
        if lim is not None:
            for k, r in enumerate((lim.x, lim.y, lim.z)):
                if r is None:
                    continue
                if r[0] is not None:
                    b[2 * k] = r[0]
                if r[1] is not None:
                    b[2 * k + 1] = r[1]
        return b

    def face_center(self, b, face: int) -> Tuple[float, float, float]:
        ax, side = FACES[face]
        c = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]
        c[ax] = b[2 * ax + side]
        return tuple(c)

    # ----------------------------------------------------------------- on / off
    def start(self) -> None:
        if self.active:
            return
        self.active = True
        rw = self.vp.vtk_widget.GetRenderWindow()
        if rw.GetNumberOfLayers() < 2:
            rw.SetNumberOfLayers(2)
        self.ren = vtk.vtkRenderer()
        self.ren.SetLayer(1)
        self.ren.InteractiveOff()
        self.ren.SetActiveCamera(self.vp.renderer.GetActiveCamera())
        rw.AddRenderer(self.ren)
        self.label = vtk.vtkTextActor()
        tp = self.label.GetTextProperty()
        tp.SetFontSize(14)
        tp.SetColor(0.1, 0.1, 0.1)
        tp.SetBackgroundColor(1.0, 1.0, 0.86)
        tp.SetBackgroundOpacity(0.92)
        tp.SetFrame(True)
        tp.SetFrameColor(*colors()[0])
        self.label.SetVisibility(False)
        self.ren.AddViewProp(self.label)
        self.redraw()

    def stop(self) -> None:
        if not self.active:
            return
        self.active = False
        if self.drag is not None:
            self._end_drag()
        rw = self.vp.vtk_widget.GetRenderWindow()
        if self.ren is not None:
            rw.RemoveRenderer(self.ren)
        self.ren, self.actors, self.label, self.hot = None, [], None, None

    # ----------------------------------------------------------------- drawing
    def redraw(self) -> None:
        if not self.active or self.ren is None:
            return
        for a in self.actors:
            self.ren.RemoveActor(a)
        self.actors = []
        if not self.shown():
            if self.label is not None:
                self.label.SetVisibility(False)
            return
        b = self.bounds()
        size = max(b[1] - b[0], b[3] - b[2], b[5] - b[4], 1e-6)
        box_color, hot_color = self._colors = colors()
        # the 12 edges
        cube = vtk.vtkOutlineSource()
        cube.SetBounds(*b)
        cube.Update()
        edges = vtk.vtkActor()
        m = vtk.vtkPolyDataMapper()
        m.SetInputData(cube.GetOutput())
        edges.SetMapper(m)
        edges.GetProperty().SetColor(*box_color)
        edges.GetProperty().SetOpacity(0.45)  # (faint: the box is seen, the work is not hidden)
        edges.GetProperty().SetLineWidth(1.0)
        edges.GetProperty().LightingOff()
        edges.PickableOff()
        self.ren.AddActor(edges)
        self.actors.append(edges)
        # the face being dragged / under the cursor: shown faintly
        face = self.drag["face"] if self.drag is not None else self.hot
        if face is not None:
            ax, side = FACES[face]
            lo, hi = list(b[0::2]), list(b[1::2])
            lo[ax] = hi[ax] = b[2 * ax + side]
            plane = vtk.vtkCubeSource()
            plane.SetBounds(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
            pa = vtk.vtkActor()
            pm = vtk.vtkPolyDataMapper()
            pm.SetInputConnection(plane.GetOutputPort())
            pa.SetMapper(pm)
            pa.GetProperty().SetColor(*box_color)
            pa.GetProperty().SetOpacity(0.12)
            pa.GetProperty().LightingOff()
            pa.PickableOff()
            self.ren.AddActor(pa)
            self.actors.append(pa)
        # the handles: a small dot in the middle of each face; the one near the cursor (or
        # dragged) bigger, with its double arrow along its axis (out of the box and into it)
        r = 0.018 * size
        for k in range(6):
            s = vtk.vtkSphereSource()
            s.SetCenter(*self.face_center(b, k))
            s.SetRadius(r if k == face else 0.6 * r)
            s.SetThetaResolution(16)
            s.SetPhiResolution(12)
            ha = vtk.vtkActor()
            hm = vtk.vtkPolyDataMapper()
            hm.SetInputConnection(s.GetOutputPort())
            ha.SetMapper(hm)
            ha.GetProperty().SetColor(*(hot_color if k == face else box_color))
            ha.GetProperty().SetAmbient(0.4)
            ha.PickableOff()
            self.ren.AddActor(ha)
            self.actors.append(ha)
            if k != face:
                continue
            ax, _side = FACES[k]
            e = np.zeros(3)
            e[ax] = 1.0
            c = np.array(self.face_center(b, k))
            color = hot_color
            stem = vtk.vtkLineSource()
            stem.SetPoint1(*(c - e * 5.0 * r))
            stem.SetPoint2(*(c + e * 5.0 * r))
            for src, lit in ((stem, False),) + tuple((self._cone(c + sgn * e * 5.0 * r, sgn * e, r), True)
                                                     for sgn in (1.0, -1.0)):
                aa = vtk.vtkActor()
                am = vtk.vtkPolyDataMapper()
                am.SetInputConnection(src.GetOutputPort())
                aa.SetMapper(am)
                aa.GetProperty().SetColor(*color)
                aa.GetProperty().SetLineWidth(2.5)
                if not lit:
                    aa.GetProperty().LightingOff()
                else:
                    aa.GetProperty().SetAmbient(0.5)
                aa.PickableOff()
                self.ren.AddActor(aa)
                self.actors.append(aa)

    @staticmethod
    def _cone(tip_base, direction, r):
        """An arrow head at ``tip_base`` pointing along ``direction``."""
        cone = vtk.vtkConeSource()
        cone.SetHeight(3.2 * r)
        cone.SetRadius(1.4 * r)
        cone.SetResolution(16)
        cone.SetDirection(*direction)
        cone.SetCenter(*(np.asarray(tip_base) + np.asarray(direction) * 1.6 * r))
        return cone

    def sync_camera(self) -> None:
        """(the box lies outside the building: its depth range too)"""
        if self.ren is None:
            return
        if self.actors and getattr(self, "_colors", None) != colors():  # (Options > colours changed)
            self.redraw()
        cam = self.vp.renderer.GetActiveCamera()
        near, far = cam.GetClippingRange()
        b = self.bounds()
        pos, d = np.array(cam.GetPosition()), np.array(cam.GetDirectionOfProjection())
        corners = [np.array([b[i], b[2 + j], b[4 + k]]) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        depth = [float((c - pos) @ d) for c in corners]
        lo, hi = min(depth), max(depth)
        if lo < near or hi > far:
            cam.SetClippingRange(max(min(near, lo * 0.98), 1e-4 * max(hi, 1e-6)), max(far, hi * 1.02))

    # ----------------------------------------------------------------- the mouse
    def handle_at(self, x: float, y: float) -> Optional[int]:
        b = self.bounds()
        best, best_d = None, HANDLE_PIXELS * _dpr(self.vp)
        for k in range(6):
            dx, dy = self.vp._display(self.face_center(b, k))
            d = math.hypot(dx - x, dy - y)
            if d < best_d:
                best, best_d = k, d
        return best

    def press(self, x: float, y: float) -> bool:
        if not self.shown():
            return False
        k = self.handle_at(x, y)
        if k is None:
            return False
        b = self.bounds()
        ax, side = FACES[k]
        c = np.array(self.face_center(b, k))
        e = np.zeros(3)
        e[ax] = 1.0
        L = max(b[1] - b[0], b[3] - b[2], b[5] - b[4], 1e-6)
        s0, s1 = np.array(self.vp._display(c)), np.array(self.vp._display(c + e * L))
        v = s1 - s0
        if float(v @ v) < 1e-6:  # (the axis seen end on: it cannot be dragged in this view)
            self.vp.state.status.emit(f"{'XYZ'[ax]} is seen end on here - turn the view to drag this face")
            return True
        self.drag = {"face": k, "ax": ax, "side": side, "start": (x, y), "v0": b[2 * ax + side],
                     "dir": v, "per_px": L / float(np.linalg.norm(v)), "L": L, "screen": s0,
                     "center": c, "e": e}
        self.drag["s0"] = self._along(x, y)
        self.vp._cut_dragging = True
        self.redraw()
        return True

    def move(self, x: float, y: float, free: bool = False) -> bool:
        if not self.shown():
            return False
        if self.drag is None:
            k = self.handle_at(x, y)
            if k != self.hot:
                self.hot = k
                self.redraw()
                self.vp.request_render()
            return False
        dr = self.drag
        s_now = self._along(x, y)
        if s_now is None or dr["s0"] is None:
            v = dr["dir"]
            dm = np.array([x - dr["start"][0], y - dr["start"][1]])
            val = dr["v0"] + float(dm @ v) / float(v @ v) * dr["L"]
        else:
            val = dr["v0"] + (s_now - dr["s0"])
        # (how far a pixel is along the axis here: for the snap)
        u = dr["dir"] / max(float(np.linalg.norm(dr["dir"])), 1e-12)  # (one pixel along the axis on screen)
        p1 = self._along(x + float(u[0]), y + float(u[1]))
        if p1 is not None and s_now is not None:
            dr["per_px"] = max(abs(p1 - s_now), 1e-9 * dr["L"])
        snap_name = None
        if not free:
            tol = SNAP_PIXELS * _dpr(self.vp) * dr["per_px"]
            best = None
            for name, s in self.snaps(dr["ax"]):
                if abs(s - val) <= tol and (best is None or abs(s - val) < abs(best[1] - val)):
                    best = (name, s)
            if best is not None:
                snap_name, val = best
        b = self.bounds()
        ax, side = dr["ax"], dr["side"]
        other = b[2 * ax + 1 - side]
        gap = 1e-3 * dr["L"]
        val = min(val, other - gap) if side == 0 else max(val, other + gap)
        self._set(ax, side, val)
        dr["value"], dr["snap"] = val, snap_name
        self._show_value(x, y, ax, val, snap_name)
        self.redraw()
        self.vp.request_render()
        return True

    def _along(self, x: float, y: float) -> Optional[float]:
        """Where the cursor's ray passes nearest the dragged face's axis (along it, from its
        centre at the press)."""
        dr = self.drag
        p0, d = self.vp._ray(x, y)
        c, e = dr["center"], dr["e"]
        w0 = c - p0
        a, bb, cc = float(e @ e), float(e @ d), float(d @ d)
        den = a * cc - bb * bb
        if abs(den) < 1e-12 * a * cc:
            return None
        return float((bb * float(d @ w0) - cc * float(e @ w0)) / den)

    def release(self) -> bool:
        if not self.active or self.drag is None:
            return False
        self._end_drag()
        return True

    def _end_drag(self) -> None:
        self.drag = None
        self.vp._cut_dragging = False
        if self.label is not None:
            self.label.SetVisibility(False)
        self.vp.set_view_limits(self.vp.view_limits)  # (the members left out, the cut faces: now)
        self.redraw()

    # ----------------------------------------------------------------- values
    def _set(self, ax: int, side: int, val: float) -> None:
        lim = self.vp.view_limits or ViewLimits()
        rs = [lim.x, lim.y, lim.z]
        r = list(rs[ax]) if rs[ax] is not None else [None, None]
        r[side] = float(val)
        rs[ax] = tuple(r)
        lim = ViewLimits(rs[0], rs[1], rs[2], cut=lim.cut, on=True)
        self.vp.config.limits = lim.to_dict()  # (drawn by the planes while dragging; set in full at the end)
        self.vp._sync_limits_button()

    def reset_box(self) -> None:
        """The box round all the building again: nothing cut (the cut stays on)."""
        lim = self.vp.view_limits
        self.vp.set_view_limits(ViewLimits(cut=lim.cut if lim is not None else True, on=True))
        self.redraw()

    def set_handles(self, on: bool) -> None:
        self.handles = bool(on)
        self.hot = None
        self.redraw()
        self.vp.request_render()

    def reset_face(self, face: int) -> None:
        lim = self.vp.view_limits
        if lim is None:
            return
        ax, side = FACES[face]
        rs = [lim.x, lim.y, lim.z]
        if rs[ax] is not None:
            r = list(rs[ax])
            r[side] = None
            rs[ax] = None if r == [None, None] else tuple(r)
        self.vp.set_view_limits(ViewLimits(rs[0], rs[1], rs[2], cut=lim.cut, on=lim.on))
        self.redraw()

    def snaps(self, ax: int):
        """(name, value) a face holds to: grid lines (X / Y), story levels (Z), the building's ends."""
        m = self.vp.doc.model
        out = []
        if ax in (0, 1):
            from ..model.grids import global_ordinate
            d = "XY"[ax]
            try:
                gm = m.view(self.vp.tower_filter())
            except Exception:
                gm = m
            for g in gm.grid_lines:
                if g.direction == d:
                    v = global_ordinate(gm, g)
                    if v is not None:
                        out.append((f"grid {g.name}", float(v)))
        else:
            for name, z in (m.levels() if hasattr(m, "levels") else []):
                out.append((name, float(z)))
        lo, hi = model_extent(m)[ax]
        out += [("the building's end", lo), ("the building's end", hi)]
        return out

    def _show_value(self, x, y, ax, val, snap_name) -> None:
        if self.label is None:
            return
        unit, k = self.vp._length_unit()
        txt = f" {'XYZ'[ax]} = {val * k:.3f} {unit}" + (f"  ({snap_name})" if snap_name else "") + " "
        self.label.SetInput(txt)
        self.label.SetDisplayPosition(int(x + 16), int(y + 12))
        self.label.SetVisibility(True)


def _dpr(vp) -> float:
    try:
        from .viewport import view_dpr
        return float(view_dpr(vp))
    except Exception:
        return 1.0
