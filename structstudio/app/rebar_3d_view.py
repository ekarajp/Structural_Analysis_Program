"""Design > Concrete Frame Design > Show Rebar in 3D (2026-12-10): a window of its own with the
whole building drawn faintly with its real sections (frames, floors, walls) and the bars of the
members selected (none selected: of every member with bars) inside - each bar its own diameter,
its bends, hooks and laps drawn; turned, zoomed and panned as the model views are; a click on a
bar names it.  Members without bars show no bars.

Concrete opacity, which bars (longitudinal, stirrups / ties), beams / columns, floors / walls and
the views (3-D, plan, the two elevations) are set at the top."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PySide6 import QtCore, QtWidgets

from . import vtk_lite as vtk
from .rebar_3d import Bars, model_bars

LONG_COLOR = (0.70, 0.12, 0.10)
TIE_COLOR = (0.10, 0.35, 0.75)
CONCRETE_COLOR = (0.72, 0.72, 0.70)


def _tubes(polys, ids, L: float, sides: int = 8):
    """The bars as tubes of their own diameters: one polydata of the centre lines (points
    (n, 3), diameter m, ...), the radius as point scalars, each line's bar id as cell data."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkIntArray
    from vtkmodules.vtkFiltersCore import vtkTubeFilter
    keep = [(p, i) for p, i in zip(polys, ids) if len(p[0]) >= 2]
    if not keep:
        return None
    xyz = np.vstack([p[0] for p, _i in keep]).astype(float)
    rad = np.concatenate([np.full(len(p[0]), p[1] / 2 / L) for p, _i in keep])
    conn, start = [], 0
    for p, _i in keep:
        n = len(p[0])
        conn.append(np.concatenate([[n], np.arange(start, start + n)]))
        start += n
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(xyz, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetCells(len(keep), numpy_to_vtkIdTypeArray(np.concatenate(conn).astype(np.int64), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(cells)
    r = numpy_to_vtk(rad, deep=True)
    r.SetName("radius")
    pd.GetPointData().SetScalars(r)
    bid = vtkIntArray()
    bid.SetName("bar")
    for _p, i in keep:
        bid.InsertNextValue(int(i))
    pd.GetCellData().AddArray(bid)
    tube = vtkTubeFilter()
    tube.SetInputData(pd)
    tube.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
    tube.SetNumberOfSides(sides)
    tube.CappingOn()
    tube.Update()
    return tube.GetOutput()


class Rebar3DWindow(QtWidgets.QDialog):
    def __init__(self, doc, frames: Optional[Sequence[str]] = None, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.setWindowTitle("Rebar 3D")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        m = doc.model
        self.bars: Bars = model_bars(m, frames)
        lay = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Concrete"))
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(12)
        self.opacity.setFixedWidth(120)
        self.opacity.setToolTip("Concrete opacity")
        bar.addWidget(self.opacity)
        self.show_long = QtWidgets.QCheckBox("Bars")
        self.show_tie = QtWidgets.QCheckBox("Stirrups / ties")
        self.show_beams = QtWidgets.QCheckBox("Beams")
        self.show_cols = QtWidgets.QCheckBox("Columns")
        self.show_areas = QtWidgets.QCheckBox("Floors / walls")
        for cb in (self.show_long, self.show_tie, self.show_beams, self.show_cols, self.show_areas):
            cb.setChecked(True)
            bar.addWidget(cb)
        bar.addStretch(1)
        self.view_btns = {}
        for name in ("3D", "Plan", "X", "Y", "Fit"):
            b = QtWidgets.QToolButton()
            b.setText(name)
            b.setToolTip({"3D": "3-D view", "Plan": "Plan", "X": "Elevation along X", "Y": "Elevation along Y",
                          "Fit": "Fit all"}[name])
            b.clicked.connect(lambda _=False, n=name: self.set_view(n))
            bar.addWidget(b)
            self.view_btns[name] = b
        lay.addLayout(bar)
        from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
        self.vtk = QVTKRenderWindowInteractor(self)
        lay.addWidget(self.vtk, 1)
        self.info = QtWidgets.QLabel()
        self.info.setEnabled(False)
        lay.addWidget(self.info)
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.97, 0.97, 0.96)
        self.ren.SetUseDepthPeeling(1)  # (see-through concrete drawn right over the bars)
        self.ren.SetMaximumNumberOfPeels(8)
        rw = self.vtk.GetRenderWindow()
        rw.SetAlphaBitPlanes(1)
        rw.SetMultiSamples(0)
        rw.AddRenderer(self.ren)
        self.iren = rw.GetInteractor()
        self.iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self._build()
        self.opacity.valueChanged.connect(self._style)
        for cb in (self.show_long, self.show_tie, self.show_beams, self.show_cols):
            cb.toggled.connect(self._rebuild)
        self.show_areas.toggled.connect(self._style)
        self._press = None
        self.iren.AddObserver("LeftButtonPressEvent", self._on_press, 1.0)
        self.iren.AddObserver("LeftButtonReleaseEvent", self._on_release, 1.0)
        self.resize(1000, 680)
        self.set_view("3D")

    # ------------------------------------------------------------------ picture
    def _shown_frames(self):
        m = self.doc.model
        keep = []
        for n in self.bars.frames:
            col = m.frames[n].type == "Column"
            if (col and self.show_cols.isChecked()) or (not col and self.show_beams.isChecked()):
                keep.append(n)
        return keep

    def _concrete_actor(self, solid, opacity_scale: float = 1.0):
        mp = vtk.vtkPolyDataMapper()
        mp.SetInputData(solid)
        mp.ScalarVisibilityOff()
        a = vtk.vtkActor()
        a.SetMapper(mp)
        a.GetProperty().SetColor(*CONCRETE_COLOR)
        a.GetProperty().SetEdgeVisibility(0)
        a._scale = opacity_scale
        self.ren.AddActor(a)
        return a

    def _build(self):
        from .extrude import area_solids, frame_solids
        m = self.doc.model
        L = m.units.factor("length")
        self.ren.RemoveAllViewProps()
        frames = set(self._shown_frames())
        b = self.bars
        # the whole building, faint: every frame with a section, the floors and walls
        if not hasattr(self, "_solids"):
            solid, _missing = frame_solids(m, list(m.frames))
            areas = [a for a in m.areas.values() if a.section and a.type not in ("Opening", "Null")]
            try:
                asolid = area_solids(m, areas) if areas else None
            except Exception:  # (a floor that cannot be built: the frames still shown)
                asolid = None
            self._solids = (solid, asolid)
        solid, asolid = self._solids
        self.concrete = self._concrete_actor(solid) if solid is not None else None
        self.area_actor = self._concrete_actor(asolid, 0.6) if asolid is not None else None
        self.bar_actors = {}
        self._shown = {}
        for kind, polys, color in (("long", b.long, LONG_COLOR), ("tie", b.tie, TIE_COLOR)):
            ids = [i for i, p in enumerate(polys) if self._in(p, frames)]
            if not ids:
                continue
            self._shown[kind] = polys
            pd = _tubes([polys[i] for i in ids], ids, L, 8 if kind == "long" else 6)
            if pd is None:
                continue
            mp = vtk.vtkPolyDataMapper()
            mp.SetInputData(pd)
            mp.ScalarVisibilityOff()
            a = vtk.vtkActor()
            a.SetMapper(mp)
            a.GetProperty().SetColor(*color)
            a._kind = kind
            self.bar_actors[kind] = a
            self.ren.AddActor(a)
        self._style()
        n_long = len([p for p in b.long if self._in(p, frames)])
        n_tie = len([p for p in b.tie if self._in(p, frames)])
        self.info.setText(f"{len(frames)} members with bars · {n_long} bars · {n_tie} stirrups / ties - drag to "
                          f"turn, wheel to zoom, Shift+drag to pan, click a bar to name it" if frames else
                          "No members with bars: give them bars in Add/Edit Beam / Column Rebar.")

    # ------------------------------------------------------------------ naming a bar
    def _on_press(self, obj, _ev):
        self._press = obj.GetEventPosition()

    def _on_release(self, obj, _ev):
        pos = obj.GetEventPosition()
        if self._press is None or abs(pos[0] - self._press[0]) + abs(pos[1] - self._press[1]) > 3:
            return
        self.pick_at(*pos)

    def pick_at(self, x: int, y: int) -> str:
        """The bar under the pointer, named in the line below the picture ("" none)."""
        from vtkmodules.vtkRenderingCore import vtkCellPicker
        pk = vtkCellPicker()
        pk.SetTolerance(0.002)
        for a in self.ren.GetActors():
            a.SetPickable(1 if getattr(a, "_kind", None) else 0)
        if not pk.Pick(x, y, 0, self.ren):
            return ""
        a = pk.GetActor()
        kind = getattr(a, "_kind", None)
        if kind is None:
            return ""
        arr = a.GetMapper().GetInput().GetCellData().GetArray("bar")
        cid = pk.GetCellId()
        if arr is None or cid < 0:
            return ""
        text = self.bar_text(kind, int(arr.GetValue(cid)))
        self.info.setText(text)
        return text

    def bar_text(self, kind: str, i: int) -> str:
        pts, db, owner, size = self._shown.get(kind, self.bars.long if kind == "long" else self.bars.tie)[i]
        L = self.doc.model.units.factor("length")
        run = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) * L
        what = "bar" if kind == "long" else "stirrup / tie"
        return f"{size} ({db * 1000:.0f} mm) {what} of {owner} · length {run:.2f} m along its centre line"

    @staticmethod
    def _in(poly, frames) -> bool:
        return poly[2] in frames

    def _rebuild(self, *_a):
        self._build()
        self._render()

    def _style(self, *_a):
        v = self.opacity.value() / 100.0
        for a, on in ((self.concrete, True), (self.area_actor, self.show_areas.isChecked())):
            if a is not None:
                a.SetVisibility(v > 0 and on)
                a.GetProperty().SetOpacity(max(v * a._scale, 0.01))
        for kind, cb in (("long", self.show_long), ("tie", self.show_tie)):
            a = self.bar_actors.get(kind)
            if a is not None:
                a.SetVisibility(cb.isChecked())
        self._render()

    def set_view(self, name: str):
        cam = self.ren.GetActiveCamera()
        if name != "Fit":
            pos = {"3D": (1, -1.4, 0.9), "Plan": (0, 0, 1), "X": (0, -1, 0), "Y": (1, 0, 0)}[name]
            cam.SetFocalPoint(0, 0, 0)
            cam.SetPosition(*pos)
            cam.SetViewUp(*((0, 1, 0) if name == "Plan" else (0, 0, 1)))
        self.ren.ResetCamera()
        self._render()

    def _render(self):
        """Drawn only once the window is on screen (a render before that has no surface)."""
        if self.isVisible():
            self.vtk.GetRenderWindow().Render()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.iren.Initialize()
        QtCore.QTimer.singleShot(0, self, lambda: self.set_view("3D"))

    def closeEvent(self, ev):
        try:
            self.vtk.GetRenderWindow().Finalize()
        except Exception:
            pass
        super().closeEvent(ev)
