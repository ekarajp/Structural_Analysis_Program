"""Design > Concrete Frame Design > Show Rebar in 3D (2026-12-10): a window of its own with the
members selected (none selected: every member with bars) drawn with their real sections, the
concrete see-through, and their bars inside - turned, zoomed and panned as the model views are.

Concrete opacity, which bars (longitudinal, stirrups / ties), beams / columns and the views
(3-D, plan, the two elevations) are set at the top."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PySide6 import QtCore, QtWidgets

from . import vtk_lite as vtk
from .rebar_3d import Bars, model_bars

LONG_COLOR = (0.70, 0.12, 0.10)
TIE_COLOR = (0.10, 0.35, 0.75)
CONCRETE_COLOR = (0.72, 0.72, 0.70)


def _lines(polys, scale_px: float):
    """One polydata of the polylines (points (n, 3), diameter) - drawn as tubes in pixels."""
    pts = vtk.vtkPoints()
    cells = vtk.vtkCellArray()
    k = 0
    for arr, _db, *_owner in polys:
        n = len(arr)
        if n < 2:
            continue
        for p in arr:
            pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
        cells.InsertNextCell(n)
        for i in range(n):
            cells.InsertCellPoint(k + i)
        k += n
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(cells)
    return pd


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
        self.opacity.setValue(15)
        self.opacity.setFixedWidth(120)
        self.opacity.setToolTip("Concrete opacity")
        bar.addWidget(self.opacity)
        self.show_long = QtWidgets.QCheckBox("Bars")
        self.show_tie = QtWidgets.QCheckBox("Stirrups / ties")
        self.show_beams = QtWidgets.QCheckBox("Beams")
        self.show_cols = QtWidgets.QCheckBox("Columns")
        for cb in (self.show_long, self.show_tie, self.show_beams, self.show_cols):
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

    def _build(self):
        from .extrude import frame_solids
        m = self.doc.model
        self.ren.RemoveAllViewProps()
        frames = set(self._shown_frames())
        b = self.bars
        self.concrete = None
        solid, _missing = frame_solids(m, [n for n in b.frames if n in frames])
        if solid is not None:
            mp = vtk.vtkPolyDataMapper()
            mp.SetInputData(solid)
            mp.ScalarVisibilityOff()
            a = vtk.vtkActor()
            a.SetMapper(mp)
            a.GetProperty().SetColor(*CONCRETE_COLOR)
            a.GetProperty().SetEdgeVisibility(0)
            self.concrete = a
            self.ren.AddActor(a)
        self.bar_actors = {}
        for kind, polys, color, width in (("long", b.long, LONG_COLOR, 3.0), ("tie", b.tie, TIE_COLOR, 1.6)):
            polys = [p for p in polys if self._in(p, frames)]
            if not polys:
                continue
            mp = vtk.vtkPolyDataMapper()
            mp.SetInputData(_lines(polys, width))
            a = vtk.vtkActor()
            a.SetMapper(mp)
            pr = a.GetProperty()
            pr.SetColor(*color)
            pr.SetLineWidth(width)
            try:
                pr.SetRenderLinesAsTubes(True)
            except AttributeError:
                pass
            self.bar_actors[kind] = a
            self.ren.AddActor(a)
        self._style()
        n_long = len([p for p in b.long if self._in(p, frames)])
        n_tie = len([p for p in b.tie if self._in(p, frames)])
        self.info.setText(f"{len(frames)} members · {n_long} bars · {n_tie} stirrups / ties - drag to turn, "
                          f"wheel to zoom, Shift+drag to pan" if frames else
                          "No members with bars: give them bars in Add/Edit Beam / Column Rebar.")

    @staticmethod
    def _in(poly, frames) -> bool:
        return poly[2] in frames

    def _rebuild(self, *_a):
        self._build()
        self._render()

    def _style(self, *_a):
        if self.concrete is not None:
            v = self.opacity.value() / 100.0
            self.concrete.SetVisibility(v > 0)
            self.concrete.GetProperty().SetOpacity(max(v, 0.01))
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
