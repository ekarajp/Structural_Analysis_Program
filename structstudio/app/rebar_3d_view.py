"""Design > Concrete Frame Design > Show Rebar in 3D (2026-12-10): a window of its own with the
whole building drawn faintly with its real sections (frames, floors, walls) and the bars of the
members selected (none selected: of every member with bars) inside - each bar its own diameter,
its bends, hooks and laps drawn; turned, zoomed and panned as the model views are; a click on a
bar names it.  Members without bars show no bars.

Concrete opacity, which bars (longitudinal, stirrups / ties), beams / columns, floors / walls and
the views (3-D, plan, the two elevations) are set at the top."""
from __future__ import annotations

from itertools import product
from typing import Optional, Sequence

import numpy as np
from PySide6 import QtCore, QtWidgets

from . import vtk_lite as vtk
from .gl_widget import GLWidget
from .rebar_3d import Bars, model_bars

LONG_COLOR = (0.70, 0.12, 0.10)
TIE_COLOR = (0.10, 0.35, 0.75)
SPLICE_COLOR = (0.95, 0.60, 0.05)  # (the sleeves of mechanical splices)
AUTO_REFRESH_FRAMES = 150  # (more members than this: the picture waits for Refresh after a change)
CONCRETE_COLOR = (0.72, 0.72, 0.70)


LINES_ABOVE = 400_000  # (points of stirrups / ties: more than this and they are drawn as lines)


def _tubes(polys, ids, L: float, sides: int = 8, tubes: bool = True):
    """The bars as tubes of their own diameters: one polydata of the centre lines (points
    (n, 3), diameter m, ...), the radius as point scalars, each line's bar id as cell data.
    ``tubes`` False: the centre lines themselves (a very large picture: its ties as lines -
    a tube round each would be millions of faces)."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkIntArray, vtkIdTypeArray
    from vtkmodules.vtkFiltersCore import vtkTubeFilter
    keep = [(p, i) for p, i in zip(polys, ids) if len(p[0]) >= 2]
    if not keep:
        return None
    xyz = np.vstack([p[0] for p, _i in keep]).astype(float)
    rad = np.concatenate([np.full(len(p[0]), p[1] / 2 / L) for p, _i in keep])
    # Modern vtkCellArray stores offsets separately from point indices. Use
    # the VTK build's ID width and retain one cell for each non-empty polyline.
    dtype = np.int64 if vtkIdTypeArray().GetDataTypeSize() == 8 else np.int32
    offsets = np.zeros(len(keep) + 1, dtype=dtype)
    offsets[1:] = np.cumsum([len(p[0]) for p, _ in keep])
    conn = np.arange(len(xyz), dtype=dtype)
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(xyz, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(conn, deep=True))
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
    if not tubes:
        return pd
    tube = vtkTubeFilter()
    tube.SetInputData(pd)
    tube.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
    tube.SetNumberOfSides(sides)
    tube.CappingOn()
    tube.Update()
    return tube.GetOutput()


def _end_markers(points, length):
    """One unpickable actor for the unpaired ends, independent of the sleeve geometry."""
    if not points:
        return None
    from vtkmodules.util.numpy_support import numpy_to_vtk
    xyz = vtk.vtkPoints()
    xyz.SetData(numpy_to_vtk(np.asarray([p for p, _, _ in points], dtype=float), deep=True))
    sizes = numpy_to_vtk(np.array([max(.022, 1.7 * db) / length for _, db, _ in points]), deep=True)
    sizes.SetName("marker radius")
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(xyz)
    cloud.GetPointData().SetScalars(sizes)
    diamond = vtk.vtkPlatonicSolidSource()
    diamond.SetSolidTypeToOctahedron()
    mapper = vtk.vtkGlyph3DMapper()
    mapper.SetInputData(cloud)
    mapper.SetSourceConnection(diamond.GetOutputPort())
    mapper.SetScaleArray("marker radius")
    mapper.SetScaleModeToScaleByMagnitude()
    mapper.ScalingOn()
    mapper.ScalarVisibilityOff()
    marker = vtk.vtkActor()
    marker.SetMapper(mapper)
    marker.GetProperty().SetColor(.98, .04, .15)
    marker.GetProperty().SetAmbient(.45)
    marker.SetPickable(False)
    return marker


class Rebar3DWindow(QtWidgets.QDialog):
    def __init__(self, doc, frames: Optional[Sequence[str]] = None, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.setWindowTitle("Rebar 3D")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        m = doc.model
        self._frames = list(frames) if frames else None  # (None: every member with bars)
        self._serial = getattr(doc, "project_serial", 0)
        self._L = m.units.factor("length")  # (of the units the bars' points are in)
        self._stale = False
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
        self.refresh_btn = QtWidgets.QToolButton()
        self.refresh_btn.setText("Refresh")
        self.refresh_btn.setToolTip("The model changed: draw its bars as they are now")
        self.refresh_btn.clicked.connect(self.refresh)
        self.refresh_btn.hide()
        bar.addWidget(self.refresh_btn)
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
        self.vtk = GLWidget(self)
        lay.addWidget(self.vtk, 1)
        self.info = QtWidgets.QLabel()
        self.info.setTextFormat(QtCore.Qt.PlainText)
        self.info.setWordWrap(True)
        self.info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.info.setToolTip("Right drag: turn. Middle drag: pan. Wheel: zoom. Click a bar: its name.")
        self.info.setEnabled(False)
        lay.addWidget(self.info)
        # Keep these limitations visible when the user identifies a bar or
        # switches from a 3-D view to a plan or a joint highlight.
        self.splice_status = QtWidgets.QLabel()
        self.splice_status.setTextFormat(QtCore.Qt.PlainText)
        self.splice_status.setWordWrap(True)
        self.splice_status.setMinimumWidth(0)
        self.splice_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        lay.addWidget(self.splice_status)
        self.joint_tools = QtWidgets.QWidget()
        controls = QtWidgets.QHBoxLayout(self.joint_tools)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QtWidgets.QLabel("Column joint"))
        self.joint_choice = QtWidgets.QComboBox()
        self.joint_choice.setAccessibleName("Column joint to review")
        self.joint_choice.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.joint_choice.activated.connect(self._choose_joint)
        controls.addWidget(self.joint_choice, 1)
        self.locate_joint = QtWidgets.QToolButton()
        self.locate_joint.setText("Locate joint")
        self.locate_joint.setToolTip("Zoom to this joint. Green marks mean aligned axes only.")
        self.locate_joint.clicked.connect(self._focus_joint)
        controls.addWidget(self.locate_joint)
        self.clear_joint = QtWidgets.QToolButton()
        self.clear_joint.setText("Clear marks")
        self.clear_joint.setToolTip("Clear the selected joint. Unmatched ends stay visible.")
        self.clear_joint.clicked.connect(lambda: self.mark_joint())
        controls.addWidget(self.clear_joint)
        lay.addWidget(self.joint_tools)
        # the picture is of an older model (it waits for Refresh): said on its own line,
        # which the text of a picked bar never replaces - and no bar is read from it
        self.stale_label = QtWidgets.QLabel("Old picture: the model changed. Refresh to read its bars.")
        self.stale_label.setStyleSheet("color: #c0392b; font-weight: bold;")
        self.stale_label.hide()
        lay.addWidget(self.stale_label)
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.97, 0.97, 0.96)
        self.ren.SetUseDepthPeeling(1)  # (see-through concrete drawn right over the bars)
        self.ren.SetMaximumNumberOfPeels(8)
        self.ren.SetNearClippingPlaneTolerance(0.0005)  # (close up to a bar without it cut away)
        rw = self.vtk.GetRenderWindow()
        rw.SetAlphaBitPlanes(1)
        rw.SetMultiSamples(0)
        rw.AddRenderer(self.ren)
        self.iren = rw.GetInteractor()
        # navigated as the model's 3-D windows are (navigation.py): right drag turns, middle drag
        # pans (Shift: turns), the wheel zooms at the pointer, a double click on the wheel fits;
        # the arrows turn (Ctrl: pan), + / - zoom, Home the 3-D view, F3 full view, Shift+F2 /
        # Shift+F3 zoom a step, Ctrl+Shift+F1 / F2 / F3 plan, elevation, 3-D; a left drag turns
        # too, a left click names a bar
        self.style = vtk.vtkInteractorStyleTrackballCamera()
        self.iren.SetInteractorStyle(self.style)
        self._nav = None
        self._nav_last = self._press = None
        for ev, fn in (("LeftButtonPressEvent", lambda o, e: self._down("left")),
                       ("LeftButtonReleaseEvent", lambda o, e: self._up("left")),
                       ("RightButtonPressEvent", lambda o, e: self._down("right")),
                       ("RightButtonReleaseEvent", lambda o, e: self._up("right")),
                       ("MiddleButtonPressEvent", lambda o, e: self._down("middle")),
                       ("MiddleButtonReleaseEvent", lambda o, e: self._up("middle")),
                       ("MouseMoveEvent", lambda o, e: self._move()),
                       ("MouseWheelForwardEvent", lambda o, e: self._wheel(+1)),
                       ("MouseWheelBackwardEvent", lambda o, e: self._wheel(-1)),
                       ("CharEvent", lambda o, e: None), ("KeyPressEvent", lambda o, e: None)):
            self.style.AddObserver(ev, fn)
        self._key_tag = self.iren.AddObserver("KeyPressEvent", lambda o, e: self._key(), 1.0)
        self._build()
        doc.on_change(self._doc_changed, weak=True)
        self.opacity.valueChanged.connect(self._style)
        for cb in (self.show_long, self.show_tie, self.show_beams, self.show_cols):
            cb.toggled.connect(self._rebuild)
        self.show_areas.toggled.connect(self._style)

        self.resize(1000, 680)
        self.set_view("3D")

    # ------------------------------------------------------------------ the model changes
    def _doc_changed(self, what: str):
        """The window shows the model as it is: another project opened - closed; the model,
        its bars or its units changed - drawn again (a large picture: on Refresh)."""
        try:
            if getattr(self.doc, "project_serial", 0) != self._serial:
                self._serial = getattr(self.doc, "project_serial", 0)
                self._stale = False
                self.bars = Bars()  # (nothing of the project before is left to show or click)
                self.close()
                return
            if what in ("lock", "results", "references", "file"):
                return
            if self._stale:
                return
            self._stale = True
            self.joint_tools.setEnabled(False)
            if len(self.bars.frames) > AUTO_REFRESH_FRAMES:
                self.refresh_btn.show()
                self.info.setText("The model changed - Refresh draws its bars as they are now.")
                self._show_stale()
            else:
                QtCore.QTimer.singleShot(0, self, self._refresh_if_stale)
        except RuntimeError:  # (the window is gone)
            pass

    def _refresh_if_stale(self):
        if self._stale:
            self.refresh()

    def refresh(self):
        """The bars of the model as it is now (the members asked for that are still there)."""
        m = self.doc.model
        self._stale = False
        self.refresh_btn.hide()
        self.stale_label.hide()
        frames = None if self._frames is None else [n for n in self._frames if n in m.frames]
        old_L = getattr(self, "_L", None)
        self._L = m.units.factor("length")
        if old_L and abs(old_L - self._L) > 1e-12 * max(old_L, self._L):
            self._rescale_camera(old_L / self._L)  # (the units changed: the same view of the same bars)
        self.bars = model_bars(m, frames) if frames is None or frames else Bars()
        if hasattr(self, "_solids"):
            del self._solids
        self._rebuild()

    # ------------------------------------------------------------------ picture
    def _shown_frames(self):
        m = self.doc.model
        keep = []
        for n in self.bars.frames:
            f = m.frames.get(n)
            if f is None:  # (deleted since the picture was drawn: gone at the next refresh)
                continue
            col = f.type == "Column"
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
        L = self._L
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
        hook_sizes = set()
        for kind, polys, color in (("long", b.long, LONG_COLOR), ("tie", b.tie, TIE_COLOR),
                                   ("splice", b.splice, SPLICE_COLOR)):
            ids = [i for i, p in enumerate(polys) if self._in(p, frames)]
            if not ids:
                continue
            self._shown[kind] = polys
            if kind != "splice":
                hook_sizes.update((polys[i][3], kind == "tie") for i in ids)
            as_lines = kind == "tie" and sum(len(polys[i][0]) for i in ids) > LINES_ABOVE
            pd = _tubes([polys[i] for i in ids], ids, L, 6 if kind == "tie" else 8, tubes=not as_lines)
            if pd is None:
                continue
            mp = vtk.vtkPolyDataMapper()
            mp.SetInputData(pd)
            mp.ScalarVisibilityOff()
            a = vtk.vtkActor()
            a.SetMapper(mp)
            a.GetProperty().SetColor(*color)
            if as_lines:
                a.GetProperty().SetLineWidth(1.5)
                a.GetProperty().LightingOff()
            a._kind = kind
            self.bar_actors[kind] = a
            self.ren.AddActor(a)
        self.end_actor = None
        if self.show_long.isChecked() and self.show_cols.isChecked():
            self.end_actor = _end_markers([p for p in b.unmatched if p[2] in frames], L)
            if self.end_actor is not None:
                self.ren.AddActor(self.end_actor)
        self._joint_status(frames, hook_sizes)
        # _rescale_camera moved the eye before these new (possibly rescaled)
        # actors existed. Update depth against the geometry actually drawn.
        self.ren.ResetCameraClippingRange()
        self._style()
        marked = getattr(self, "joint", None)
        self.joint_actors = []  # (taken away with everything else above)
        n_long = len([p for p in b.long if self._in(p, frames)])
        n_tie = len([p for p in b.tie if self._in(p, frames)])
        n_sp = len([p for p in b.splice if self._in(p, frames)])
        self.info.setText(f"{len(frames)} members with bars · {n_long} bars · {n_tie} stirrups / ties"
                          + (f" · {n_sp} mechanical splice{'s' if n_sp != 1 else ''}" if n_sp else "") + " · click a bar to name it"
                          if frames else
                          "No members with bars: give them bars in Add/Edit Beam / Column Rebar.")
        self._overview = self.info.text()
        self.clear_joint.setEnabled(False)
        if marked:  # (a joint was shown: shown again in the new picture)
            self.mark_joint(marked[0], marked[1])

    def _joint_status(self, frames, hook_sizes):
        from ..model.project_settings import hook_status, own_lengths
        m = self.doc.model
        visible = {key: sp for key, sp in self.bars.joints.items() if frames.intersection(key)}
        last = self.joint_choice.currentData()
        self.joint_choice.clear()
        # Unresolved connections come first. Keep the current selection on refresh.
        for key, sp in sorted(visible.items(), key=lambda row: (not row[1]["problems"], row[0])):
            n = sp.get("lower_only", 0) + sp.get("upper_only", 0)
            status = "unresolved" if sp["kind"] == "none" else sp["kind"]
            if n:
                status += f" · {n} unmatched"
            self.joint_choice.addItem(f"{key[0]} / {key[1]} · {status}", key)
            if key == last:
                self.joint_choice.setCurrentIndex(self.joint_choice.count() - 1)
        self.joint_tools.setVisible(bool(visible))
        self.joint_tools.setEnabled(not self._stale and self.show_long.isChecked())
        joints = list(visible.values())
        mechanical = [sp for sp in joints if sp["kind"] == "mechanical"]
        issues = [p for sp in mechanical for p in sp["problems"]]
        notes, tips = [], []
        if any(sp["kind"] == "none" for sp in joints):
            notes.append("Unresolved joint. Check bar sizes and development data in Column Rebar.")
        if mechanical:
            count = sum(sp.get("lower_only", 0) + sp.get("upper_only", 0) for sp in mechanical)
            if count:
                if count == 1:
                    notes.append("1 unmatched bar end. No sleeve there. Check Column Rebar.")
                else:
                    notes.append(f"{count} unmatched bar ends. No sleeve at these ends. Check Column Rebar.")
            elif issues:
                notes.append("Incomplete bar geometry. Check Column Rebar.")
            else:
                notes.append("Sleeves show alignment only. Verify size, strength and location.")
            if any(sp.get("inclined") for sp in mechanical):
                notes.append("Inclined bars. Verify splice orientation and clearance.")
            tips.extend(issues[:8])
        if self.end_actor is not None:
            notes.append("Red markers indicate unpaired ends.")
        if mechanical and issues:
            notes.append("Symbols indicate alignment only. Check splice strength and location.")
        if any(sp.get("size_conflicts") for sp in mechanical):
            notes.append("Different diameters. Specify the transition.")
        if any(sp["kind"] == "lap" for sp in joints):
            notes.append("Laps are schematic. Bar axes may overlap. Check offsets and clearance.")
        own = own_lengths(m)
        review = sorted({size for size, tie in hook_sizes if hook_status(m, size, tie, own=own)["review"]})
        if review:
            notes.append("Check hook sizes in Project Settings > Rebar.")
            tips.append("Hook sizes to review: " + ", ".join(review))
        self.splice_status.setText("  ".join(notes))
        self.splice_status.setToolTip("\n".join(notes + tips))
        self.splice_status.setVisible(bool(notes))

    # ------------------------------------------------------------------ naming a bar
    # ------------------------------------------------------------------ navigation
    def _down(self, button: str):
        x, y = self.iren.GetEventPosition()
        if button == "middle" and self.iren.GetRepeatCount() > 0:  # (double click on the wheel)
            self.set_view("Fit")
            return
        self._press = (x, y)
        self._nav = "pan" if button == "middle" and not self.iren.GetShiftKey() else "orbit"
        self._nav_last = (x, y)
        self._moved = False

    def _move(self):
        if self._nav is None:
            return
        from . import navigation
        x, y = self.iren.GetEventPosition()
        lx, ly = self._nav_last
        if abs(x - self._press[0]) + abs(y - self._press[1]) > 3:
            self._moved = True
        if self._nav == "orbit":
            navigation.orbit(self.ren, (x - lx) * navigation.ROTATE_DEG_PER_PIXEL,
                             -(y - ly) * navigation.ROTATE_DEG_PER_PIXEL)
        else:
            navigation.pan(self.ren, lx, ly, x, y)
        self._nav_last = (x, y)
        self._render()

    def _up(self, button: str):
        moved = getattr(self, "_moved", False)
        self._nav = None
        if button == "left" and not moved and self._press is not None:
            self.pick_at(*self._press)
        self._press = None

    def _wheel(self, direction: int):
        from . import navigation
        x, y = self.iren.GetEventPosition()
        self.zoom_at(x, y, navigation.WHEEL_FACTOR if direction > 0 else 1.0 / navigation.WHEEL_FACTOR)

    def zoom_at(self, x: float, y: float, factor: float):
        """Zoom keeping the point under (x, y) still - as close as wanted (the near plane follows)."""
        from . import navigation
        navigation.zoom_at(self.ren, x, y, factor)
        self.ren.ResetCameraClippingRange()
        self._render()

    def _key(self):
        from . import navigation
        key = self.iren.GetKeySym() or ""
        ctrl, shift = self.iren.GetControlKey(), self.iren.GetShiftKey()
        self.key(key, ctrl=bool(ctrl), shift=bool(shift))

    def key(self, key: str, ctrl: bool = False, shift: bool = False) -> bool:
        """The model windows' keys (False: not one)."""
        from . import navigation
        sz = self.vtk.GetRenderWindow().GetSize()
        cx, cy = sz[0] / 2, sz[1] / 2
        arrows = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, 1), "Down": (0, -1)}
        if key in arrows:
            dx, dy = arrows[key]
            if ctrl:
                navigation.pan(self.ren, cx, cy, cx - 0.1 * dx * sz[0], cy - 0.1 * dy * sz[1])
            else:
                navigation.orbit(self.ren, 15 * dx, 10 * dy)
            self._render()
        elif key in ("F1", "F2", "F3") and ctrl and shift:
            self.set_view({"F1": "Plan", "F2": "X", "F3": "3D"}[key])
        elif key in ("plus", "equal", "KP_Add") or (key == "F2" and shift):
            self.zoom_at(cx, cy, navigation.WHEEL_FACTOR)
        elif key in ("minus", "KP_Subtract") or (key == "F3" and shift):
            self.zoom_at(cx, cy, 1.0 / navigation.WHEEL_FACTOR)
        elif key == "F3":
            self.set_view("Fit")
        elif key == "Home":
            self.set_view("3D")
        else:
            return False
        return True

    def _show_stale(self) -> None:
        self.stale_label.show()

    def pick_at(self, x: int, y: int) -> str:
        """The bar under the pointer, named in the line below the picture ("" none; none
        either while the picture is older than the model - a bar of a deleted member)."""
        if getattr(self, "_stale", False):
            return ""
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

    # ------------------------------------------------------------------ a joint (P-I)
    def _choose_joint(self, index: int):
        key = self.joint_choice.itemData(index)
        if key:
            self.mark_joint(*key)

    def _focus_joint(self):
        key = self.joint_choice.currentData()
        if not key or not self.mark_joint(*key) or not self.joint_actors:
            return
        boxes = np.asarray([actor.GetBounds() for actor in self.joint_actors]).reshape(-1, 3, 2)
        bounds = np.column_stack((boxes[:, :, 0].min(axis=0), boxes[:, :, 1].max(axis=0)))
        self.ren.ResetCamera(bounds.ravel().tolist())
        self.ren.ResetCameraClippingRange()
        self._render()

    def mark_joint(self, lower: Optional[str] = None, upper: Optional[str] = None) -> str:
        """Show the joint of column ``lower`` with ``upper``: a ball on every bar at the floor -
        green where a bar above is on the line of the bar below, red (and larger) on a bar
        with no partner - and the joint in the line below the picture.  No names: the marks
        are taken away.  Returns the line ("" when there is nothing to show)."""
        for a in getattr(self, "joint_actors", []):
            self.ren.RemoveActor(a)
        self.joint_actors, self.joint = [], None
        self.clear_joint.setEnabled(False)
        if not self._stale:
            self.info.setText(self._overview)
        if (not lower or not upper or self._stale or not self.show_long.isChecked()
                or not self.show_cols.isChecked() or (lower, upper) not in self.bars.joints):
            self._render()
            return ""
        from .rebar_3d import joint_marks
        d = joint_marks(self.doc.model, lower, upper)
        if d is None:
            self._render()
            return ""
        k = self.doc.model.units.factor("length") / self._L  # (the picture's units may be older than the model's)
        r = max(d["size"], 0.012) / self._L
        from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm
        for pts, color, scale in ((d["in_line"], (0.10, 0.70, 0.25), 1.1),
                                  (np.vstack([d["lower_alone"], d["upper_alone"]]), (0.90, 0.10, 0.10), 1.85)):
            for x, y, z in np.asarray(pts, float).reshape(-1, 3) * k:
                src = vtk.vtkSphereSource()
                src.SetOutputPointsPrecision(vtkAlgorithm.DOUBLE_PRECISION)
                src.SetCenter(float(x), float(y), float(z))
                src.SetRadius(r * scale)
                src.SetThetaResolution(12)
                src.SetPhiResolution(8)
                mp = vtk.vtkPolyDataMapper()
                mp.SetInputConnection(src.GetOutputPort())
                a = vtk.vtkActor()
                a.SetMapper(mp)
                a.GetProperty().SetColor(*color)
                a.SetPickable(0)
                self.ren.AddActor(a)
                self.joint_actors.append(a)
        self.joint = (lower, upper, len(d["in_line"]), len(d["lower_alone"]) + len(d["upper_alone"]))
        self.info.setText(d["text"])
        self.clear_joint.setEnabled(True)
        for i in range(self.joint_choice.count()):
            if self.joint_choice.itemData(i) == (lower, upper):
                self.joint_choice.setCurrentIndex(i)
                break
        self.ren.ResetCameraClippingRange()
        self._render()
        return d["text"]

    def bar_text(self, kind: str, i: int) -> str:
        pts, db, owner, size = self._shown.get(kind, getattr(self.bars, kind, self.bars.long))[i]
        if kind == "splice":
            return f"{size} mechanical or welded splice of {owner} (alignment symbol only)"
        # (the points are in the units the picture was drawn in - not the model's of now)
        run = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) * self._L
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
        for kind, cb in (("long", self.show_long), ("tie", self.show_tie), ("splice", self.show_long)):
            a = self.bar_actors.get(kind)
            if a is not None:
                a.SetVisibility(cb.isChecked())
        self._render()

    def _rescale_camera(self, k: float) -> None:
        """The camera after the coordinates were multiplied by ``k`` (m -> mm: 1000): its
        place, the point it looks at and its scale move with them - what was in view stays."""
        try:
            cam = self.ren.GetActiveCamera()
            cam.SetPosition(*[k * v for v in cam.GetPosition()])
            cam.SetFocalPoint(*[k * v for v in cam.GetFocalPoint()])
            cam.SetParallelScale(k * cam.GetParallelScale())
        except Exception:  # (no camera yet)
            pass

    def _keep_in_view(self):
        """Limit the preset zoom if a projected corner crosses the viewport.

        In perspective the nearer column can extend past the bottom after
        ResetCamera + zoom, even in a wide window. Fit the visible box with
        a small margin without changing the view direction or focal point.
        """
        size = np.asarray(self.ren.GetSize(), float)
        box = np.asarray(self.ren.ComputeVisiblePropBounds(), float).reshape(3, 2)
        if np.any(size <= 0) or np.any(box[:, 0] > box[:, 1]):
            return
        radius = 0.
        for xyz in product(*box):
            self.ren.SetWorldPoint(*xyz, 1.)
            self.ren.WorldToDisplay()
            xy = np.asarray(self.ren.GetDisplayPoint()[:2])
            radius = max(radius, float(np.max(np.abs(2. * xy / size - 1.))))
        if radius > .96:
            cam = self.ren.GetActiveCamera()
            factor = radius / .96
            if cam.GetParallelProjection():
                cam.SetParallelScale(cam.GetParallelScale() * factor)
            else:
                tangent = np.tan(np.radians(cam.GetViewAngle()) / 2.)
                cam.SetViewAngle(float(np.degrees(2. * np.arctan(tangent * factor))))

    def set_view(self, name: str):
        """The model windows' views: 3D (perspective, from -X -Y above), Plan, X / Y elevations
        (parallel), Fit (all in view, the direction kept)."""
        from .scene import set_view
        if name == "Fit":
            self.ren.ResetCamera()
            self.ren.GetActiveCamera().Zoom(1.15)
        else:
            set_view(self.ren, {"3D": "3d", "Plan": "plan", "X": "xz", "Y": "yz"}[name])
        self._keep_in_view()
        self.ren.ResetCameraClippingRange()
        self._render()

    def _render(self):
        """Drawn only once the window is on screen (a render before that has no surface), and not after it was left."""
        if self.isVisible() and not self.vtk.released:
            self.vtk.GetRenderWindow().Render()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.iren.Initialize()
        QtCore.QTimer.singleShot(0, self, lambda: self.set_view("3D"))

    def done(self, r):
        """(25 Dec 2026, Codex P0) OK, Cancel and Esc come here and give no close event: left so, the window went with its OpenGL
        context still in it - gl_widget."""
        self._let_go()
        super().done(r)

    def closeEvent(self, ev):
        self._let_go()
        super().closeEvent(ev)

    def _let_go(self):
        if self.vtk.released:
            return
        # (22 Dec 2026: the observers' functions kept this window and its bars after it closed)
        self.style.RemoveAllObservers()
        self.iren.RemoveObserver(self._key_tag)
        self.ren.RemoveAllViewProps()
        self.vtk.release()
