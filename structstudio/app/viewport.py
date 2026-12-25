"""One model window: a VTK view (plan / 3D / elevation) with its own header.

Several windows share one :class:`~structstudio.app.state.ViewState` (tool,
selection, display options) like the model windows of ETABS / SAP2000.
"""
from __future__ import annotations

import copy
import os
import time

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Set, Tuple

import numpy as np
from . import vtk_lite as vtk
from PySide6 import QtCore, QtGui, QtWidgets

from . import navigation, scene, theme
from .display import DisplayOptions
from .document import Document
from .gl_widget import GLWidget
from .icons import icon
from .state import ViewState
from .tools import Plane, Preview, Tool, grid_ordinates, objects_crossing, objects_in_window, objects_on_line, point_in_polygon


SHELL_COMPONENTS = ("F11", "F22", "F12", "M11", "M22", "M12", "V13", "V23")
VIEW_KINDS = [("plan", "Plan"), ("3d", "3D"), ("xz", "Elevation X-Z"), ("yz", "Elevation Y-Z")]
CUSTOM = "__custom__"  # where-box entry: a plan / elevation at a typed coordinate



class ElidedLabel(QtWidgets.QLabel):
    """A one-line label that shortens its text with "..." instead of setting a minimum
    width: a narrow window header (6 or 9 windows) must not widen the program.
    ``text()`` stays the full text; the tooltip shows it when it is cut."""

    def minimumSizeHint(self):
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        r = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), QtCore.Qt.ElideRight, r.width())
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(r, int(self.alignment() | QtCore.Qt.AlignVCenter), text)
        p.end()


class _ShrinkCombo(QtWidgets.QComboBox):
    """A header combo: as wide as its text when there is room, down to the icon and a
    few characters when the header is narrow (the full text is in the drop-down)."""

    CHARS = 3

    def minimumSizeHint(self):
        full = super().sizeHint()
        icon = self.iconSize().width() + 4 if any(not self.itemIcon(i).isNull() for i in range(self.count())) else 0
        chars = 0 if icon else self.CHARS  # an icon says which kind it is; text needs a few letters
        w = icon + self.fontMetrics().averageCharWidth() * chars + 30  # text + arrow + frame
        return QtCore.QSize(min(full.width(), w), full.height())

    def showPopup(self):
        """Open the list right under the box.  A model window holds a native VTK window,
        which makes its parents native windows too; on Windows the position Qt takes for
        the list could then be the stale place of such a window (the list opened elsewhere,
        seen from the 3rd window on).  The place is worked out through the top-level
        window instead, which is always where it is shown."""
        super().showPopup()
        popup = self.view().window()
        top = self.window()
        if popup is None or popup is top:
            return
        try:
            below = top.mapToGlobal(self.mapTo(top, QtCore.QPoint(0, self.height())))
            above = top.mapToGlobal(self.mapTo(top, QtCore.QPoint(0, 0)))
            scr = (top.screen() or QtGui.QGuiApplication.primaryScreen()).availableGeometry()
            x = min(max(below.x(), scr.left()), scr.right() - popup.width() + 1)
            y = below.y()
            if y + popup.height() > scr.bottom() + 1 and above.y() - popup.height() >= scr.top():
                y = above.y() - popup.height()  # no room below: open upwards
            popup.move(x, y)
        except RuntimeError:
            pass


class _ShrinkCheck(QtWidgets.QCheckBox):
    """A header check box that drops its label (kept in the tooltip) when the header is narrow."""

    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self._full = text
        self.setToolTip(text)

    def sizeHint(self):
        fm = self.fontMetrics()
        h = super().sizeHint()
        return QtCore.QSize(self._box() + 6 + fm.horizontalAdvance(self._full), h.height())

    def minimumSizeHint(self):
        return QtCore.QSize(self._box() + 4, super().minimumSizeHint().height())

    def _box(self):
        return self.style().pixelMetric(QtWidgets.QStyle.PM_IndicatorWidth, None, self)

    def resizeEvent(self, ev):
        want = self._full if self.width() >= self.sizeHint().width() else ""
        if self.text() != want:
            self.setText(want)
        super().resizeEvent(ev)


class _SharpVTKWidget(GLWidget):
    """The VTK view rendered at the real pixel density of the screen the window is on.

    The stock widget takes the scale of the screen under the *mouse*, so with
    two monitors (or Windows display scaling 125 % / 150 %) the picture could be
    drawn at the wrong resolution and stretched - jagged lines and blurred text."""

    def _getPixelRatio(self):  # noqa: N802 (VTK's name)
        try:
            return float(self.devicePixelRatioF())
        except Exception:
            return 1.0

    def event(self, ev):  # moved to a screen of another scale: re-render at its density
        if ev.type() == QtCore.QEvent.KeyPress and ev.key() in (QtCore.Qt.Key_Tab, QtCore.Qt.Key_Backtab):
            vp = self.parent()
            while vp is not None and not hasattr(vp, "_on_tab"):
                vp = vp.parent()
            if vp is not None and vp._on_tab(ev.key() == QtCore.Qt.Key_Backtab):
                return True  # dynamic input: Tab goes to the next box, not to the next widget
        handled = super().event(ev)
        if ev.type() in _DPR_EVENTS:
            self.resizeEvent(QtGui.QResizeEvent(self.size(), self.size()))
        return handled


_DPR_EVENTS = tuple(getattr(QtCore.QEvent.Type, n) for n in ("DevicePixelRatioChange", "ScreenChangeInternal")
                    if hasattr(QtCore.QEvent.Type, n))

def view_dpr(view) -> float:
    """Physical / logical pixels of the window (VTK events and projections are in
    physical pixels; apertures are set in logical, device-independent pixels)."""
    w = getattr(view, "vtk_widget", None)
    try:
        return max(float(w.devicePixelRatioF()), 1.0) if w is not None else 1.0
    except Exception:
        return 1.0

def view_snap_objects(view):
    """(frames, areas, points) a snap may target in this window: what it shows -
    its plan / elevation, minus objects made invisible and object types switched
    off in its display options (None: no limit of that kind)."""
    m = view.doc.model
    vis = None
    try:
        plane_of = getattr(view, "_scene_plane", None)
        tf = getattr(view, "tower_filter", None)
        vis = scene.visible_sets(m, view.config.story if view.config.kind == "plan" else None,
                                 plane_of() if plane_of else None, tower=tf() if tf else None,
                                 same_level=bool(getattr(view.config, "same_level", True)))
    except Exception:
        vis = None
    now = getattr(view, "hidden_now", None)  # (made invisible, or left out by the 3D Cut)
    hf, ha, hp = now() if now is not None else getattr(view, "hidden", (set(), set(), set()))
    fr, ar, pt = (set(vis[0]), set(vis[1]), set(vis[2])) if vis else (None, None, None)
    o = getattr(view, "display_options", None)
    ft = o is not None and hasattr(o, "shows_frame_type")
    at = o is not None and hasattr(o, "shows_area_type")
    if hf or (ft and not all(o.shows_frame_type(t) for t in ("Beam", "Column", "Brace", "Null", "Rigid"))):
        fr = {n for n in (fr if fr is not None else m.frames)
              if n not in hf and (not ft or o.shows_frame_type(m.frames[n].type))}
    if ha or (at and not all(o.shows_area_type(t) for t in ("Floor", "Wall", "Ramp", "Opening"))):
        ar = {n for n in (ar if ar is not None else m.areas)
              if n not in ha and (not at or o.shows_area_type(m.areas[n].type))}
    if hp:
        pt = {n for n in (pt if pt is not None else m.points) if n not in hp}
    return fr, ar, pt


def view_work_plane_point(view, x: int, y: int):
    """3D: where a click with nothing snapped lands - the work plane of the form
    (through the last picked point: horizontal XY, or vertical XZ / YZ).  With no
    picked point, or "Snap only", there is no free point in 3D (a depth can not be
    guessed from the screen) (D14)."""
    tool = view.state.tool
    mode = getattr(tool.settings, "work_plane_3d", "Snap only")
    if not getattr(tool, "points", None) or mode.startswith("Snap"):
        return None, ""
    base = np.asarray(tool.points[-1], float)
    k = {"XY": 2, "XZ": 1, "YZ": 0}.get(mode[:2], 2)
    p0, d = view._ray(x, y)
    if abs(d[k]) < 1e-12:
        return None, ""
    t = (base[k] - p0[k]) / d[k]
    if t < 0:
        return None, ""
    p = p0 + t * d
    p[k] = base[k]
    return (float(p[0]), float(p[1]), float(p[2])), f"{mode[:2]} plane {'XYZ'[k]} = {base[k]:g}"


def _hit_key(h):
    """Identity of a snap candidate (kind, object, location) - for keeping an N choice."""
    return (h.kind, h.target, tuple(round(float(c), 9) for c in h.xyz))


class SelectionBox:
    """The drag box of window / crossing selection and Zoom Window, drawn inside the
    render window as a translucent filled rectangle with a border (the selection-box
    colour and opacities of Options > Graphics Colors).  A window selection (drag to
    the right) has a solid border, a crossing selection (drag to the left) a dashed
    one, like CAD programs."""

    def __init__(self, renderer: vtk.vtkRenderer):
        self.renderer = renderer
        self.points = vtk.vtkPoints()
        self.points.SetNumberOfPoints(4)
        quad = vtk.vtkCellArray()
        quad.InsertNextCell(4)
        for k in range(4):
            quad.InsertCellPoint(k)
        fill = vtk.vtkPolyData()
        fill.SetPoints(self.points)
        fill.SetPolys(quad)
        border = vtk.vtkPolyData()
        self.border_poly = border
        self.fill = vtk.vtkActor2D()
        m = vtk.vtkPolyDataMapper2D()
        m.SetInputData(fill)
        self.fill.SetMapper(m)
        self.border = vtk.vtkActor2D()
        m2 = vtk.vtkPolyDataMapper2D()
        m2.SetInputData(border)
        self.border.SetMapper(m2)
        self.border.GetProperty().SetLineWidth(1.5)
        self.visible = False

    def show(self, p0, p1, crossing: bool = False):
        x0, x1 = sorted((p0[0], p1[0]))
        y0, y1 = sorted((p0[1], p1[1]))
        for k, (x, y) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
            self.points.SetPoint(k, x, y, 0.0)
        self.points.Modified()
        op = scene.DISPLAY.get("opacity", {})
        color = scene.COLORS.get("select_box", (0.0, 0.47, 0.84))
        self.fill.GetProperty().SetColor(*color)
        self.fill.GetProperty().SetOpacity(op.get("select_box_fill", 0.18))
        self.border.GetProperty().SetColor(*color)
        self.border.GetProperty().SetOpacity(op.get("select_box_border", 0.85))
        # crossing box: dashed border (real dash geometry, stipple is ignored by OpenGL2)
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        seg = []
        for k in range(4):
            seg += [(*corners[k], 0.0), (*corners[(k + 1) % 4], 0.0)]
        if crossing:
            pts, lines = scene.dashed_segments(np.array(seg, float), 8.0)
        else:
            pts = np.array(seg, float)
            lines = vtk.vtkCellArray()
            for k in range(4):
                lines.InsertNextCell(2)
                lines.InsertCellPoint(2 * k)
                lines.InsertCellPoint(2 * k + 1)
        vp = vtk.vtkPoints()
        for p in pts:
            vp.InsertNextPoint(*p)
        self.border_poly.SetPoints(vp)
        self.border_poly.SetLines(lines)
        self.border_poly.Modified()
        if not self.visible:
            self.renderer.AddActor(self.fill)
            self.renderer.AddActor(self.border)
            self.visible = True

    def hide(self) -> bool:
        if not self.visible:
            return False
        self.renderer.RemoveActor(self.fill)
        self.renderer.RemoveActor(self.border)
        self.visible = False
        return True


@dataclass
class ViewConfig:
    """What a window shows: ``kind`` plan | 3d | xz | yz; ``story`` for plans;
    ``grid`` (grid line name) for elevations."""

    kind: str = "3d"
    story: Optional[str] = None
    grid: Optional[str] = None
    results: bool = True  # draw result overlays in this window
    display: dict = field(default_factory=dict)  # DisplayOptions of this window
    # plan at a free elevation (SAP2000 "Set 2D View" at any Z; no story): used when not None
    z: Optional[float] = None
    # elevation at a free ordinate (x for Y-Z views, y for X-Z views)
    ordinate: Optional[float] = None
    # several towers: the tower an elevation / 3D window shows (None: all); plans show
    # the tower of their story
    tower: Optional[str] = None
    # several towers: a plan also shows the other towers' stories at its level (a podium)
    same_level: bool = True
    # 3-D: View > Set Building View Limits (a box of X / Y / Z ranges, see view_limits)
    limits: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ViewConfig":
        return cls(**{k: d[k] for k in ("kind", "story", "grid", "results", "display", "z", "ordinate", "tower",
                                                  "same_level", "limits")
                     if k in d})


class ModelViewport(QtWidgets.QWidget):
    """A model window."""

    activated = QtCore.Signal(object)
    view_changed = QtCore.Signal(object)       # kind / story / grid line changed
    display_requested = QtCore.Signal(object)  # the window's "Display" button
    object_info_requested = QtCore.Signal(str, str)  # right click on an object: (kind, name)
    hinge_requested = QtCore.Signal(object, bool)  # a hinge of the results drawn: (its row, open Hinge Results)
    panel_requested = QtCore.Signal(object)  # a load panel polygon was drawn: list of xyz
    background_menu_requested = QtCore.Signal(object, int, int)  # right click on the background

    PICK_PIXELS = 8.0

    def __init__(self, document: Document, state: Optional[ViewState] = None, config: Optional[ViewConfig] = None,
                 parent=None):
        super().__init__(parent)
        self.doc = document
        self.state = state or ViewState(document)
        self.config = config or ViewConfig()
        self._scene_actors: List[vtk.vtkProp] = []
        self._scene_keys: List[str] = []
        self._overlay_actors: List[vtk.vtkProp] = []
        self._panel_actors: List[vtk.vtkProp] = []
        self._strip_actors: List[vtk.vtkProp] = []
        # parts to redo when this window is shown again ("scene", "selection",
        # "labels", "overlays"): a window that is not on screen builds nothing
        self._dirty: Set[str] = set()
        self._highlight_actors: List[vtk.vtkProp] = []
        self.highlight_story: Optional[str] = None  # story of the plan window, shaded in 3D
        self.highlight_plane = None  # (kind, value, label) of the active plan / elevation, shaded in 3D
        self.axes_frames: set = set()  # members whose local axes are shown (right-click)
        # View > Show Selected Objects Only / Make Selected Objects Invisible (per window)
        self.hidden: Tuple[Set[str], Set[str], Set[str]] = (set(), set(), set())
        self._hidden_history: list = []  # ((frames, areas, points), strips) before each change
        self.hidden_strips: Set[str] = set()  # design strips made invisible in this window
        self._preview_actors: List[vtk.vtkProp] = []
        self._press: Optional[Tuple[int, int]] = None
        self._snap_hits = []
        self._snap_index = 0  # N key cycles through the snap hits under the cursor
        self._dragging = False
        self._nav: Optional[str] = None  # "orbit" | "pan" | "zoom_window" while a navigation drag runs
        self._nav_last: Optional[Tuple[int, int]] = None
        self._nav_start: Optional[Tuple[int, int]] = None
        self._nav_moved = False
        self._right_press: Optional[Tuple[int, int]] = None
        self._active = False
        self._camera_set = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = QtWidgets.QFrame()
        self.header.setObjectName("viewHeader")
        hl = QtWidgets.QHBoxLayout(self.header)
        hl.setContentsMargins(4, 1, 4, 1)
        hl.setSpacing(4)
        self.kind_box = _ShrinkCombo()
        for key, label in VIEW_KINDS:
            self.kind_box.addItem(icon("view_" + key), label, key)
        self.where_box = _ShrinkCombo()
        # several towers: which tower the window shows (hidden with one tower)
        self.tower_box = _ShrinkCombo()
        self.tower_box.setToolTip("Tower shown in this window")
        self.tower_box.setVisible(False)
        self.level_box = _ShrinkCheck("Same level")
        self.level_box.setToolTip("Also show the other towers' stories at this elevation (a podium and the "
                                  "towers on it, worked on as one floor)")
        self.level_box.setChecked(self.config.same_level)
        self.level_box.setVisible(False)
        self.level_box.toggled.connect(self._same_level_toggled)
        # the combos shrink to a few characters in a narrow header (the full text is in the list)
        for box in (self.kind_box, self.tower_box, self.where_box):
            box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
            box.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.title = ElidedLabel("")
        self.title.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.results_box = _ShrinkCheck("Results")
        self.results_box.setChecked(self.config.results)
        fit = QtWidgets.QToolButton()
        fit.setText("Fit")
        fit.clicked.connect(self.fit)
        # the CAD drawings of this window: click = shown / hidden here, the arrow = each one
        # (shown only when the window's plan / elevation has drawings)
        self.ref_button = QtWidgets.QToolButton()
        self.ref_button.setText("Ref")
        self.ref_button.setCheckable(True)
        self.ref_button.setChecked(True)
        self.ref_button.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        self.ref_button.setToolTip("Reference drawings (DXF / PDF) in this window: click = show / hide them all "
                                   "here; the arrow = each one on its own (Only, Show / Hide All Here)")
        self._ref_button_menu = QtWidgets.QMenu(self.ref_button)
        # (the header's white text is for the header only: the list's names in the menu's own colour)
        self._ref_button_menu.setStyleSheet("QCheckBox, QLabel { color: palette(window-text); }")
        self._ref_button_menu.aboutToShow.connect(self._fill_ref_button_menu)
        self.ref_button.setMenu(self._ref_button_menu)
        self.ref_button.clicked.connect(self._ref_button_clicked)
        self.ref_button.setVisible(False)
        # 3D Cut on in this window (3-D): shown while it is; click = turn it off, the arrow = its menu
        self.limits_button = QtWidgets.QToolButton()
        self.limits_button.setText("3D Cut")
        self.limits_button.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        self._limits_menu = QtWidgets.QMenu(self.limits_button)
        self._limits_menu.aboutToShow.connect(lambda: self._fill_cut_menu(self._limits_menu, None))
        self.limits_button.setMenu(self._limits_menu)
        self.limits_button.clicked.connect(lambda: self.set_cut(False))
        self.limits_button.setVisible(False)
        # one story / grid line up or down (plans: next story above / below; elevations: the
        # next grid line) - also Page Up / Page Down in the window
        # drawn as light chips with dark arrows: they stay visible on the coloured
        # header of the active window (Qt's arrow buttons took the header colour)
        self.step_up = QtWidgets.QToolButton()
        self.step_up.setObjectName("stepButton")
        self.step_up.setText("\u25B2")
        self.step_up.clicked.connect(lambda: self.step_where(+1))
        self.step_down = QtWidgets.QToolButton()
        self.step_down.setObjectName("stepButton")
        self.step_down.setText("\u25BC")
        self.step_down.clicked.connect(lambda: self.step_where(-1))
        for b in (self.step_up, self.step_down):
            b.setCursor(QtCore.Qt.PointingHandCursor)
            b.setFixedSize(22, 20)
        hl.addWidget(self.kind_box)
        hl.addWidget(self.tower_box)
        hl.addWidget(self.where_box)
        hl.addWidget(self.level_box)
        hl.addWidget(self.step_up)
        hl.addWidget(self.step_down)
        hl.addWidget(self.title, 1)
        hl.addWidget(self.results_box)
        hl.addWidget(self.ref_button)
        hl.addWidget(self.limits_button)
        # objects made invisible in this window (View > Show Selected Objects Only / Make Invisible):
        # shown while there are any, click = Show All Objects
        self.hidden_button = QtWidgets.QToolButton()
        self.hidden_button.setText("Hidden")
        self.hidden_button.clicked.connect(lambda: self.show_all_objects())
        self.hidden_button.setVisible(False)
        hl.addWidget(self.hidden_button)
        hl.addWidget(fit)  # (display settings: the toolbar's button / View menu, one place for all windows)
        layout.addWidget(self.header)

        self.vtk_widget = _SharpVTKWidget(self)
        # anti-aliased lines and edges (multisampling); set before the first render
        self.vtk_widget.GetRenderWindow().SetMultiSamples(8)
        layout.addWidget(self.vtk_widget, 1)
        # right clicks are handled by the drawing (end a chain, run a command, the object /
        # background menus): never Qt's own context menu of the window host (the dock /
        # window arrangement list), which used to open in the middle of a draw command
        self.setContextMenuPolicy(QtCore.Qt.PreventContextMenu)
        self.vtk_widget.setContextMenuPolicy(QtCore.Qt.PreventContextMenu)
        self.renderer = vtk.vtkRenderer()
        self.renderer.AddObserver("StartEvent", lambda *_a: self._screen_dashes())
        self.renderer.GradientBackgroundOn()
        self.renderer.SetBackground(*scene.COLORS["background_bottom"])
        self.renderer.SetBackground2(*scene.COLORS["background_top"])
        # optional FXAA post-pass (STRUCTSTUDIO_FXAA=1); the window already asks for
        # multisampled anti-aliasing, and FXAA blanks the view on some software GL drivers
        try:
            if os.environ.get("STRUCTSTUDIO_FXAA", "0") == "1":
                self.renderer.UseFXAAOn()
        except AttributeError:
            pass
        self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)
        # CAD ViewCube (3D windows): click a face / edge / corner, drag to orbit
        from .viewcube import CameraAnimator, ViewCube
        self.viewcube = ViewCube(self.vtk_widget.GetRenderWindow(), self.renderer, self._viewcube_pick)
        self.camera_animator = CameraAnimator(self.renderer, self.request_render,
                                              on_start=lambda: self.begin_interaction("animate"),
                                              on_finish=lambda: self.end_interaction("animate"))
        _bg = scene.COLORS["background_top"]
        self.viewcube.apply_colors(dark=(0.2126 * _bg[0] + 0.7152 * _bg[1] + 0.0722 * _bg[2]) < 0.5)
        self._cube_press: Optional[Tuple[int, int]] = None
        self._cube_moved = False
        self.interactor = self.vtk_widget.GetRenderWindow().GetInteractor()
        self.style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(self.style)
        # observers on the *style* replace its default handling of these events
        self.style.AddObserver("LeftButtonPressEvent", self._on_left_press)
        self.style.AddObserver("LeftButtonReleaseEvent", self._on_left_release)
        self.style.AddObserver("MouseMoveEvent", self._on_mouse_move)
        self.style.AddObserver("RightButtonPressEvent", self._on_right_press)
        self.style.AddObserver("RightButtonReleaseEvent", self._on_right_release)
        self.style.AddObserver("MiddleButtonPressEvent", self._on_middle_press)
        self.style.AddObserver("MiddleButtonReleaseEvent", self._on_middle_release)
        self.style.AddObserver("MouseWheelForwardEvent", lambda o, e: self._on_wheel(+1))
        self.style.AddObserver("MouseWheelBackwardEvent", lambda o, e: self._on_wheel(-1))
        # swallow VTK's built-in keys ('e'/'q' exit, 'w' wireframe, 'r' reset, 'f' fly, ...)
        self.style.AddObserver("CharEvent", lambda o, e: None)
        self.style.AddObserver("KeyPressEvent", lambda o, e: None)
        self.interactor.AddObserver("KeyPressEvent", self._on_key, 1.0)
        self.axes = vtk.vtkAxesActor()
        self.orientation = vtk.vtkOrientationMarkerWidget()
        self.orientation.SetOrientationMarker(self.axes)
        self.orientation.SetInteractor(self.interactor)
        self.orientation.SetViewport(0.0, 0.0, 0.13, 0.18)
        self.orientation.EnabledOn()
        self.orientation.InteractiveOff()
        self.text = vtk.vtkTextActor()
        self.text.GetTextProperty().SetColor(*scene.COLORS["preview"])
        self.text.GetTextProperty().SetFontSize(14)
        self.text.SetPosition(12, 12)
        self.renderer.AddActor(self.text)
        self._style_axes_text()
        # CAD cursor tooltip: snap, length / angle, typed value
        self.tip = vtk.vtkTextActor()
        tp = self.tip.GetTextProperty()
        tp.SetFontSize(13)
        tp.SetBold(True)
        tp.SetFrame(1)
        tp.SetBackgroundOpacity(0.92)
        self.tip.SetVisibility(0)
        self.renderer.AddActor(self.tip)
        self._style_tip()
        self._typed = ""  # CAD dynamic input being typed (distance, d<angle, dx,dy)
        # CAD "From" / object snap tracking: rest the cursor on a snap point for
        # REF_HOLD_MS and it becomes the reference the next point is typed from
        self._ref = None  # (xyz, label) of the reference point
        self._hover = None  # (xyz, label) of the snap point under the resting cursor
        self._ref_timer = QtCore.QTimer(self)
        self._ref_timer.setSingleShot(True)
        self._ref_timer.timeout.connect(self._acquire_ref)
        self.state.tool_changed.connect(lambda _n: self.drop_reference())
        # the drawing preview of the window under the cursor is shown in the other model
        # windows too, and an Esc / a finished chain in one clears it in all of them
        self._mirror_actors: List[vtk.vtkProp] = []
        self._mirror_timer = QtCore.QTimer(self)
        self._mirror_timer.setSingleShot(True)
        self._mirror_timer.setInterval(30)
        self._mirror_timer.timeout.connect(self.render)
        if hasattr(self.state, "preview_shown"):
            self.state.preview_shown.connect(self._on_shared_preview)
        self.state.tool_changed.connect(lambda _n: self._on_shared_preview(None, None))
        self.state.tool_changed.connect(self._panels_for_tool)
        self.state.tool_changed.connect(self._cut_box_for_tool)
        self.state.tool_changed.connect(self._grips_for_tool)
        self._watch_header()
        self._last_cursor = None  # last snapped cursor point (typed distances follow its direction)
        self._last_xy = (0, 0)
        self._drag = None  # select tool: {"mode": "move" | "grip", ...} while dragging objects / a grip
        self._grip_actor = None
        self.vtk_widget.Initialize()
        self.vtk_widget.Start()
        self._rubber = SelectionBox(self.renderer)
        self._line_preview: Optional[vtk.vtkActor2D] = None

        self.kind_box.currentIndexChanged.connect(self._header_changed)
        self.where_box.currentIndexChanged.connect(self._header_changed)
        self.tower_box.currentIndexChanged.connect(self._tower_changed)
        self.results_box.toggled.connect(self._results_toggled)
        self.doc.on_change(self._on_doc_change)
        self.state.selection_changed.connect(self._on_selection_changed)
        if hasattr(self.state, "grid_mode_changed"):
            self.state.grid_mode_changed.connect(self._on_grid_mode)
            self.state.grid_selection_changed.connect(self._on_grid_selection)
        # this window's own result / load display (Display commands act on the active window)
        self.result_display = self.state.window_display() if hasattr(self.state, "window_display") else {}
        self.state.display_changed.connect(self._on_display_changed)
        if hasattr(self.state, "nav_changed"):
            self.state.nav_changed.connect(self._on_nav_changed)
        self._fill_header()
        self.set_active(False)
        # the scene is built when the window is first shown (showEvent -> flush): a
        # window kept in the saved layout but hidden (closed dock, a tab behind another)
        # costs nothing until it is opened (performance audit P03)
        self.invalidate("scene", "overlays")
        self.apply_camera()

    # --------------------------------------------------------- properties
    @property
    def selection(self):
        return self.state.frames

    @property
    def selected_areas(self):
        return self.state.areas

    @property
    def selected_points(self):
        return self.state.points

    @property
    def tool(self):
        return self.state.tool

    @property
    def view_name(self) -> str:
        return self.config.kind

    @property
    def current_story(self) -> Optional[str]:
        return self.config.story

    # ------------------------------------------------------------- header
    def _fill_header(self):
        m = self.doc.model
        c = self.config
        self.kind_box.blockSignals(True)
        self.kind_box.setCurrentIndex(max(0, [k for k, _ in VIEW_KINDS].index(c.kind)))
        self.kind_box.blockSignals(False)
        multi = m.multi_tower
        if c.tower is not None and c.tower not in m.towers:
            c.tower = None
        self.tower_box.blockSignals(True)
        self.tower_box.clear()
        if multi:
            if c.kind != "plan":
                self.tower_box.addItem("All Towers", None)
            for t in m.tower_names():
                self.tower_box.addItem(t, t)
            shown = self.window_tower() if c.kind == "plan" else c.tower
            i = self.tower_box.findData(shown)
            self.tower_box.setCurrentIndex(max(i, 0))
        self.tower_box.setVisible(multi)
        self.tower_box.blockSignals(False)
        self.level_box.blockSignals(True)
        self.level_box.setChecked(c.same_level)
        self.level_box.blockSignals(False)
        self.level_box.setVisible(multi and c.kind == "plan")
        self.where_box.blockSignals(True)
        self.where_box.clear()
        if c.kind == "plan":
            # several towers: the stories of the plan's tower
            levels = m.levels()[::-1] if not multi else \
                [(s.name, s.elevation) for s in m.stories_of(self.window_tower())][::-1]
            names = [n for n, _ in levels]
            for n, z in levels:
                self.where_box.addItem(n if m.grid_mode == "story" else f"{n}  (Z={z:g})", n)
            self.where_box.addItem(f"Custom Z = {c.z:g}..." if c.z is not None else "Custom Z...", CUSTOM)
            if c.z is not None:
                self.where_box.setCurrentIndex(self.where_box.count() - 1)
            else:
                if c.story not in names:
                    c.story = names[0] if names else None
                if c.story:
                    self.where_box.setCurrentIndex(names.index(c.story))
        elif c.kind in ("xz", "yz"):
            lines = self._elevation_lines()
            self.where_box.addItems([f"{n}  ({lab})" for n, lab, _ in lines])
            names = [n for n, _, _ in lines]
            axis = "Y" if c.kind == "xz" else "X"
            self.where_box.addItem(f"Custom {axis} = {c.ordinate:g}..." if c.ordinate is not None
                                   else f"Custom {axis}...", CUSTOM)
            if c.ordinate is not None:
                self.where_box.setCurrentIndex(self.where_box.count() - 1)
            else:
                if c.grid not in names:
                    c.grid = names[0] if names else None
                if c.grid:
                    self.where_box.setCurrentIndex(names.index(c.grid))
        self.where_box.setVisible(c.kind != "3d")
        self.where_box.blockSignals(False)
        self._sync_limits_button()
        self._sync_cut_editor()
        self._sync_hidden_button()
        for b in (self.step_up, self.step_down):
            b.setVisible(c.kind != "3d")
        if c.kind == "plan":
            self.step_up.setToolTip("Story above (Page Up)")
            self.step_down.setToolTip("Story below (Page Down)")
        else:
            self.step_up.setToolTip("Next grid line (Page Up)")
            self.step_down.setToolTip("Previous grid line (Page Down)")
        self._update_title()

    def step_where(self, direction: int) -> bool:
        """Go to the story above (+1) / below (-1) in a plan, or to the next / previous
        grid line in an elevation; past the last one it wraps round to the first."""
        c = self.config
        if c.kind == "3d":
            return False
        n = sum(1 for i in range(self.where_box.count()) if self.where_box.itemData(i) != CUSTOM)
        i = self.where_box.currentIndex()
        if self.where_box.itemData(i) == CUSTOM or i < 0:
            i = 0 if (c.kind == "plan") == (direction > 0) else n - 1
        else:
            # plans list the levels top down; elevations the lines in increasing order
            i += -direction if c.kind == "plan" else direction
        if n <= 0:
            return False
        # past the top / last line: round to the first again (and back the other way)
        self.where_box.setCurrentIndex(i % n)
        return True

    def _elevation_lines(self) -> List[Tuple[str, str, float]]:
        """(grid name, label, ordinate) of the grid lines defining this kind of elevation.
        X-Z elevations lie on Y-direction lines (constant y); Y-Z on X-direction lines."""
        from ..model.grids import global_ordinate
        m = self.doc.model
        d = {"xz": "Y", "yz": "X"}.get(self.config.kind)
        if d is None:
            return []
        gm = m.view(self.tower_filter())  # several towers: the lines of the window's tower
        out = []
        lines = [(g, global_ordinate(gm, g)) for g in gm.grid_lines if g.direction == d]
        lines = [(g, v) for g, v in lines if v is not None]  # (Cartesian systems along the axes)
        count = {}
        for g, _ in lines:
            count[g.name] = count.get(g.name, 0) + 1
        for g, v in lines:
            # a name used by two systems (two towers' "A"): told apart by the system
            name = g.name if count[g.name] == 1 else f"{g.name} [{g.system}]"
            out.append((name, f"{d}={v:g}", v))
        return out

    def _update_title(self):
        c = self.config
        m = self.doc.model
        sap = m.grid_mode == "xyz"
        if c.kind == "plan":
            pl = self.plane()
            z = pl.value
            where = pl.story or ("custom" if c.z is not None else "-")
            if m.multi_tower:
                others = [s for s in m.same_level_stories(pl.story) if s != pl.story] \
                    if (pl.story and c.same_level) else []
                where = f"{self.window_tower()} / {where}" + (f" (+ {', '.join(others)})" if others else "")
            self.title.setText((f"X-Y Plane @ Z = {z:g}  ({where})" if sap
                                else f"Plan View - {where} - Z = {z:g}")
                               + ("   \u25a0 GRID MODE" if getattr(self.state, "grid_mode", False) else ""))
            self.title.setStyleSheet("color: white; background: #d35400; font-weight: bold; padding: 0 4px;"
                                     if getattr(self.state, "grid_mode", False) else "")
        elif c.kind in ("xz", "yz"):
            pl = self.plane()
            axis = "Y" if c.kind == "xz" else "X"
            where = c.grid or ("custom" if c.ordinate is not None else "-")
            if m.multi_tower:
                where = f"{c.tower or 'All Towers'} / {where}"
            self.title.setText(f"{c.kind.upper()[0]}-Z Plane @ {axis} = {pl.value:g}  ({where})" if sap
                               else f"Elevation View - {where} @ {axis} = {pl.value:g}")
        else:
            self.title.setText("3-D View" + (f" - {c.tower or 'All Towers'}" if m.multi_tower else ""))

    def window_tower(self) -> Optional[str]:
        """Several towers: the tower this window shows - a plan's story's tower, else the
        window's tower (None: all towers, or one tower)."""
        m = self.doc.model
        if not m.multi_tower:
            return None
        c = self.config
        if c.kind == "plan":
            if c.story in m.stories:
                return m.tower_of_story(c.story)
            return c.tower if c.tower in m.towers else m.default_tower()
        return c.tower if c.tower in m.towers else None

    def grid_line_under(self, x: int, y: int) -> Optional[Tuple[str, str]]:
        """(system, name) of the grid line under display (x, y) - plan windows only."""
        if self.config.kind != "plan":
            return None
        xyz = self._plane_point(x, y)
        if xyz is None:
            return None
        from .grid_tools import line_at
        return line_at(self.doc.model, (xyz[0], xyz[1]), self._world_tolerance(),
                       story=self.config.story, tower=self.window_tower(),
                       own_only=bool(getattr(self.state, "grid_mode", False)))

    def grid_bubble_under(self, x: int, y: int) -> Optional[Tuple[str, str]]:
        """(system, name) of the grid line whose bubble is under display (x, y) (plan)."""
        if self.config.kind != "plan" or not (self.display_options.grid_bubbles and self.display_options.grid_lines):
            return None
        xyz = self._plane_point(x, y)
        if xyz is None:
            return None
        from .grid_tools import bubble_at

        def size(gm):
            r = scene._bubble_radius(gm)
            return r, r * (1.0 + 0.6 * scene.gsize("bubble_gap"))
        return bubble_at(self.doc.model, (xyz[0], xyz[1]), size, story=self.config.story,
                         tower=self.window_tower(), own_only=bool(getattr(self.state, "grid_mode", False)))

    def tower_filter(self) -> Optional[str]:
        """The tower whose objects an elevation / 3D window shows (None: all)."""
        return None if self.config.kind == "plan" else self.window_tower()

    def _same_level_toggled(self, on: bool):
        self.config.same_level = bool(on)
        self._update_title()
        self.state.tool.cancel()
        self.invalidate("scene", "overlays")
        self.view_changed.emit(self)

    def _plan_same_level(self) -> bool:
        return bool(getattr(self.config, "same_level", True))

    def _tower_changed(self, *_):
        m = self.doc.model
        c = self.config
        t = self.tower_box.currentData()
        if c.kind == "plan":
            # the story of the new tower nearest in elevation to the one shown
            if t is not None and t != self.window_tower():
                z = m.stories[c.story].elevation if c.story in m.stories else 0.0
                ss = m.stories_of(t)
                ss = ss[1:] if len(ss) > 1 else ss  # (a story above the tower's base)
                if ss:
                    c.story = min(ss, key=lambda st: abs(st.elevation - z)).name
                    c.z = None
            c.tower = t
        else:
            c.tower = t
            if c.kind in ("xz", "yz") and c.grid is not None and c.grid not in [n for n, _, _ in self._elevation_lines()]:
                c.grid = None
        self._fill_header()
        self.state.tool.cancel()
        self.invalidate("scene", "overlays")
        self.apply_camera()
        self.activate()
        self.view_changed.emit(self)

    def _header_changed(self, *_):
        kind = self.kind_box.currentData()
        c = self.config
        changed_kind = kind != c.kind
        c.kind = kind
        if not changed_kind:
            data = self.where_box.currentData()
            if data == CUSTOM:
                if not self._ask_custom_coordinate():
                    self._fill_header()
                    return
            elif kind == "plan":
                c.story = data or self.where_box.currentText() or None
                c.z = None
            elif kind in ("xz", "yz"):
                lines = self._elevation_lines()
                i = self.where_box.currentIndex()
                c.grid = lines[i][0] if 0 <= i < len(lines) else None
                c.ordinate = None
        self._fill_header()
        self.state.tool.cancel()
        self.invalidate("scene", "overlays")
        self.apply_camera()
        self.activate()
        self.view_changed.emit(self)

    def _ask_custom_coordinate(self) -> bool:
        """SAP2000 "Set 2D View": a plan at any Z, an elevation at any X / Y."""
        c = self.config
        if c.kind == "plan":
            cur = c.z if c.z is not None else self.plane().value
            label = "Plan view at Z ="
        else:
            cur = c.ordinate if c.ordinate is not None else self.plane().value
            label = ("Elevation at Y =" if c.kind == "xz" else "Elevation at X =")
        v, ok = QtWidgets.QInputDialog.getDouble(self, "Set 2D View", label, float(cur), -1e9, 1e9, 4)
        if not ok:
            return False
        self.set_custom_coordinate(v)
        return True

    def set_custom_coordinate(self, value: float):
        c = self.config
        if c.kind == "plan":
            c.z = float(value)
            st = self.doc.model.story_at(c.z, max(self.doc.model.options.merge_tolerance, 1e-6),
                                         tower=self.window_tower())
            c.story = st.name if st else None
            if st is not None:
                c.z = None  # on a level: the ordinary story plan
        elif c.kind in ("xz", "yz"):
            c.ordinate = float(value)
            c.grid = None

    def _results_toggled(self, on: bool):
        self.config.results = on
        self.update_overlays()

    def set_config(self, config: ViewConfig):
        self.config = config
        self.results_box.blockSignals(True)
        self.results_box.setChecked(config.results)
        self.results_box.blockSignals(False)
        self._fill_header()
        self.invalidate("scene", "overlays")
        self.apply_camera()
        self.view_changed.emit(self)

    # ------------------------------------------------------------ display
    @property
    def display_options(self) -> DisplayOptions:
        return DisplayOptions.from_dict(self.config.display)

    # options whose change only touches the text labels / also the results drawn
    LABEL_OPTIONS = frozenset({"frame_labels", "joint_labels", "area_labels", "section_names", "rebar_sets",
                               "rebar_none"})
    OVERLAY_OPTIONS = frozenset({"extrude", "releases", "analysis_mesh"})

    def set_display_options(self, options: DisplayOptions):
        old = DisplayOptions.from_dict(self.config.display).to_dict()  # same keys on both sides
        new = options.to_dict()
        self.config.display = new
        changed = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
        if not changed:
            return
        if changed <= self.LABEL_OPTIONS:
            self.invalidate("labels")  # labels only: the objects and results stay
            return
        parts = ["scene"]
        if changed & self.OVERLAY_OPTIONS:
            parts.append("overlays")
        self.invalidate(*parts)

    def set_highlight_story(self, story: Optional[str]):
        """3D windows: shade the plane of ``story`` (the story of the plan window)."""
        m = self.doc.model
        spec = ("plan", m.stories[story].elevation, story) if story and story in m.stories else None
        self.set_highlight_plane(spec)

    def set_highlight_plane(self, spec):
        """3D windows: shade the plane ``spec`` = (kind, value, label) - the plan or
        elevation the active window shows; None for none."""
        if spec == self.highlight_plane and (self._highlight_actors or spec is None):
            return
        self.highlight_plane = spec
        self.highlight_story = spec[2] if spec and spec[0] == "plan" else None
        self._draw_highlight()
        self.render()

    def _draw_highlight(self):
        for a in self._highlight_actors:
            self.renderer.RemoveActor(a)
        self._highlight_actors = []
        if self.config.kind == "3d" and self.display_options.story_plane and self.highlight_plane:
            kind, value, label = self.highlight_plane
            self._highlight_actors = scene.build_view_plane(self.doc.model, kind, value, label)
            for a in self._highlight_actors:
                self.renderer.AddActor(a)

    def set_view(self, kind: str, story: Optional[str] = None, grid: Optional[str] = None,
                 z: Optional[float] = None, ordinate: Optional[float] = None):
        self.config.kind = kind
        if story:
            self.config.story = story
            self.config.z = None
        if grid:
            self.config.grid = grid
            self.config.ordinate = None
        if z is not None:
            self.set_custom_coordinate(z)
        if ordinate is not None and kind in ("xz", "yz"):
            self.config.ordinate = float(ordinate)
            self.config.grid = None
        self._fill_header()
        self.invalidate("scene", "overlays")
        self.apply_camera()
        self.view_changed.emit(self)

    def set_story(self, story: Optional[str]):
        self.config.story = story
        self._fill_header()
        self.invalidate("scene", "overlays")
        if self.config.kind == "plan":
            self.apply_camera()
        self.view_changed.emit(self)

    # ------------------------------------------------------------- resize / show
    def resizeEvent(self, ev):
        """Draw the picture again whenever the window's size changes (main window
        maximised / restored, a divider dragged, a window added or closed).  The native
        VTK window does not always get a paint event then - it stayed black until clicked."""
        super().resizeEvent(ev)
        t = getattr(self, "_redraw_timer", None)
        if t is None:
            t = self._redraw_timer = QtCore.QTimer(self)
            t.setSingleShot(True)
            t.setInterval(40)
            t.timeout.connect(self._redraw_after_resize)
        t.start()

    def _redraw_after_resize(self):
        if not self.isVisible():
            return
        if getattr(self, "_fit_on_show", False):  # first time shown at its real size: fit the model
            self._fit_on_show = False
            self.fit()
            return
        self.render()

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._dirty:
            self.flush()
        if not getattr(self, "_shown_once", False):
            # a new window was made at a provisional size: fit the model once it has its real size
            self._shown_once = True
            self._fit_on_show = True
        t = getattr(self, "_redraw_timer", None)
        if t is None:
            self.resizeEvent(QtGui.QResizeEvent(self.size(), self.size()))
        else:
            t.start()

    # ------------------------------------------------------------- active
    def set_active(self, on: bool):
        self._active = on
        if on:  # (the reference tools work on what this window shows)
            self.state.references_hidden_here = bool(self.references_hidden)
        ui = theme.active().ui()
        color = ui["accent"] if on else ui["header_off"]
        fg = ui["accent_text"] if on else ui["header_off_text"]
        self.header.setStyleSheet(
            f"#viewHeader {{ background: {color}; }} QLabel, QCheckBox {{ color: {fg}; }}"
            "QToolButton#stepButton { background: #f7f9fb; color: #1f2a36; border: 1px solid #8a96a3;"
            " border-radius: 3px; font-size: 9pt; font-weight: 700; padding: 0px; }"
            "QToolButton#stepButton:hover { background: #ffffff; border-color: #33475b; }"
            "QToolButton#stepButton:pressed { background: #d8e2ec; }"
            "QToolButton#stepButton:disabled { color: #a9b2bb; background: #e9edf1; }")

    def apply_theme(self):
        """Re-read the active colours (theme switch / colour edit) and redraw."""
        self.renderer.SetBackground(*scene.COLORS["background_bottom"])
        self.renderer.SetBackground2(*scene.COLORS["background_top"])
        bg = scene.COLORS["background_top"]
        self.viewcube.apply_colors(dark=(0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]) < 0.5)
        self._style_tip()
        self._style_axes_text()
        for i in range(self.kind_box.count()):
            self.kind_box.setItemIcon(i, icon("view_" + self.kind_box.itemData(i)))
        self.set_active(self._active)
        self._clear_preview()
        self.invalidate("scene", "overlays")

    def _style_axes_text(self):
        """The X / Y / Z of the axes triad (bottom left) and the message line next to
        it: dark text on a light background, light on a dark one (VTK draws white)."""
        bg = scene.COLORS["background_top"]
        dark = (0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]) < 0.5
        fg = (0.95, 0.96, 0.98) if dark else (0.10, 0.12, 0.16)
        # X red, Y green, Z blue like the arrows (a shade that reads on the background)
        axis_rgb = ((1.0, 0.35, 0.35), (0.40, 0.90, 0.45), (0.45, 0.65, 1.0)) if dark else \
            ((0.80, 0.08, 0.08), (0.05, 0.55, 0.12), (0.10, 0.25, 0.85))
        for cap, rgb in zip((self.axes.GetXAxisCaptionActor2D(), self.axes.GetYAxisCaptionActor2D(),
                             self.axes.GetZAxisCaptionActor2D()), axis_rgb):
            tp = cap.GetCaptionTextProperty()
            tp.SetColor(*rgb)
            tp.SetShadow(False)
            tp.SetBold(True)
            tp.SetItalic(False)
        tp = self.text.GetTextProperty()
        tp.SetColor(*fg)  # the guide line: the theme's text colour (pink was hard to read)
        tp.SetBold(True)
        tp.SetBackgroundColor(*((0.24, 0.23, 0.13) if dark else (1.0, 0.96, 0.76)))
        tp.SetBackgroundOpacity(0.92)

    def _style_tip(self):
        tp = self.tip.GetTextProperty()
        bg = scene.COLORS["background_top"]
        dark = (0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]) < 0.5
        tp.SetColor(*((0.95, 0.96, 0.98) if dark else (0.10, 0.12, 0.16)))
        tp.SetBackgroundColor(*((0.20, 0.22, 0.26) if dark else (1.0, 1.0, 0.94)))
        tp.SetFrameColor(*scene.COLORS["snap"])

    def _watch_header(self):
        """A click anywhere on the window's header (its bar or the controls on it) makes
        the window the active one, like a click in the drawing."""
        self.header.installEventFilter(self)
        for w in self.header.findChildren(QtWidgets.QWidget):
            w.installEventFilter(self)

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt name)
        if ev.type() == QtCore.QEvent.MouseButtonPress and not getattr(self, "_active", False):
            try:
                self.activate(focus=obj is self.header)
            except RuntimeError:
                pass
        return False

    def activate(self, focus: bool = True):
        # several towers: what is drawn in this window goes to its tower
        self.doc.active_tower = self.window_tower()
        self.activated.emit(self)
        if focus and not self.vtk_widget.hasFocus():
            self.vtk_widget.setFocus(QtCore.Qt.MouseFocusReason)  # Esc / Enter / typed lengths come here

    # ------------------------------------------------------------- planes
    def plane(self) -> Plane:
        c = self.config
        m = self.doc.model
        if c.kind == "plan":
            if c.z is not None:  # free plan: a story only when a level sits exactly there
                st = m.story_at(c.z, max(m.options.merge_tolerance, 1e-6), tower=self.window_tower())
                return Plane("plan", float(c.z), st.name if st else None)
            z = m.stories[c.story].elevation if c.story in m.stories else 0.0
            return Plane("plan", z, c.story)
        if c.kind in ("xz", "yz"):
            if c.ordinate is not None:
                return Plane(c.kind, float(c.ordinate))
            for name, _, ordinate in self._elevation_lines():
                if name == c.grid:
                    return Plane(c.kind, ordinate)
            return Plane(c.kind, 0.0)
        cam = self.renderer.GetActiveCamera()
        to_eye = tuple(float(v) for v in np.subtract(cam.GetPosition(), cam.GetFocalPoint()))
        return Plane("3d", 0.0, normal=to_eye)

    def _scene_plane(self):
        """Scene filter plane: ("x", x0) = plane x = x0 (Y-Z view); ("y", y0) for X-Z views."""
        p = self.plane()
        if p.kind == "xz":
            return ("y", p.value)
        if p.kind == "yz":
            return ("x", p.value)
        if p.kind == "plan" and p.story is None:  # free plan at a custom Z
            return ("z", p.value)
        return None

    def visible(self):
        """What this window shows (and so what a click, a window or Select All can take):
        its plan / elevation, minus objects made invisible or cut away and the types of
        object switched off in its Display Options (a beam not drawn was clicked and
        deleted)."""
        base = scene.make_visibility(self.doc.model, self.config.story if self.config.kind == "plan" else None,
                                     self._scene_plane(), tower=self.tower_filter(),
                                     same_level=self._plan_same_level())
        hf, ha, _ = self.hidden_now()
        o = self.display_options
        ft = hasattr(o, "shows_frame_type") and not all(o.shows_frame_type(t) for t in
                                                         ("Beam", "Column", "Brace", "Null", "Rigid"))
        at = hasattr(o, "shows_area_type") and not all(o.shows_area_type(t) for t in
                                                        ("Floor", "Wall", "Ramp", "Opening", "Null"))
        if not (hf or ha or ft or at):
            return base

        def vis(obj):
            if not base(obj):
                return False
            if hasattr(obj, "point_i"):
                return obj.name not in hf and (not ft or o.shows_frame_type(obj.type))
            return obj.name not in ha and (not at or o.shows_area_type(obj.type))
        return vis

    def pickable_panels(self) -> list:
        """The drawn load panels a click can take here: shown (Display Options > Load panels,
        a panel command, or selected) and in this window's plan / elevation (a panel of the
        story above was taken through the plan of the story below)."""
        m = self.doc.model
        panels = [pl for pl in getattr(m, "panel_loads", {}).values() if not pl.area and len(pl.points) >= 3]
        if not panels:
            return []
        tool = self.state.tool
        panel_cmd = tool.name == "panel_load" or "panel" in tuple(getattr(tool, "picks", ()) or ())
        selected = set(getattr(self.state, "panels", None) or ())
        if not (bool(self.display_options.load_panels) or panel_cmd):
            panels = [pl for pl in panels if pl.name in selected]
        if self.config.kind in ("plan", "xz", "yz"):
            pl_ = self.plane()
            tol = max(m.options.merge_tolerance, 1e-6)
            panels = [p for p in panels if all(pl_.contains(q, tol) for q in p.points)]
        return panels

    # ------------------------------------------------- building view limits (3-D)
    @property
    def view_limits(self):
        """The limits this window shows the building within (3-D windows; None: all)."""
        from .view_limits import ViewLimits
        if self.config.kind != "3d":
            return None
        return ViewLimits.from_dict(getattr(self.config, "limits", None))

    def hidden_now(self):
        """(frames, areas, points) not drawn: those made invisible and those the view
        limits leave out."""
        lim = self.view_limits
        if lim is None or not lim.active():
            return self.hidden
        # asked at every pick and snap under the cursor: worked out again only when the model,
        # the limits or what was made invisible changed
        solid = bool(getattr(self.state, "extruded", False))  # (the solids: kept where they reach in)
        key = (getattr(self, "_doc_serial", 0), self.doc.model, repr(self.config.limits) + str(solid), self.hidden)
        c = getattr(self, "_hidden_now_cache", None)
        if c is not None and c[0][0] == key[0] and c[0][1] is key[1] and c[0][2] == key[2] and c[0][3] is key[3]:
            return c[1]
        from .view_limits import hidden_sets
        lf, la, lp = hidden_sets(self.doc.model, lim, solid)
        hf, ha, hp = self.hidden
        out = (hf | lf, ha | la, hp | lp)
        self._hidden_now_cache = (key, out)
        return out

    def set_view_limits(self, limits) -> None:
        """New limits (a ViewLimits, or None: the whole building) - this window only."""
        # (on with nothing cut yet: kept - the 3D Cut is on, its box round all the building)
        self.config.limits = limits.to_dict() if limits is not None and (limits.any() or limits.on) else None
        self._sync_limits_button()
        if getattr(self, "_cut_box", None) is not None and self._cut_box.active:
            self._cut_box.redraw()
        self.invalidate("scene", "overlays")
        self.request_render()
        self.view_changed.emit(self)

    @property
    def cut_box(self):
        cb = getattr(self, "_cut_box", None)
        if cb is None:
            from .cut_box import CutBoxEditor
            cb = self._cut_box = CutBoxEditor(self)
        return cb

    def cut_on(self) -> bool:
        """3D Cut on in this window (a 3-D window; its box may yet cut nothing)."""
        lim = self.view_limits
        return lim is not None and lim.on

    def set_cut(self, on: bool) -> None:
        """3D Cut on / off in this window.  Off: nothing cut, all seen (the box kept for the
        next time); on: the box it had (round all the building at first) cuts, its handles shown."""
        on = bool(on) and self.config.kind == "3d"
        lim = self.view_limits
        if on:
            from .view_limits import ViewLimits
            lim = lim or ViewLimits()
            lim.on = True
            self.set_view_limits(lim)
            self.cut_box.handles = True
            self.cut_box.start()
            self.cut_box.redraw()
            self.state.status.emit("3D Cut: drag a handle (it holds to grid lines and levels; Shift: free) - "
                                   "right click on a handle: Reset Box and more - Esc: hide the handles")
        else:
            if getattr(self, "_cut_box", None) is not None:
                self._cut_box.stop()
            if lim is not None and lim.on:
                lim.on = False
                self.set_view_limits(lim)
        self.sync_cut_action()
        self.request_render()

    # (the earlier name: scripts, tests)
    set_cut_box = set_cut

    def _sync_cut_editor(self) -> None:
        """The box drawn while this window cuts (a 3-D view, 3D Cut on); gone otherwise
        (a plan / elevation: the cut is kept and back with 3-D)."""
        if not hasattr(self, "vtk_widget"):
            return
        want = self.config.kind == "3d" and self.cut_on()
        cb = getattr(self, "_cut_box", None)
        if want and (cb is None or not cb.active):
            self.cut_box.start()
        elif not want and cb is not None and cb.active:
            cb.stop()
        self.sync_cut_action()

    def sync_cut_action(self) -> None:
        """The toolbar's 3D Cut Box button: pressed while the active window cuts."""
        win = self.window()
        act = getattr(win, "act_cutbox", None)
        views = getattr(win, "views", None)
        if act is None or (views is not None and getattr(views, "active", self) is not self):
            return
        on = self.cut_on()
        if act.isChecked() != on:
            act.blockSignals(True)
            act.setChecked(on)
            act.blockSignals(False)

    def _cut_box_for_tool(self, _name=None) -> None:
        """Another command (drawing, editing) running: the box not drawn (the cut stays)."""
        cb = getattr(self, "_cut_box", None)
        if cb is not None and cb.active:
            cb.hot = None
            cb.redraw()
            self.request_render()

    def cut_box_menu(self, x: int, y: int) -> None:
        menu = self.make_cut_box_menu(x, y)
        h = self.vtk_widget.height()
        dpr = view_dpr(self)
        menu.exec(self.vtk_widget.mapToGlobal(QtCore.QPoint(int(x / dpr), int(h - y / dpr))))

    def make_cut_box_menu(self, x: int, y: int):
        """The 3D Cut's right-click menu on a handle (that face: back to the building)."""
        menu = QtWidgets.QMenu(self)
        self._fill_cut_menu(menu, self.cut_box.handle_at(x, y))
        return menu

    def _fill_cut_menu(self, menu, face) -> None:
        """Reset Box, (this face back), Set by Numbers, Cut Away / Whole Members, Hide /
        Show Handles, Turn 3D Cut Off - the handle's right-click menu and the window's
        3D Cut button."""
        from .cut_box import FACES
        menu.clear()
        lim = self.view_limits
        menu.addAction("Reset Box (all the building)", lambda: self.cut_box.reset_box())
        if face is not None:
            ax, side = FACES[face]
            menu.addAction(f"This Face Back to the Building ({'XYZ'[ax]} {'low' if side == 0 else 'high'})",
                           lambda: self.cut_box.reset_face(face))
        menu.addAction("Set by Numbers...", lambda: self._limits_dialog())
        menu.addSeparator()
        way = menu.addAction("Cut Away at the Faces")
        way.setCheckable(True)
        way.setChecked(lim is None or lim.cut)
        whole = menu.addAction("Whole Members Only")
        whole.setCheckable(True)
        whole.setChecked(lim is not None and not lim.cut)

        def set_cut(cut):
            cur = self.view_limits
            if cur is not None:
                cur.cut = cut
                self.set_view_limits(cur)
        way.triggered.connect(lambda: set_cut(True))
        whole.triggered.connect(lambda: set_cut(False))
        menu.addSeparator()
        shown = getattr(self, "_cut_box", None) is not None and self._cut_box.handles
        menu.addAction("Hide Handles" if shown else "Show Handles", lambda: self.cut_box.set_handles(not shown))
        menu.addAction("Turn 3D Cut Off", lambda: self.set_cut(False))

    def _limits_dialog(self) -> None:
        win = self.window()
        self.activate()
        if hasattr(win, "view_limits"):
            win.view_limits(self)

    def _sync_limits_button(self) -> None:
        b = getattr(self, "limits_button", None)
        if b is None:
            return
        lim = self.view_limits
        on = lim is not None and lim.on
        b.setVisible(on)
        if on:
            unit, k = self._length_unit()
            what = lim.text(k, unit) if lim.any() else "nothing cut yet (the box round all the building)"
            b.setToolTip(f"3D Cut on in this window: {what} - click: turn it off (all seen, the box kept); "
                         "the arrow: Reset Box, Set by Numbers, Hide / Show Handles ...")

    def _apply_clipping(self) -> None:
        """Cut away: the box's planes on every object drawn (a 3-D window with limits)."""
        from .view_limits import clipping_planes
        lim = self.view_limits
        if lim is not None and getattr(self, "_cut_dragging", False) and not lim.cut:
            lim.cut = True  # (a face being dragged: drawn cut by the planes, the members left out at the end)
        key = repr((getattr(self.config, "limits", None), getattr(self, "_cut_dragging", False))) \
            if lim is not None else None
        if key is not None and key == getattr(self, "_clip_key", None):
            planes = getattr(self, "_clip_planes", None)
        else:
            planes = clipping_planes(lim) if lim is not None else None
            self._clip_key, self._clip_planes = key, planes
        if planes is None and not getattr(self, "_clipping", False):
            return
        acts = self.renderer.GetActors()
        acts.InitTraversal()
        for _ in range(acts.GetNumberOfItems()):
            a = acts.GetNextActor()
            mp = a.GetMapper() if a is not None else None
            if mp is None or not hasattr(mp, "SetClippingPlanes"):
                continue
            if planes is None:
                mp.RemoveAllClippingPlanes()
            elif mp.GetClippingPlanes() is not planes:
                mp.SetClippingPlanes(planes)
        self._clipping = planes is not None
        self._sync_cut_faces(lim if planes is not None else None, key, planes)
        self._sync_cut_labels(key if planes is not None else None)

    def _sync_cut_labels(self, key) -> None:
        """Cut away: the text labels (2-D text at points of the model: names, values, levels)
        of points outside the box are not shown - the planes cut the drawing only.  The
        labels a drawing had are kept, and shown again when the cut changes or goes."""
        held = getattr(self, "_cut_labels", None)
        if held is None:
            held = self._cut_labels = {}
        if key is None and not held:
            return
        if getattr(self, "_cut_dragging", False):  # (a face being dragged: when it is let go)
            return
        clip = self._cut_clip() if key is not None else None
        live = {}
        props = self.renderer.GetViewProps()
        props.InitTraversal()
        for _ in range(props.GetNumberOfItems()):
            a = props.GetNextProp()
            if isinstance(a, vtk.vtkActor2D) and isinstance(a.GetMapper(), vtk.vtkLabelPlacementMapper):
                live[id(a)] = a
        for k in [k for k in held if k not in live]:
            del held[k]
        for k, a in live.items():
            hier = a.GetMapper().GetInputAlgorithm(0, 0)
            cur = hier.GetInputDataObject(0, 0) if hier is not None else None
            if cur is None or not hasattr(cur, "GetPoints"):
                continue
            h = held.get(k)
            if h is not None and (h[0] is not a or cur is not h[2]):
                h = None  # (another drawing at this address / its labels given anew: from what it has now)
            src = h[1] if h is not None else cur
            if clip is None:
                if h is not None:
                    hier.SetInputData(src)
                    del held[k]
                continue
            stamp = (key, src.GetMTime())
            if h is not None and h[3] == stamp:
                continue
            out = self._labels_inside(src, clip)
            hier.SetInputData(out)
            held[k] = (a, src, out, stamp)

    @staticmethod
    def _labels_inside(src, clip):
        """A copy of label points ``src`` (vtkPolyData with its text / priority arrays) with
        the points inside the cut box only."""
        n = src.GetNumberOfPoints()
        keep = [i for i in range(n) if clip.inside(src.GetPoint(i))]
        out = vtk.vtkPolyData()
        pts = vtk.vtkPoints()
        for i in keep:
            pts.InsertNextPoint(src.GetPoint(i))
        out.SetPoints(pts)
        pd = src.GetPointData()
        for j in range(pd.GetNumberOfArrays()):
            arr = pd.GetAbstractArray(j)
            if arr is None or arr.GetNumberOfTuples() != n:
                continue
            new = arr.NewInstance()
            new.SetName(arr.GetName())
            new.SetNumberOfComponents(arr.GetNumberOfComponents())
            for i in keep:
                new.InsertNextTuple(i, arr)
            out.GetPointData().AddArray(new)
        return out

    def _sync_cut_faces(self, lim, key, planes) -> None:
        """Cut away: the faces where the limits cut the solids (extruded members, slabs,
        walls) filled - solid, not hollow shells - with their outlines.  Kept per solid
        drawing until it or the limits change."""
        from .view_limits import cut_faces, plane_list
        caps = getattr(self, "_caps", None)
        if caps is None:
            caps = self._caps = {}
        live = {}
        if planes is not None:
            acts = self.renderer.GetActors()
            acts.InitTraversal()
            for _ in range(acts.GetNumberOfItems()):
                a = acts.GetNextActor()
                if a is not None and getattr(a, "_cut_solid", False):
                    live[id(a)] = a
        stale = [k for k, c in caps.items() if k not in live or c[3] is not live[k].GetMapper().GetInput()
                 or c[0] != (key, c[3].GetMTime())]
        for k in stale:
            for extra in caps.pop(k)[1:3]:
                if extra is not None:
                    self.renderer.RemoveActor(extra)
        if not live or getattr(self, "_cut_dragging", False):  # (the cut faces: when the face is let go)
            return
        pl = plane_list(lim)
        b = self.renderer.ComputeVisiblePropBounds()
        size = max(b[1] - b[0], b[3] - b[2], b[5] - b[4], 1e-6) if b[0] <= b[1] else 1.0
        for k, a in live.items():
            src = a.GetMapper().GetInput()
            if k in caps or src is None:
                if k in caps:  # (shown with the solid)
                    for extra in caps[k][1:3]:
                        if extra is not None:
                            extra.SetVisibility(a.GetVisibility())
                continue
            polys, lines = cut_faces(src, pl, 1e-5 * size)
            face = edge = None
            if polys is not None:
                face = vtk.vtkActor()
                m = vtk.vtkPolyDataMapper()
                m.SetInputData(polys)
                m.ScalarVisibilityOff()
                m.SetClippingPlanes(planes)
                face.SetMapper(m)
                pr = face.GetProperty()
                c = a.GetProperty().GetColor()
                pr.SetColor(*(0.8 * v for v in c))  # (a cut face: a little darker than the sides)
                pr.SetOpacity(a.GetProperty().GetOpacity())
                pr.SetAmbient(0.45)
                pr.SetDiffuse(0.6)
                face.PickableOff()
                self.renderer.AddActor(face)
            if lines is not None:
                edge = vtk.vtkActor()
                m = vtk.vtkPolyDataMapper()
                m.SetInputData(lines)
                m.ScalarVisibilityOff()
                m.SetClippingPlanes(planes)
                edge.SetMapper(m)
                edge.GetProperty().SetColor(0.15, 0.15, 0.15)
                edge.GetProperty().LightingOff()
                edge.PickableOff()
                self.renderer.AddActor(edge)
            for extra in (face, edge):
                if extra is not None:
                    extra._cut_face = True
                    extra.SetVisibility(a.GetVisibility())
            caps[k] = ((key, src.GetMTime()), face, edge, src)

    # ------------------------------------------------- object visibility (View menu)
    def _set_hidden(self, frames, areas, points, strips=None):
        self._hidden_history.append((tuple(set(x) for x in self.hidden), set(self.hidden_strips)))
        self.hidden = (set(frames), set(areas), set(points))
        if strips is not None:
            self.hidden_strips = set(strips)
        self._sync_hidden_button()
        self.invalidate("scene", "overlays")
        if hasattr(self, "_build_strips"):
            self._build_strips()

    def _any_hidden(self) -> bool:
        return any(self.hidden) or bool(self.hidden_strips)

    def hidden_count(self) -> int:
        """Members (frames, shells - joints when only joints) and design strips made
        invisible in this window."""
        m = self.doc.model
        hf, ha, hp = self.hidden
        n = len(hf & set(m.frames)) + len(ha & set(m.areas)) + \
            len(self.hidden_strips & set(getattr(m, "design_strips", {})))
        return n or len(hp & set(m.points))

    def _sync_hidden_button(self) -> None:
        b = getattr(self, "hidden_button", None)
        if b is None:
            return
        n = self.hidden_count() if self._any_hidden() else 0
        b.setVisible(n > 0)
        if n:
            b.setText(f"Hidden {n}")
            b.setToolTip(f"{n} object(s) are made invisible in this window - click: Show All Objects "
                         "(View > Show All Objects, Ctrl+Shift+A)")

    def _say_hidden(self, what: str) -> None:
        n = self.hidden_count() if self._any_hidden() else 0
        self.state.status.emit(what + (f" - {n} object(s) invisible in this window (the window's Hidden button or "
                                       "View > Show All Objects brings them back)" if n else ""))

    def make_selected_invisible(self):
        st = self.state
        if not (st.frames or st.areas or st.points or st.strips):
            st.status.emit("Make Selected Objects Invisible: nothing selected - select the objects first")
            return
        hf, ha, hp = self.hidden
        self._set_hidden(hf | st.frames, ha | st.areas, hp | st.points, self.hidden_strips | set(st.strips))
        st.clear_selection()
        self._say_hidden("Selected objects made invisible")

    def show_selected_only(self):
        st, m = self.state, self.doc.model
        if not (st.frames or st.areas or st.points or st.strips):
            st.status.emit("Show Selected Objects Only: nothing selected - select the objects first")
            return
        keep_pts = set(st.points)
        for n in st.frames:
            f = m.frames[n]
            keep_pts |= {f.point_i, f.point_j}
        for n in st.areas:
            keep_pts |= set(m.areas[n].points)
        self._set_hidden(set(m.frames) - st.frames, set(m.areas) - st.areas, set(m.points) - keep_pts,
                         set(getattr(m, "design_strips", {})) - set(st.strips))
        self._say_hidden("Only the selected objects are shown")

    def _keep_sets(self, frames, areas, points):
        m = self.doc.model
        keep_pts = set(points)
        for n in frames:
            f = m.frames[n]
            keep_pts |= {f.point_i, f.point_j}
        for n in areas:
            keep_pts |= set(m.areas[n].points)
        return keep_pts

    def show_only(self, kind: str, name: str):
        """Right-click > Show only this object (the rest hidden in this window)."""
        m = self.doc.model
        fr = {name} if kind == "frame" else set()
        ar = {name} if kind == "area" else set()
        pt = {name} if kind == "point" else set()
        keep = self._keep_sets(fr, ar, pt)
        self._set_hidden(set(m.frames) - fr, set(m.areas) - ar, set(m.points) - keep)

    def hide_object(self, kind: str, name: str):
        hf, ha, hp = self.hidden
        self._set_hidden(hf | ({name} if kind == "frame" else set()), ha | ({name} if kind == "area" else set()),
                         hp | ({name} if kind == "point" else set()))

    OBJECT_WORDS = {"frame": "Frame", "area": "Shell", "point": "Joint", "panel": "Load panel",
                    "strip": "Design strip"}

    def _select_other_menu(self, menu, others) -> dict:
        """"Select Other" (Inventor): the other objects under the cursor; one chosen
        becomes the selection.  Returns action -> (kind, name)."""
        out = {}
        if not others:
            return out
        sub = menu.addMenu(f"Select Other ({len(others)} more here)")
        for kind, name in others:
            a = sub.addAction(f"{self.OBJECT_WORDS.get(kind, kind)} {name}")
            out[a] = (kind, name)
        return out

    def object_menu(self, kind: str, name: str, x: int, y: int, others=()):
        """Right-click on an object: Information (ETABS), what to show, and Select Other
        (the objects under it)."""
        st = self.state
        if kind == "strip":
            self._strip_menu(name, x, y, others)
            return
        what = {"frame": "Frame", "area": "Shell", "point": "Joint", "panel": "Load panel"}.get(kind, kind)
        menu = QtWidgets.QMenu(self.window())  # (owned by the program window, not the native drawing)
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        info = menu.addAction(f"{what} {name} - Show Information and Properties...")
        f = menu.font()
        f.setBold(True)
        info.setFont(f)
        menu.addSeparator()
        sel = menu.addAction("Select")
        only = menu.addAction("Show only this object")
        sel_only = menu.addAction("Show only the selected objects") if (st.frames or st.areas or st.points) else None
        hide = menu.addAction("Hide this object")
        show_all = menu.addAction("Show all objects") if self._any_hidden() else None
        other = self._select_other_menu(menu, others)
        reshape = None
        if kind in ("frame", "area", "point"):
            menu.addSeparator()
            n_sel = len(st.frames) + len(st.areas) + len(st.points)
            reshape = menu.addAction(f"Reshape - drag the joints of the {n_sel} selected object(s)" if n_sel
                                     else f"Reshape this {what.lower()} - drag its joints")
        axes = None
        rebar = {}
        if kind == "frame":  # joints / supports have no member axes; areas: Display Options
            menu.addSeparator()
            axes = menu.addAction("Show local axes 1 2 3 of this member")
            axes.setCheckable(True)
            axes.setChecked(name in self.axes_frames)
            hook = getattr(self.window(), "rebar_set_actions", None)  # (concrete beams / columns)
            if hook is not None:
                try:
                    rebar = hook(menu, name) or {}
                except Exception:  # (a menu never fails for it)
                    rebar = {}
        h = self.vtk_widget.height()
        r = self.vtk_widget.devicePixelRatioF() or 1.0
        a = menu.exec(self.vtk_widget.mapToGlobal(QtCore.QPoint(int(x / r), int(h - y / r))))
        if a is None:
            return
        if a in rebar:
            rebar[a]()
        elif a in other:
            st.toggle(other[a][0], other[a][1], False)
        elif a is info:
            self.object_info_requested.emit(kind, name)
        elif a is sel and kind in ("frame", "area", "point"):
            st.toggle(kind, name, True)
        elif a is only and kind in ("frame", "area", "point"):
            self.show_only(kind, name)
        elif sel_only is not None and a is sel_only:
            self.show_selected_only()
        elif a is hide and kind in ("frame", "area", "point"):
            self.hide_object(kind, name)
        elif show_all is not None and a is show_all:
            self.show_all_objects()
        elif reshape is not None and a is reshape:
            if not (st.frames or st.areas or st.points):
                st.toggle(kind, name, True)
            st.set_tool("reshape")
        elif axes is not None and a is axes:
            self.toggle_member_axes(name)

    def _strip_menu(self, name: str, x: int, y: int, others=()):
        """Right-click on a design strip: its properties, select, reshape, delete."""
        st = self.state
        ds = self.doc.model.design_strips.get(name)
        if ds is None:
            return
        menu = QtWidgets.QMenu(self.window())
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        info = menu.addAction(f"Design strip {name} (layer {ds.layer}, {ds.kind.lower()}) - Properties...")
        f = menu.font()
        f.setBold(True)
        info.setFont(f)
        menu.addSeparator()
        sel = menu.addAction("Select")
        other = self._select_other_menu(menu, others)
        reshape = menu.addAction("Reshape this strip - drag its points")
        delete = menu.addAction("Delete this strip")
        h = self.vtk_widget.height()
        r = self.vtk_widget.devicePixelRatioF() or 1.0
        a = menu.exec(self.vtk_widget.mapToGlobal(QtCore.QPoint(int(x / r), int(h - y / r))))
        if a is None:
            return
        if a in other:
            st.toggle(other[a][0], other[a][1], False)
        elif a is info:
            self.object_info_requested.emit("strip", name)
        elif a is sel:
            st.toggle("strip", name, True)
        elif a is reshape:
            if name not in st.strips:
                st.toggle("strip", name, False)
            st.set_tool("reshape")
        elif a is delete:
            from .strip_commands import delete_strips
            try:
                delete_strips(self.doc, [name])
            except Exception as exc:
                st.report(exc)

    def toggle_member_axes(self, name: str):
        """Local axes of one member on / off (right-click), not of every member."""
        self.axes_frames ^= {name}
        self.invalidate("overlays")
        self.flush() if self.isVisible() else None

    def invert_visibility(self):
        m = self.doc.model
        hf, ha, hp = self.hidden
        if not self._any_hidden():  # (nothing invisible: inverted, the whole model would vanish)
            self.state.status.emit("Invert Visibility: nothing is invisible in this window - make objects "
                                   "invisible first (View > Make Selected Objects Invisible)")
            return
        # the joints of the members that are shown now stay with them
        keep = self._keep_sets(hf & set(m.frames), ha & set(m.areas), hp & set(m.points))
        self._set_hidden(set(m.frames) - hf, set(m.areas) - ha, set(m.points) - keep,
                         set(getattr(m, "design_strips", {})) - self.hidden_strips)
        self._say_hidden("Visibility inverted")

    def restore_previous_visibility(self):
        if self._hidden_history:
            last = self._hidden_history.pop()
            if len(last) == 2:  # ((frames, areas, points), strips)
                self.hidden, self.hidden_strips = tuple(last[0]), set(last[1])
            else:
                self.hidden = tuple(last)
            self._sync_hidden_button()
            self.invalidate("scene", "overlays")
            self._build_strips()
            self._say_hidden("The visibility before the last change")
        else:
            self.state.status.emit("Restore Visibility: no earlier visibility to go back to in this window")

    def show_all_objects(self):
        if self._any_hidden():
            self._set_hidden((), (), (), ())
            self.state.status.emit("All objects are shown in this window")
        else:
            self.state.status.emit("Show All Objects: nothing was made invisible in this window"
                                   + (" (the 3D Cut is on: the window's 3D Cut button turns it off)"
                                      if self.config.kind == "3d" and self.cut_on() else ""))

    # ------------------------------------------------------------ building
    def _forget_typed_input(self):
        """Typed values and the reference point belong to the old units / document."""
        try:
            self.drop_reference(redraw=False)
            self._held_second = ""
            box = getattr(self, "where_box", None)
            if box is not None:
                box.blockSignals(True)
                box.clear()
                box.blockSignals(False)
        except Exception:  # never let input bookkeeping break a document change
            pass

    def keep(self):
        """What this window shows, for when a file that was to take the model's place cannot (Document._taking_over)."""
        cam = self.renderer.GetActiveCamera()
        eye = cam.GetPosition(), cam.GetFocalPoint(), cam.GetViewUp(), cam.GetParallelScale(), cam.GetParallelProjection()
        config, display = copy.deepcopy(self.config), copy.deepcopy(self.result_display)
        hidden = tuple(set(x) for x in self.hidden), set(self.hidden_strips), list(self._hidden_history)
        refs = self.refs_off, self.references_hidden

        def back():
            self.config.__dict__.update(config.__dict__)
            self.__dict__.update(result_display=display, hidden=hidden[0], hidden_strips=hidden[1], refs_off=refs[0])
            self._hidden_history[:] = hidden[2]
            if self.references_hidden != refs[1]:
                self.set_references_hidden(refs[1])
            self._sync_hidden_button()
            self._sync_limits_button()
            self.sync_cut_action()
            self._fill_header()
            cam.SetPosition(*eye[0])
            cam.SetFocalPoint(*eye[1])
            cam.SetViewUp(*eye[2])
            cam.SetParallelScale(eye[3])
            cam.SetParallelProjection(eye[4])
            self.invalidate("scene", "overlays")
        return back

    def _on_doc_change(self, what: str):
        self._doc_serial = getattr(self, "_doc_serial", 0) + 1  # (snap targets listed again)
        if what == "replaced":  # another document: nothing typed / referenced survives
            self._forget_typed_input()
            # what was made invisible (by name) and the 3D Cut (a box of the other model's
            # coordinates) are not for this model: it is shown whole
            self.hidden = (set(), set(), set())
            self.hidden_strips = set()
            self._hidden_history.clear()
            self._sync_hidden_button()
            # (the drawings hidden here were the other model's: this one's all shown)
            self.refs_off = frozenset()
            if self.references_hidden:
                self.set_references_hidden(False)
            if getattr(self.config, "limits", None) is not None:
                cb = getattr(self, "_cut_box", None)
                if cb is not None and cb.active:
                    cb.stop()
                self.config.limits = None
                self._sync_limits_button()
                self.sync_cut_action()
            return
        if what == "units":  # same view of the structure: the coordinates were scaled
            self._forget_typed_input()
            r = float(getattr(self.doc, "units_ratio", 1.0))
            cam = self.renderer.GetActiveCamera()
            cam.SetPosition(*(np.array(cam.GetPosition()) * r))
            cam.SetFocalPoint(*(np.array(cam.GetFocalPoint()) * r))
            cam.SetParallelScale(cam.GetParallelScale() * r)
            # the same place of the structure in the new unit: the 3D Cut (kept also while the
            # window shows a plan), a plan / elevation at a typed level
            from .view_limits import ViewLimits
            lim = ViewLimits.from_dict(getattr(self.config, "limits", None))
            if lim is not None:
                self.config.limits = lim.scaled(r).to_dict()
            if self.config.z is not None:
                self.config.z = float(self.config.z) * r
            if getattr(self.config, "ordinate", None) is not None:
                self.config.ordinate = float(self.config.ordinate) * r
            self._fill_header()
            self.invalidate("scene", "overlays")
            self.renderer.ResetCameraClippingRange()
            return
        if what == "model":
            self._fill_header()
            if self._any_hidden():  # (invisible objects deleted / brought back: the count in the header)
                self._sync_hidden_button()
            self.invalidate("scene", "overlays")
            if not self._camera_set:
                self.apply_camera()
            else:  # new / resized objects (e.g. after a change of units): nothing clipped away
                self.renderer.ResetCameraClippingRange()
                self.request_render()
        elif what == "results":
            self.invalidate("overlays")
        elif what == "design":  # design strips / design data: the strips drawn again
            self.invalidate("selection")
            if DisplayOptions.from_dict(self.config.display).rebar_sets:  # (the rebar sets named again)
                self.invalidate("labels")
        elif what == "references":  # a CAD reference placed / moved / restyled: only its lines again
            self.invalidate("references")
        elif what == "labels":  # Auto Relabel: the names on screen again
            self._fill_header()
            self.invalidate("selection", "labels", "overlays")

    def _on_display_changed(self):
        """A Display command (the toolbar's case / diagram / deformed ...): the active
        window takes it; the other windows keep showing what they show."""
        if getattr(self, "_active", False) and hasattr(self.state, "window_display"):
            self.result_display = self.state.window_display()
        elif self.result_display is not None:
            return  # this window keeps its own display: nothing it shows has changed
        # a Display command changes results / loads only - the model actors stay; a
        # window that is not on screen catches up when it is shown again
        self.invalidate("overlays")

    # ------------------------------------------------------- what to redo
    def invalidate(self, *parts: str):
        """Redo ``parts`` of the picture now, or when the window is shown again if
        it is not on screen: "scene" (objects - with selection and labels),
        "selection", "labels", "overlays" (results / loads)."""
        self._dirty.update(parts)
        if self.isVisible():
            self.flush()

    def flush(self):
        """Redo what is marked (once, whatever number of changes marked it)."""
        parts, self._dirty = self._dirty, set()
        if not parts:
            return
        try:
            self._draw_again(parts)
        except BaseException:
            self._dirty |= parts  # (not drawn: still to be done)
            raise

    def _draw_again(self, parts):
        if "scene" in parts:
            self._build_scene()
        else:
            if "selection" in parts:
                self._build_layer("selection")
            if "labels" in parts:
                self._build_layer("labels")
        if "references" in parts and "scene" not in parts:
            self._build_references()
        if "overlays" in parts:
            self.update_overlays()
        else:
            self._style_scene()
            if "selection" in parts or "scene" in parts:
                self._build_panels()
            self.request_render()  # (one frame for everything a command changed)

    def refresh(self):
        """View > Refresh: everything again (when shown)."""
        self.invalidate("scene", "overlays")

    def _on_selection_changed(self):
        self.invalidate("selection")

    GHOST_OPACITY = 0.18

    def _ghost_scene(self, on, prefixes=None):
        """Deformed shape / mode shape shown: the undeformed model stays as a faint
        shadow (grid lines and labels unchanged).  ``prefixes`` limits it to the
        objects a result is drawn on (``areas`` under a shell contour, ``frames``
        under frame colours)."""
        store = getattr(self, "_ghost_orig", None)
        if store is None:
            store = self._ghost_orig = {}
        for key, a in zip(getattr(self, "_scene_keys", []), self._scene_actors):
            if not isinstance(a, vtk.vtkActor) or key.startswith("grid"):
                continue
            prop = a.GetProperty()
            k = id(a)
            if on and (prefixes is None or key.startswith(tuple(prefixes))):
                if k not in store:
                    store[k] = prop.GetOpacity()
                    prop.SetOpacity(min(store[k], self.GHOST_OPACITY))
            elif k in store:
                prop.SetOpacity(store.pop(k))

    def _hide_scene(self, prefixes):
        store = getattr(self, "_hidden_orig", None)
        if store is None:
            store = self._hidden_orig = {}
        for key, a in zip(getattr(self, "_scene_keys", []), self._scene_actors):
            k = id(a)
            if prefixes and key.startswith(tuple(prefixes)) and not key.endswith(("_sel", "_sel_lines", "_sel_tubes")):
                if k not in store:
                    store[k] = a.GetVisibility()
                    a.SetVisibility(False)
            elif k in store:
                a.SetVisibility(store.pop(k))

    def _actor_keys(self):
        return list(getattr(self, "_scene_keys", []))

    def rebuild(self):
        """The whole picture again, now (objects, selection, labels, results)."""
        self._dirty = set()
        self._build_scene()
        self.update_overlays()

    def _model_actors(self, layers):
        st = self.state
        story = self.config.story if self.config.kind == "plan" else None
        opts = self.display_options
        if getattr(st, "grid_mode", False) and self.config.kind == "plan" and not opts.grid_dimensions:
            import dataclasses as _dc
            opts = _dc.replace(opts, grid_dimensions=True)  # Grid Mode: the spacings always shown
        return scene.build_model_actors(self.doc.model, st.show_labels, st.extruded, st.frames, story=story,
                                        selected_areas=st.areas, selected_points=st.points,
                                        plane=self._scene_plane(), options=opts,
                                        hidden=self.hidden_now(), layers=layers, tower=self.tower_filter(),
                                        same_level=self._plan_same_level(), clip=self._cut_clip())

    def _build_scene(self):
        for a in self._scene_actors:
            self.renderer.RemoveActor(a)
        self._scene_actors = []
        self._scene_keys = []
        self._ghost_orig = {}
        self._hidden_orig = {}
        sc = self._model_actors(scene.MODEL_LAYERS)
        for key, actor in sc.actors.items():
            self.renderer.AddActor(actor)
            self._scene_keys.append(key)
            self._scene_actors.append(actor)
        self._draw_highlight()
        self._draw_grips()
        self._grid_mode_fade(bool(getattr(self.state, "grid_mode", False)) and self.config.kind == "plan")
        self._build_references()

    # ------------------------------------------------------- CAD references
    references_hidden = False  # this window shows no references (References > Show in This Window)
    refs_off: Set[str] = frozenset()  # drawings hidden in this window only (Drawings in This Window)

    def shown_references(self):
        """[(reference, drawing or None, why not)] of the references this window shows: a
        plan shows those of its story (or level), an elevation those of its plane; a 3D
        window none."""
        from . import cadref
        kind = self.config.kind
        if kind not in ("plan", "xz", "yz") or self.references_hidden:
            return []
        m = self.doc.model
        if not cadref.references_of(m):
            return []
        pl = self.plane()
        out = []
        for ref in cadref.shown_in(m, kind, pl.value, pl.story):
            if ref.name in self.refs_off:
                continue
            dwg, why = cadref.drawing_of(ref, m, getattr(self.doc, "path", None))
            out.append((ref, dwg, why))
        return out

    def drawings_here(self) -> List[str]:
        """The references of this window's plan / elevation - shown or hidden."""
        from . import cadref
        if self.config.kind == "3d":
            return []
        m = self.doc.model
        if not getattr(m, "references", None):
            return []
        pl = self.plane()
        tol = max(m.options.merge_tolerance, 1e-6) * 10
        return [r.name for r in cadref.references_of(m).values()
                if cadref.replace(r, visible=True).shown_on(pl.kind, pl.value, pl.story, tol, m.stories)]

    def _sync_ref_button(self):
        b = getattr(self, "ref_button", None)
        if b is None:
            return
        try:
            here = self.drawings_here()
        except Exception:  # (the model half made)
            here = []
        b.setVisible(bool(here))
        b.blockSignals(True)
        b.setChecked(not self.references_hidden)
        b.blockSignals(False)
        if here:
            m = self.doc.model
            shown = sum(1 for n in here if m.references[n].visible)
            b.setText("Ref" if shown == len(here) else f"Ref {shown}/{len(here)}")

    def _ref_button_clicked(self, on: bool):
        win = self.window()
        self.activate()
        if hasattr(win, "reference_show_window"):
            win.reference_show_window(bool(on))
        else:
            self.set_references_hidden(not on)
        self._sync_ref_button()

    def _fill_ref_button_menu(self):
        win = self.window()
        self.activate()
        if hasattr(win, "fill_drawings_here"):
            win.fill_drawings_here(self._ref_button_menu, self)

    def _build_references(self):
        """The lines of the references again - only when what is shown changed (a drawing
        of 100 000 lines is not made again for every edit of the model)."""
        from . import cadref
        import dataclasses
        self._sync_ref_button()
        shown = self.shown_references()
        pl = self.plane() if shown else None
        bg, ink = scene.COLORS["background_top"], scene.COLORS["text"]
        m = self.doc.model
        locked = bool(getattr(self.doc, "reference_lock", None))
        focus = getattr(self.state, "reference_focus", None)
        tool = getattr(getattr(self.state, "tool", None), "name", "")
        if focus is not None and (locked or tool.startswith("ref_")):
            # (the drawing(s) a command works on in full colour - Adjust Reference: the others faint)
            focus = {focus} if isinstance(focus, str) else set(focus)
            shown = [(cadref.replace(ref, color=cadref.FOCUS_COLOR, strength=1.0) if ref.name in focus else
                      (cadref.replace(ref, strength=min(ref.strength, 0.25)) if locked else ref), dwg, why)
                     for ref, dwg, why in shown]
        sig = tuple((dataclasses.astuple(ref), getattr(dwg, "serial", None), pl.kind, float(pl.value), m.units.length, tuple(bg), tuple(ink))
                    for ref, dwg, _ in shown)
        if sig == getattr(self, "_ref_sig", None):
            return
        for a in getattr(self, "_ref_actors", []):
            self.renderer.RemoveActor(a)
        for a, _h in getattr(self, "_ref_texts", []):
            self.renderer.RemoveActor(a)
        self._ref_actors = []
        self._ref_texts = []  # (actor, capital height): the texts, shown at the sizes that can be read
        self._ref_sig = sig
        self._ref_snap = None
        for ref, dwg, _ in shown:
            if dwg is None:
                continue
            a = cadref.build_actor(ref, dwg, m, pl.kind, pl.value, bg, ink)
            if a is not None:
                self.renderer.AddActor(a)
                self._ref_actors.append(a)
            for t, h in cadref.build_text_actors(ref, dwg, m, pl.kind, pl.value, bg, ink):
                self.renderer.AddActor(t)
                self._ref_texts.append((t, h))
        self._text_sizes()

    def _text_sizes(self, wpp: Optional[float] = None):
        """The texts of the references at the sizes that can be read at this zoom (smaller
        ones would be smudges over the drawing)."""
        texts = getattr(self, "_ref_texts", None)
        if not texts:
            return
        from . import cadref
        wpp = self._world_per_px() if wpp is None else wpp
        for a, h in texts:
            on = (1.4 * h) / max(wpp, 1e-300) >= cadref.MIN_TEXT_PX  # (the band holds capitals h to 2h high)
            if bool(a.GetVisibility()) != on:
                a.SetVisibility(on)

    def reference_snapper(self):
        """Snap targets of the references shown here (None: none)."""
        from . import cadref
        if not getattr(self, "_ref_actors", None):
            return None
        snap = getattr(self, "_ref_snap", None)
        if snap is None:
            snap = self._ref_snap = cadref.RefSnapper([(r, d) for r, d, _ in self.shown_references() if d is not None],
                                                      self.doc.model.units.length)
        return snap or None

    def _fit_references(self):
        """Restore Full View shows the drawings of this window with the model - those near
        it.  (A drawing far away - in the wrong unit, at survey coordinates - would shrink
        the model to a dot: References > Zoom to Reference goes there.)"""
        from . import cadref
        shown = [(r, d) for r, d, _ in self.shown_references() if d is not None]
        if not shown:
            return
        b = self.renderer.ComputeVisiblePropBounds()
        have = b[0] <= b[1] and b[2] <= b[3] and b[4] <= b[5]
        m = self.doc.model
        pl = self.plane()
        corners = np.array([(x, y, z) for x in b[0:2] for y in b[2:4] for z in b[4:6]], float) if have else None
        reach = 4.0 * max(float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0))) if have else 0.0,
                          scene.model_extent(m))
        parts = []
        for ref, dwg in shown:
            box = cadref.outline(ref, dwg, m.units.length)
            if box is None:
                continue
            X = cadref.plane_to_world(pl.kind, pl.value, box)
            if have and float(np.abs(X - corners.mean(axis=0)).max()) > reach:
                continue
            parts.append(X)
        if not parts:
            return
        if have:
            parts.append(corners)
        self.zoom_to(np.vstack(parts), margin=0.04)

    def reference_under(self, x: int, y: int):
        """(reference, layer) of the drawing line under display point (x, y); None.  Any
        drawing shown counts - snapping to it on or off (that is for drawing, not for
        picking a reference to work on)."""
        from . import cadref
        if self.config.kind == "3d":
            return None
        items = [(cadref.replace(r, snap=True), d) for r, d, _ in self.shown_references() if d is not None]
        if not items:
            return None
        key = tuple((r.name, id(d), r.unit, r.scale, r.rotation, r.origin, r.base, tuple(r.layers_off))
                    for r, d in items)
        got = getattr(self, "_ref_pick", None)
        if got is None or got[0] != key:
            got = self._ref_pick = (key, cadref.RefSnapper(items, self.doc.model.units.length))
        sn = got[1]
        p = self._plane_point(x, y)
        q = self._plane_point(x + 6, y)
        if p is None or q is None:
            return None
        return sn.under(self.plane().to2(p), max(float(np.linalg.norm(np.subtract(q, p))), 1e-12))

    def reference_menu_items(self, name: str, layer: str):
        """[(text, what it does, ticked or None)] of the right-click menu of a reference (None: a
        separator); empty when there is no such reference."""
        from . import cadref
        win = self.window()
        ref = cadref.references_of(self.doc.model).get(name)
        if ref is None or not hasattr(win, "reference_tool"):
            return []
        doc = self.doc
        # (the quick ones: Move, Rotate - all the rest of it in Edit, as when it was imported)
        return [("Move", lambda: win.reference_tool("ref_move", name), None),
                ("Rotate", lambda: win.reference_tool("ref_rotate", name), None),
                None,
                ("Edit Reference...", lambda: win.reference_edit(name), None),
                (f"Hide Layer \"{layer}\"", lambda: cadref.change_reference(
                    doc, name, "Reference Layers", layers_off=sorted(set(ref.layers_off) | {layer})), None),
                ("Hide the Reference", lambda: cadref.change_reference(doc, name, visible=False), None),
                ("Show / Hide Drawings Here...", lambda: win.reference_here_popup(), None),
                None,
                ("Manage References...", lambda: win.reference_manage(name), None)]

    def add_reference_menu(self, menu, name: str, layer: str) -> dict:
        """The reference's items as a submenu of ``menu`` (the window's right-click menu over
        a line of a drawing): {action: what it does}."""
        from . import cadref
        items = self.reference_menu_items(name, layer)
        if not items:
            return {}
        sub = menu.addMenu(f"Reference {name} - {cadref.references_of(self.doc.model)[name].source_label()}")
        acts = {}
        for item in items:
            if item is None:
                sub.addSeparator()
                continue
            a = sub.addAction(item[0])
            if item[2] is not None:
                a.setCheckable(True)
                a.setChecked(item[2])
            acts[a] = item[1]
        return acts

    def reference_menu(self, name: str, layer: str, x: int, y: int):
        """A menu of a reference alone, at a point of the window."""
        from . import cadref
        items = self.reference_menu_items(name, layer)
        if not items:
            return
        menu = QtWidgets.QMenu(self.window())
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        head = menu.addAction(f"Reference {name} - {cadref.references_of(self.doc.model)[name].source_label()}")
        f = menu.font()
        f.setBold(True)
        head.setFont(f)
        head.setEnabled(False)
        menu.addSeparator()
        acts = {}
        for item in items:
            if item is None:
                menu.addSeparator()
                continue
            a = menu.addAction(item[0])
            if item[2] is not None:
                a.setCheckable(True)
                a.setChecked(item[2])
            acts[a] = item[1]
        r = self._dpr()
        h = self.vtk_widget.height()
        a = menu.exec(self.vtk_widget.mapToGlobal(QtCore.QPoint(int(x / r), int(h - y / r))))
        if a in acts:
            try:
                acts[a]()
            except Exception as exc:
                self.state.report(exc)

    def set_references_hidden(self, hidden: bool):
        self.references_hidden = bool(hidden)
        if getattr(self, "_active", False):
            self.state.references_hidden_here = self.references_hidden
        self._build_references()
        self.request_render()

    def _build_layer(self, layer: str):
        """Only the selection highlights / only the labels again: the objects (and
        the results) stay as they are."""
        keep_k, keep_a = [], []
        for key, a in zip(self._scene_keys, self._scene_actors):
            if scene.model_layer_of(key) == layer:
                self.renderer.RemoveActor(a)
                self._ghost_orig.pop(id(a), None)
                self._hidden_orig.pop(id(a), None)
            else:
                keep_k.append(key)
                keep_a.append(a)
        self._scene_keys, self._scene_actors = keep_k, keep_a
        sc = self._model_actors((layer,))
        for key, actor in sc.actors.items():
            self.renderer.AddActor(actor)
            self._scene_keys.append(key)
            self._scene_actors.append(actor)
        if layer == "selection":
            self._draw_grips()
        self._grid_mode_fade(bool(getattr(self.state, "grid_mode", False)) and self.config.kind == "plan")

    # ------------------------------------------------------------- grips
    # Dragging the selection / its joints with the select tool (AutoCAD grips) is off:
    # a click on a selected member only selects, the cursor stays an arrow, and objects
    # move or copy only through Edit > Move / Copy (ETABS).
    DIRECT_EDIT = False
    GRIP_LIMIT = 400  # grips are shown for selections up to this many joints
    GRIP_PIXELS = 7.0

    def _grip_points(self) -> List[str]:
        """Joints of the selected frames / shells (and selected joints) that can be dragged."""
        st = self.state
        if not self.DIRECT_EDIT or st.tool.name != "select" or not (st.frames or st.areas or st.points):
            return []
        m = self.doc.model
        names = []
        for n in st.frames:
            f = m.frames.get(n)
            if f is not None:
                names += [f.point_i, f.point_j]
        for n in st.areas:
            a = m.areas.get(n)
            if a is not None:
                names += list(a.points)
        names += [n for n in st.points if n in m.points]
        names = list(dict.fromkeys(names))
        if len(names) > self.GRIP_LIMIT:
            return []
        if self.config.kind != "3d":
            pl = self.plane()
            tol = max(m.options.merge_tolerance, 1e-6) * 10
            names = [n for n in names if pl.contains(m.points[n].xyz, tol)]
        return names

    def _reshape_grips(self):
        """Reshape: the grips of the selection this window shows (its plane only in a
        plan / elevation; a floor edge only where it can move square to itself)."""
        st = self.state
        tool = st.tool
        if tool.name != "reshape" or getattr(tool, "selecting", False) or self.config.kind not in tool.views:
            return []
        items = tool.grips()
        if len(items) > self.GRIP_LIMIT:
            return []
        m = self.doc.model
        if self.config.kind != "3d":
            from .reshape import edge_normal, plane_normal_of
            pl = self.plane()
            tol = max(m.options.merge_tolerance, 1e-6) * 10
            nrm = plane_normal_of(self.config.kind)
            from .reshape import HOVER
            keep = []
            for key, xyz in items:
                if not pl.contains(xyz, tol):
                    continue
                k = key[3:] if key[0] == HOVER else key
                if k[0] == "edge":
                    e = edge_normal(m, k[1], k[2])
                    if e is None or abs(float(np.dot(e, nrm))) > 0.99:
                        continue
                keep.append((key, xyz))
            items = keep
        return items

    HOVER_LIMIT = 30000  # objects: beyond this the object under the cursor shows no grips
    HOVER_MS = 40

    def _reshape_hover_later(self, x: int, y: int):
        """Reshape: the object under the resting cursor shows its grips (checked a
        moment after the mouse stops, not at every move)."""
        self._hover_xy = (x, y)
        t = getattr(self, "_hover_timer", None)
        if t is None:
            t = self._hover_timer = QtCore.QTimer(self.vtk_widget)
            t.setSingleShot(True)
            t.setInterval(self.HOVER_MS)
            t.timeout.connect(self._reshape_hover_now)
        t.start()

    def _reshape_hover_now(self):
        st = self.state
        tool = st.tool
        if tool.name != "reshape" or tool.hot is not None or self._press is not None:
            return
        if self.config.kind not in tool.views:
            return
        x, y = self._hover_xy
        m = self.doc.model
        on_grip = self._reshape_grip_at(x, y)
        hit = None
        if on_grip is None and len(m.frames) + len(m.areas) <= self.HOVER_LIMIT:
            hits = self.pick_all(x, y)
            # a member / shell before its joints: pointing at a beam near its end shows the
            # beam's grips (the end moves alone), a joint alone takes everything on it along
            hit = next((h for h in hits if h[0] == "strip"), None) or \
                next((h for h in hits if h[0] in ("frame", "area")), None) or \
                next((h for h in hits if h[0] == "point"), None)
        changed = False if on_grip is not None else tool.set_hover(hit)
        if on_grip is not None:
            self.vtk_widget.setCursor(QtCore.Qt.SizeAllCursor)
        elif getattr(self.state, "nav_mode", None) is None:
            self.vtk_widget.unsetCursor()
        if changed:
            self._draw_grips()
            self.render()

    def _reshape_grip_at(self, x: int, y: int):
        best, best_d = None, self.GRIP_PIXELS * 1.5 * view_dpr(self)
        for key, xyz in self._reshape_grips():
            dx, dy = self._display(xyz)
            d = math.hypot(dx - x, dy - y)
            if d < best_d:
                best, best_d = key, d
        return best

    def _draw_grips(self):
        for a in (self._grip_actor, getattr(self, "_grip_hot_actor", None)):
            if a is not None:
                self.renderer.RemoveActor(a)
        self._grip_actor = self._grip_hot_actor = None
        m = self.doc.model
        hover_xyz = []
        if self.state.tool.name == "reshape":
            from .reshape import HOVER
            items = self._reshape_grips()
            hot = getattr(self.state.tool, "hot", None)
            coords = [xyz for k, xyz in items if k != hot and k[0] != HOVER]
            hover_xyz = [xyz for k, xyz in items if k[0] == HOVER]
            hot_xyz = [xyz for k, xyz in items if k == hot]
        else:
            coords = [m.points[n].xyz for n in self._grip_points()]
            hot_xyz = []
        a = getattr(self, "_grip_hover_actor", None)
        if a is not None:
            self.renderer.RemoveActor(a)
        self._grip_hover_actor = None
        for which, pts_xyz, color, size in (("_grip_actor", coords, scene.COLORS["select_box"], 9),
                                            ("_grip_hover_actor", hover_xyz, (0.55, 0.62, 0.72), 8),
                                            ("_grip_hot_actor", hot_xyz, (0.92, 0.15, 0.15), 11)):
            if not pts_xyz:
                continue
            pts = vtk.vtkPoints()
            verts = vtk.vtkCellArray()
            for k, xyz in enumerate(pts_xyz):
                pts.InsertNextPoint(*xyz)
                verts.InsertNextCell(1)
                verts.InsertCellPoint(k)
            poly = vtk.vtkPolyData()
            poly.SetPoints(pts)
            poly.SetVerts(verts)
            actor = scene._actor_from_polydata(poly, color, lighting=False)
            actor.GetProperty().SetPointSize(size)
            actor.GetProperty().SetRenderPointsAsSpheres(False)
            setattr(self, which, actor)
            self.renderer.AddActor(actor)

    def _grip_at(self, x: int, y: int) -> Optional[str]:
        m = self.doc.model
        best, best_d = None, self.GRIP_PIXELS
        for n in self._grip_points():
            dx, dy = self._display(m.points[n].xyz)
            d = math.hypot(dx - x, dy - y)
            if d < best_d:
                best, best_d = n, d
        return best

    def _on_selection(self, x: int, y: int) -> bool:
        st = self.state
        for kind, name in self.pick_all(x, y):
            if name in {"frame": st.frames, "area": st.areas, "point": st.points, "panel": st.panels,
                        "strip": getattr(st, "strips", set())}.get(kind, ()):
                return True
        return False

    def _frame_under(self, x: int, y: int) -> Optional[str]:
        """The frame nearest to display (x, y) within the pick tolerance (joints ignored)."""
        m = self.doc.model
        vis = self.visible()
        best, best_d = None, self.PICK_PIXELS * 1.5 * view_dpr(self)
        for f in m.frames.values():
            if not vis(f):
                continue
            ax, ay = self._display(m.points[f.point_i].xyz)
            bx, by = self._display(m.points[f.point_j].xyz)
            L2 = (bx - ax) ** 2 + (by - ay) ** 2
            if L2 <= 0:
                continue
            t = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
            d = math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y)
            if d < best_d:
                best, best_d = f.name, d
        return best

    # ------------------------------------------------ drag objects / grips (select tool)
    def _grid_highlight(self, hit):
        """The grid line ``hit`` drawn thick (the line a grid command acts on)."""
        if hit is None:
            return
        from .grid_tools import find_line, line_ends
        m = self.doc.model
        try:
            ends = line_ends(m, find_line(m, *hit))
        except Exception:  # noqa: BLE001
            return
        if ends is not None:
            z = self.plane().value if self.plane().kind == "plan" else 0.0
            self._preview_actors.append(self._lines_actor([((*ends[0], z), (*ends[1], z))],
                                                          scene.COLORS["select_box"], 5.0))

    def _grid_drag_update(self, x: int, y: int):
        """Dragging a grid bubble: the line at the cursor (snapped), its new ordinate."""
        from .grid_tools import find_line, line_ordinate, moved_line
        gd = self._grid_drag
        self._clear_preview()
        pt, snap = self._snapped(x, y)
        if pt is None:
            pt = self._plane_point(x, y)
        if pt is None:
            self.render()
            return
        p3 = tuple(pt)
        m = self.doc.model
        xy = (float(p3[0]), float(p3[1]))
        try:
            g = find_line(m, gd["system"], gd["name"])
            ln = moved_line(m, gd["system"], gd["name"], xy)
            val = line_ordinate(m, gd["system"], gd["name"], xy)
        except Exception:  # noqa: BLE001
            self.render()
            return
        gd["xy"] = xy
        z = float(p3[2])
        pv = Preview(marker=(xy[0], xy[1], z))
        if ln is not None:
            pv.lines = [((ln[0][0], ln[0][1], z), (ln[1][0], ln[1][1], z))]
        glue = " - joints on it move along" if getattr(self.doc, "glue_grids", False) else ""
        if g.direction == "General":
            pv.text = f"Grid line {g.name}: move {val:.3f} across{glue}"
        else:
            pv.text = f"Grid line {g.name}: {g.ordinate:g} -> {val:.3f}{glue}"
        self._draw_preview(pv, snap, x, y)

    def _grid_drag_apply(self, gd):
        from .grid_tools import find_line, line_ordinate, move_grid_line
        st = self.state
        m = self.doc.model
        try:
            g = find_line(m, gd["system"], gd["name"])
            val = line_ordinate(m, gd["system"], gd["name"], gd["xy"])
            glue = bool(getattr(self.doc, "glue_grids", False))
            if g.direction == "General":
                n = move_grid_line(self.doc, gd["system"], gd["name"], delta=val, move_objects=glue)
            else:
                n = move_grid_line(self.doc, gd["system"], gd["name"], to=val, move_objects=glue)
            st.status.emit(f"Grid line {gd['name']} moved" + (f" with {n} joint(s)" if n else ""))
            if getattr(st, "grid_mode", False):
                st.set_grid_selection([(gd["system"], gd["name"])])
        except Exception as exc:  # noqa: BLE001
            st.report(exc)

    def _drag_update(self, x: int, y: int):
        """Ghost of the dragged selection (or of the members at a dragged grip)."""
        from .modify import ghost_lines, translation
        dr = self._drag
        st = self.state
        st.tool.points = [dr["base"]]  # polar / alignment tracking from the base point
        try:
            pt, snap = self._snapped(x, y)
        finally:
            st.tool.points = []
        self._clear_preview()
        if pt is None:
            self.render()
            return
        dr["to"] = pt
        d = np.subtract(pt, dr["base"])
        m = self.doc.model
        if dr["mode"] == "move":
            lines = ghost_lines(m, st.frames, st.areas, st.points, st.panels, translation(d))
            copy = bool(self.interactor.GetControlKey())
            text = ("Copy" if copy else "Move") + f"  L = {float(np.linalg.norm(d)):.3f}"
        else:
            g = dr["grip"]
            lines = []
            for f in m.frames.values():
                if g in (f.point_i, f.point_j):
                    other = f.point_j if f.point_i == g else f.point_i
                    lines.append((tuple(pt), m.points[other].xyz))
            for a in m.areas.values():
                if g in a.points:
                    q = [tuple(pt) if n == g else m.points[n].xyz for n in a.points]
                    lines += [(q[k], q[(k + 1) % len(q)]) for k in range(len(q))]
            text = f"Joint {g}  L = {float(np.linalg.norm(d)):.3f}"
        from .tools import Preview
        pv = Preview(lines=lines, marker=pt, text=text, guides=[(dr["base"], tuple(pt))])
        self._draw_preview(pv, snap, x, y)

    def _drag_finish(self, x: int, y: int):
        from .modify import copy_transformed, move_joint, transform_in_place, translation
        dr, self._drag = self._drag, None
        st = self.state
        self._clear_preview()
        to = dr.get("to")
        if not dr.get("moved") or to is None:
            return False
        d = np.subtract(to, dr["base"])
        if float(np.linalg.norm(d)) < 1e-12:
            self.render()
            return True
        try:
            if dr["mode"] == "grip":
                name = move_joint(self.doc, dr["grip"], tuple(to))
                st.status.emit(f"Joint {dr['grip']} moved" + (f" onto {name}" if name != dr["grip"] else ""))
            elif self.interactor.GetControlKey():
                fr, ar, pts = copy_transformed(self.doc, list(st.frames), list(st.areas), list(st.points),
                                               translation(d), panels=list(st.panels))
                st.set_selection(fr, ar, () if (fr or ar) else pts)
                st.status.emit(f"Copied {len(fr)} frame(s), {len(ar)} shell(s)")
            else:
                transform_in_place(self.doc, list(st.frames), list(st.areas), list(st.points), translation(d),
                                   panels=list(st.panels), stretch=st.settings.modify_stretch)
                st.status.emit("Moved (Ctrl while dragging = copy)")
        except Exception as exc:
            st.report(exc)
        self.render()
        return True

    def _result_display(self):
        st = self.state
        from types import SimpleNamespace
        rd = SimpleNamespace(**{k: getattr(st, k, None) for k in getattr(st, "WINDOW_DISPLAY", ())})
        for k, v in (self.result_display or {}).items():
            setattr(rd, k, v)
        return rd

    def _result_flags(self, rd):
        res = self.doc.results
        shown = bool(res is not None and rd.display_case and self.config.results)
        fcol = getattr(rd, "display_frame_color", None) if shown and rd.display_mode is None else None
        contour_on = shown and rd.display_diagram in SHELL_COMPONENTS and rd.display_mode is None
        return shown, fcol, contour_on

    def _style_scene(self, rd=None):
        """The objects under a result: a faint shadow under a deformed shape, hidden
        under a contour / member colours (also for actors made after the result)."""
        rd = rd or self._result_display()
        shown, fcol, contour_on = self._result_flags(rd)
        if shown and (rd.deformed or rd.display_mode is not None):
            self._ghost_scene(False)
            self._ghost_scene(True)
        else:
            self._ghost_scene(False)
        # objects a result is drawn on are hidden (a faint copy in the same place
        # would wash the colours out): shells under a contour, members under colours
        hide = ((("areas",) if contour_on and not rd.deformed else ()) + (("frames", "column_markers") if fcol and not rd.deformed else ()))
        if shown and (rd.deformed or rd.display_mode is not None):
            hide += ("releases",)  # the pin symbols are drawn on the deflected members instead
        self._hide_scene(hide)
        self._grid_mode_fade(bool(getattr(self.state, "grid_mode", False)) and self.config.kind == "plan")
        self._adjust_fade(bool(getattr(self.doc, "reference_lock", None)) and not getattr(self.state, "grid_mode", False))

    ADJUST_OPACITY = 0.25

    def _adjust_fade(self, on: bool):
        """Adjust Reference open: the model faded (it is locked) - the drawing being adjusted
        stands out over it."""
        store = getattr(self, "_adjust_orig", None)
        if store is None:
            store = self._adjust_orig = {}
        live = {id(a) for a in self._scene_actors}
        for k in [k for k in store if k not in live]:
            del store[k]
        for a in self._scene_actors:
            k = id(a)
            held = store.get(k)
            if held is not None and held[0] is not a:  # (another actor with a recycled id)
                del store[k]
                held = None
            if on and hasattr(a, "GetProperty") and hasattr(a.GetProperty(), "SetOpacity"):
                if held is None:
                    op = a.GetProperty().GetOpacity()
                    store[k] = (a, op)
                    a.GetProperty().SetOpacity(min(op, self.ADJUST_OPACITY))
            elif held is not None:
                a.GetProperty().SetOpacity(store.pop(k)[1])

    GRID_MODE_OPACITY = 0.22

    def _grid_mode_fade(self, on: bool):
        """Grid Mode: everything but the window's own grid lines and bubbles faded (the
        model and the other towers' grids stay as a reference)."""
        store = getattr(self, "_gridmode_orig", None)
        if store is None:
            store = self._gridmode_orig = {}
        live = {id(a) for a in self._scene_actors}
        for k in [k for k in store if k not in live]:
            del store[k]
        for key, a in zip(getattr(self, "_scene_keys", []), self._scene_actors):
            own_grid = key.startswith(("grid", "elev_grid", "story_labels")) and "@" not in key
            k = id(a)
            held = store.get(k)
            if held is not None and held[0] is not a:  # (another actor with a recycled id)
                del store[k]
                held = None
            if on and hasattr(a, "GetProperty") and hasattr(a.GetProperty(), "SetOpacity") and \
                    (not own_grid or key == "grids"):
                if held is None:  # the model faded; the grid lines themselves drawn solid
                    op = a.GetProperty().GetOpacity()
                    store[k] = (a, op)
                    a.GetProperty().SetOpacity(1.0 if own_grid else min(op, self.GRID_MODE_OPACITY))
            elif held is not None:
                a.GetProperty().SetOpacity(store.pop(k)[1])

    def _grid_selection_actors(self):
        """Grid Mode: the selected grid lines drawn thick."""
        st = self.state
        if not getattr(st, "grid_mode", False) or not st.grid_sel or self.config.kind != "plan":
            return []
        from .grid_tools import find_line, line_ends
        m = self.doc.model
        z = self.plane().value
        segs = []
        for key in st.grid_sel:
            try:
                ends = line_ends(m, find_line(m, *key))
            except Exception:  # noqa: BLE001
                continue
            if ends is not None:
                segs.append(((ends[0][0], ends[0][1], z), (ends[1][0], ends[1][1], z)))
        return [self._lines_actor(segs, (0.83, 0.33, 0.0), 4.0)] if segs else []  # (the Grid Mode orange)

    def _on_grid_mode(self, on: bool):
        self._update_title()
        self._gridmode_orig = {}
        self._build_scene()
        self.update_overlays()
        self.render()

    def _on_grid_selection(self):
        self.update_overlays()
        self.render()

    def _grips_for_tool(self, _name=None):
        """Reshape on / off: its grips shown / removed."""
        if getattr(self, "_finalized", False):
            return
        self._reshape_drag = False
        try:
            self._draw_grips()
            self.render()
        except Exception:
            pass

    def _panels_for_tool(self, _name=None):
        """Panel commands show the load panels even when they are hidden (Display Options);
        strip commands the design strips."""
        if getattr(self, "_finalized", False):
            return
        if not self.display_options.load_panels:
            self._build_panels()  # (the strips too)
            self.render()
        elif not getattr(self.display_options, "design_strips", False):
            self._build_strips()
            self.render()

    def _build_panels(self, rd=None):
        """Load panels (a selected one with its outline): shown with the plain
        model - they would veil a contour / member colours."""
        for a in self._panel_actors:
            self.renderer.RemoveActor(a)
        self._panel_actors = []
        rd = rd or self._result_display()
        _shown, fcol, contour_on = self._result_flags(rd)
        st = self.state
        tool = st.tool
        # Display Options > Load panels; a panel command shows them anyway (to pick / see them)
        panel_cmd = tool.name == "panel_load" or "panel" in tuple(getattr(tool, "picks", ()) or ())
        shown = bool(self.display_options.load_panels) or panel_cmd
        try:
            if (shown and not (contour_on or fcol)) or getattr(st, "panels", None) or panel_cmd:
                self._panel_actors = scene.build_panel_actors(
                    self.doc.model, getattr(st, "panels", None),
                    only_selected=not shown)
        except Exception as exc:
            print("panel display error:", exc)
        for a in self._panel_actors:
            self.renderer.AddActor(a)
        self._build_strips()

    # ------------------------------------------------------- design strips
    def strips_shown(self) -> bool:
        """Design strips are drawn: Display Options > Design strips, or a strip command."""
        tool = self.state.tool
        return bool(getattr(self.display_options, "design_strips", False)) or bool(getattr(tool, "shows_strips", False))

    def visible_strips(self) -> list:
        """The design strips this window shows: a plan the strips at its level (its
        tower's, unless other towers at the level are shown too), 3D all of them,
        elevations none.  Layers off in Display Options are left out."""
        m = self.doc.model
        strips = list(getattr(m, "design_strips", {}).values())
        if not strips or self.config.kind in ("xz", "yz"):
            return []
        o = self.display_options
        layers = {"A": getattr(o, "strips_layer_a", True), "B": getattr(o, "strips_layer_b", True), "Other": True}
        strips = [ds for ds in strips if layers.get(ds.layer, True) and ds.points
                  and ds.name not in getattr(self, "hidden_strips", ())]
        if self.config.kind == "plan":
            z = self.plane().value
            tol = max(m.options.merge_tolerance, 1e-6)
            strips = [ds for ds in strips if abs(float(ds.points[0][2]) - z) <= tol]
            if m.multi_tower and not self._plan_same_level() and self.config.story in m.stories:
                t = m.tower_of_story(self.config.story)
                strips = [ds for ds in strips if ds.story is None or m.tower_of_story(ds.story) == t]
        else:
            t = self.tower_filter()
            if t is not None and m.multi_tower:
                strips = [ds for ds in strips if ds.story is None or m.tower_of_story(ds.story) == t]
        return strips

    def _build_strips(self):
        for a in self._strip_actors:
            self.renderer.RemoveActor(a)
        self._strip_actors = []
        st = self.state
        sel = getattr(st, "strips", set())
        try:
            if self.strips_shown():
                self._strip_actors = scene.build_strip_actors(
                    self.doc.model, self.visible_strips(), sel,
                    labels=bool(getattr(self.display_options, "strip_labels", False)))
            elif sel:  # (hidden: a selected strip still shows where it is)
                self._strip_actors = scene.build_strip_actors(
                    self.doc.model, [ds for ds in self.visible_strips() if ds.name in sel], sel)
        except Exception as exc:  # display must never crash the app
            print("strip display error:", exc)
        for a in self._strip_actors:
            self.renderer.AddActor(a)

    def _strip_first(self) -> bool:
        """Design strips are picked before beams / columns: in a strip command, and in
        Reshape while strips are the selection."""
        st = self.state
        tool = st.tool
        return bool(getattr(tool, "shows_strips", False)) or \
            (tool.name == "reshape" and bool(getattr(st, "strips", None)) and
             not (st.frames or st.areas or st.points))

    # --------------------------------------- overlapping objects: Tab (Revit)
    CYCLE_PIXELS = 4

    def _focus_on_hover(self):
        """The window under the mouse takes the keys (Tab, Esc, typed lengths) - unless
        something the user types into or steps through with the keys has them (a form
        field, a list, the model tree)."""
        w = self.vtk_widget
        if w.hasFocus():
            return
        fw = QtWidgets.QApplication.focusWidget()
        if fw is not None:
            if isinstance(fw, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QTextEdit,
                               QtWidgets.QPlainTextEdit, QtWidgets.QAbstractItemView, QtWidgets.QComboBox)):
                return
            if fw.window() is not w.window():  # a form / another window has the keys
                return
            other = fw.parent()
            if other is not self and (getattr(other, "_typed", "") or getattr(other, "_held_second", "")):
                return  # a length being typed in another window stays there (Enter / Esc ends it)
        w.setFocus(QtCore.Qt.OtherFocusReason)

    # ---- (24 Dec 2026, Codex P2-01) the hinges of the results under the pointer
    HINGE_PIXELS = 11

    def hinges_at(self, x: float, y: float) -> list:
        """The rows of every hinge at the dot nearest display (x, y), [] off them."""
        best, rows = self.HINGE_PIXELS * (self.vtk_widget.devicePixelRatioF() or 1.0), []
        for xyz, here in getattr(self, "_hinge_places", ()):
            u, v = self._display(xyz)
            d = math.hypot(u - x, v - y)
            if d <= best:
                best, rows = d, here
        return rows

    def hinge_tip(self, x: float, y: float) -> str:
        """What the pointer tells of the hinges there: one line each."""
        rows = self.hinges_at(x, y)
        if not rows:
            return ""
        n = len(rows)
        return (f"{n} hinges here, the most severe drawn\n" if n > 1 else "") + "\n".join(
            scene.hinge_words(self.doc.model, r) for r in rows[:12]) + (f"\n+{n - 12} more" if n > 12 else "")

    def hinge_menu(self, rows, x: int, y: int):
        """Right click on a hinge of the results: each of the hinges there in Hinge Results; its member's own menu."""
        menu = QtWidgets.QMenu(self.window())
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        go = {menu.addAction("Hinge Results: " + scene.hinge_words(self.doc.model, r)): r for r in rows[:12]}
        menu.addSeparator()
        fr = rows[0]["Frame"]
        own = menu.addAction(f"Frame {fr}...")
        r = self.vtk_widget.devicePixelRatioF() or 1.0
        a = menu.exec(self.vtk_widget.mapToGlobal(QtCore.QPoint(int(x / r), int(self.vtk_widget.height() - y / r))))
        if a is own:
            self.object_menu("frame", fr, x, y)
        elif a in go:
            self.hinge_requested.emit(go[a], True)

    def hits_under(self, x: int, y: int) -> list:
        """Every object under display (x, y): the one a click picks first, then the
        others (the order Tab goes through)."""
        hits = self.pick_all(x, y)  # (only what lies in the window's plane: a plan, the joint at its level)
        first = self.pick(x, y)
        if first in hits:
            hits = [first] + [h for h in hits if h != first]
        return hits

    def _cycle_ok(self) -> bool:
        """Tab cycles the objects under the cursor where a click selects objects."""
        t = self.state.tool
        if self.state.grid_mode:
            return False
        if t.name in ("select", "select_line") or getattr(t, "picks", None) or getattr(t, "selecting", False):
            return True
        return t.name == "reshape" and getattr(t, "hot", None) is None

    def cycle_objects(self, back: bool = False) -> bool:
        """Tab (Revit): the next of the objects under the cursor is highlighted; a click
        there selects it.  Moving the mouse away starts again."""
        if not self._cycle_ok():
            return False
        x, y = getattr(self, "_last_xy", (0, 0))
        cyc = getattr(self, "_cycle", None)
        if cyc is None or abs(cyc["xy"][0] - x) > self.CYCLE_PIXELS or abs(cyc["xy"][1] - y) > self.CYCLE_PIXELS:
            hits = self.hits_under(x, y)
            if picks := getattr(self.state.tool, "picks", None):
                hits = [h for h in hits if h[0] in picks]
            cyc = {"xy": (x, y), "hits": hits, "i": 0}
        hits = cyc["hits"]
        if not hits:
            self._cycle = None
            self.state.status.emit("Tab: nothing under the cursor")
            return True
        if len(hits) == 1:
            cyc["i"] = 0
        else:
            cyc["i"] = (cyc["i"] + (-1 if back else 1)) % len(hits)
        self._cycle = cyc
        kind, name = hits[cyc["i"]]
        what = {"frame": "Frame", "area": "Shell", "point": "Joint", "panel": "Load panel",
                "strip": "Design strip"}.get(kind, kind)
        self.state.status.emit(f"{what} {name} ({cyc['i'] + 1}/{len(hits)}) - click = select it, "
                               f"Tab = next{'' if len(hits) > 1 else ' (the only object here)'}")
        self._show_cycle()
        return True

    def cycled_hit(self, x: int, y: int):
        """The object Tab highlighted, when the click is where Tab was pressed."""
        cyc = getattr(self, "_cycle", None)
        if cyc is None:
            return None
        if abs(cyc["xy"][0] - x) > self.CYCLE_PIXELS or abs(cyc["xy"][1] - y) > self.CYCLE_PIXELS:
            return None
        return cyc["hits"][cyc["i"]] if cyc["hits"] else None

    def end_cycle(self):
        if getattr(self, "_cycle", None) is not None or getattr(self, "_cycle_actors", None):
            self._cycle = None
            for a in getattr(self, "_cycle_actors", []):
                self.renderer.RemoveActor(a)
            self._cycle_actors = []
            self.render()

    def _show_cycle(self):
        for a in getattr(self, "_cycle_actors", []):
            self.renderer.RemoveActor(a)
        self._cycle_actors = []
        cyc = self._cycle
        kind, name = cyc["hits"][cyc["i"]]
        m = self.doc.model
        seg = []
        try:
            if kind == "frame" and name in m.frames:
                f = m.frames[name]
                seg = [m.points[f.point_i].xyz, m.points[f.point_j].xyz]
            elif kind == "area" and name in m.areas:
                P = [m.points[q].xyz for q in m.areas[name].points]
                for k in range(len(P)):
                    seg += [P[k], P[(k + 1) % len(P)]]
            elif kind == "panel" and name in m.panel_loads:
                P = list(m.panel_loads[name].points)
                for k in range(len(P)):
                    seg += [P[k], P[(k + 1) % len(P)]]
            elif kind == "strip" and name in m.design_strips:
                from ..design.strips import strip_outline
                ds = m.design_strips[name]
                z = float(ds.points[0][2])
                ring = [(q[0], q[1], z) for q in strip_outline(ds)]
                for k in range(len(ring)):
                    seg += [ring[k], ring[(k + 1) % len(ring)]]
                seg += [c for a, b in zip(ds.points[:-1], ds.points[1:]) for c in (a, b)]
            elif kind == "point" and name in m.points:
                p = np.array(m.points[name].xyz, float)
                r = self._world_tolerance() * 1.5
                for d in ((r, 0, 0), (0, r, 0), (0, 0, r)):
                    seg += [tuple(p - d), tuple(p + d)]
            if seg:
                act = scene._dashed_lines_actor(m, seg, scene.COLORS["preview"], 5.0)
                self._cycle_actors = [act]
                self.renderer.AddActor(act)
        except Exception as exc:  # display must never break picking
            print("cycle highlight error:", exc)
        self.render()

    def _pick_strip(self, x: float, y: float, tol: float):
        """The design strip whose centre line (or outline) passes within ``tol`` display
        pixels of (x, y) - None when strips are not shown."""
        if not self.strips_shown():
            return None
        from ..design.strips import strip_outline
        best, best_d = None, tol
        for ds in self.visible_strips():
            z = float(ds.points[0][2])
            lines = [[self._display(p) for p in ds.points]]
            ring = [self._display((q[0], q[1], z)) for q in strip_outline(ds)]
            lines.append(ring + ring[:1])
            for k, pl in enumerate(lines):
                for (ax, ay), (bx, by) in zip(pl[:-1], pl[1:]):
                    L2 = (bx - ax) ** 2 + (by - ay) ** 2
                    if L2 <= 0:
                        continue
                    t = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
                    d = math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y) + (0.5 * tol if k else 0.0)
                    if d < best_d:
                        best, best_d = ds.name, d
        return best

    def update_overlays(self):
        for a in self._overlay_actors:
            self.renderer.RemoveActor(a)
        self._overlay_actors = []
        self._hinge_places = []
        self._dirty.discard("overlays")
        st = self.state
        rd = self._result_display()
        res = self.doc.results
        extr = bool(getattr(self.display_options, "extrude", False))
        shown, fcol, contour_on = self._result_flags(rd)
        self._style_scene(rd)
        # right-click > Show local axes: the axes of those members only (all members:
        # Set Display Options > Frame local axes)
        axes_of = [n for n in getattr(self, "axes_frames", set()) if n in self.doc.model.frames]
        if axes_of and not self.display_options.local_axes:
            self._overlay_actors += scene._local_axes_actors(self.doc.model,
                                                             [self.doc.model.frames[n] for n in axes_of])
        if getattr(self.display_options, "analysis_mesh", False) and res is not None:
            # Set Display Options > Analysis mesh: the mesh the analysis used (nothing
            # before an analysis)
            try:
                fr, ar, _ = self._view_sets()
                self._overlay_actors += scene.build_mesh_actors(self.doc.model, res.am, areas=ar)
                # beams meshed on their true (offset) axis and the rigid links to their joints
                self._overlay_actors += scene.build_offset_axis_actors(self.doc.model, res.am, frames=fr)
            except Exception as exc:
                print("mesh display error:", exc)
        why_not = None
        if res is not None and rd.display_case and self.config.results:
            try:
              with scene.hinge_view(rd):  # (this window's hinge colours and step)
                # a plan / elevation window shows the results of its own plan / frame line only
                fr, ar, pt = self._view_sets()
                if rd.deformed or rd.display_mode is not None:
                    # the shell contour (if shown) is already drawn deformed: then only the frames
                    contour = rd.display_diagram in SHELL_COMPONENTS and rd.display_mode is None
                    actors, _ = scene.build_deformed_mesh_actors(self.doc.model, res, rd.display_case,
                                                                 mode=rd.display_mode, frames=fr, areas=ar,
                                                                 shells=not contour, extruded=extr,
                                                                 releases=bool(getattr(self.display_options,
                                                                                       "releases", True)))
                    if contour:
                        actors = [a for a in actors if not isinstance(a, vtk.vtkScalarBarActor)]
                    self._overlay_actors += actors
                    if rd.display_mode is None:  # hinges of a nonlinear case, coloured by state (as ETABS)
                        dots = scene.build_hinge_state_actors(self.doc.model, res, rd.display_case, _, frames=fr)
                        self._hinge_places = getattr(dots[0], "hinge_places", []) if dots else []
                        self._overlay_actors += dots
                if rd.display_diagram and rd.display_mode is None:
                    if rd.display_diagram in SHELL_COMPONENTS:
                        actors, _ = scene.build_contour_actors(self.doc.model, res, rd.display_case,
                                                               rd.display_diagram, deformed=rd.deformed, areas=ar,
                                                               extruded=extr)
                    else:
                        dfr = fr
                        if self.config.kind == "plan" and fr is not None:  # columns are seen end-on in a plan
                            dfr = {n for n in fr if self.doc.model.frames[n].type != "Column"}
                        actors, _ = scene.build_diagram_actors(
                            self.doc.model, res, rd.display_case, rd.display_diagram, frames=dfr,
                            view_normal=scene.VIEW_NORMALS.get(self.config.kind))
                    self._overlay_actors += actors
                if fcol and not rd.deformed:
                    from .result_view import frame_color_actors
                    actors = frame_color_actors(self.doc.model, res, rd.display_case, fcol, frames=fr,
                                                extruded=extr)
                    if rd.display_diagram in SHELL_COMPONENTS:  # one colour scale on screen: the contour's
                        actors = [a for a in actors if not isinstance(a, vtk.vtkScalarBarActor)]
                    self._overlay_actors += actors
                if (rd.deformed or rd.display_diagram or fcol or rd.show_reactions) and rd.display_mode is None:
                    # (24 Dec 2026, Codex P2-02: a picture of a case that did not come to its end says so)
                    part = res.partial(rd.display_case)
                    if part:
                        self._overlay_actors.append(scene._legend_text(
                            "; ".join(f"{c}: {t}" for c, t in part.items()), (0.75, 0.1, 0.1), 0.25, 0.06))
                if rd.show_reactions and rd.display_mode is None:
                    self._overlay_actors += scene.build_reaction_actors(self.doc.model, res, rd.display_case,
                                                                        points=pt)
            except Exception as exc:  # display must never crash the app
                print("overlay error:", exc)
                if getattr(exc, "code", "") == "NOT_AVAILABLE":  # a result the case does not have: said
                    why_not = str(exc)
        self._build_panels(rd)
        self._overlay_actors += self._grid_selection_actors()
        pats = self.doc.model.load_patterns
        factors = getattr(rd, "load_factors", None)
        if factors:  # a case / combination: its factors as the model defines them now
            from .load_display import current_factors
            factors = current_factors(self.doc.model, factors, getattr(rd, "load_title", "") or "")
        factors = ({p: f for p, f in factors.items() if p in pats} if factors else
                   ({rd.load_pattern: 1.0} if rd.load_pattern and rd.load_pattern in pats else None))
        if factors:
            try:
                kind = self.config.kind
                fr, ar, pt = self._view_sets()
                self._overlay_actors += scene.build_load_actors(
                    self.doc.model, factors, frames=fr, areas=ar, points=pt,
                    kinds=getattr(rd, "load_kinds", None), view=kind if kind in scene.VIEW_NORMALS else "3d",
                    level=self.plane().value if kind in scene.VIEW_NORMALS else None)
            except Exception as exc:
                print("load display error:", exc)
        gone = getattr(self, "_gone_case", None)
        if gone and getattr(rd, "display_case", None):
            self._gone_case = gone = None
        if gone:  # this window showed a case the current results do not have: said here
            self._overlay_actors.append(scene._legend_text(f"No results for case '{gone}' - choose a case", (0.8, 0.1, 0.1),
                                                           0.25, 0.02, bold=False, size=14))
        elif why_not:
            self._overlay_actors.append(scene._legend_text(why_not, (0.8, 0.1, 0.1), 0.25, 0.02, bold=False))
        for a in self._overlay_actors:
            self.renderer.AddActor(a)
        self._make_legend_room(any(isinstance(a, vtk.vtkScalarBarActor) for a in self._overlay_actors))
        self.request_render()  # (one frame for everything a command changed)

    LEGEND_ROOM = 0.07  # the model moves left by this fraction of the width when a colour scale is shown

    def _make_legend_room(self, on: bool, force: bool = False):
        """Pan the model left while a colour scale is on the right edge (and back
        when it goes), so the scale does not cover the model."""
        if on == getattr(self, "_legend_room", False) and not force:
            return
        self._legend_room = on
        w = max(self.vtk_widget.width(), 1)
        h = max(self.vtk_widget.height(), 1)
        dx = self.LEGEND_ROOM * w * (1 if on else -1)
        try:
            navigation.pan(self.renderer, w / 2, h / 2, w / 2 - dx, h / 2)
        except Exception:
            pass

    def _place_legend(self):
        """The words over the model, placed for this window's size (when it, the ViewCube or the words changed)."""
        win = self.renderer.GetRenderWindow()
        acts = [a for a in getattr(self, "_overlay_actors", ()) if getattr(a, "legend", "") or isinstance(a, vtk.vtkScalarBarActor)]
        size, dpi = tuple(self.renderer.GetSize()), win.GetDPI() if win else 72
        cube = None
        vc = getattr(self, "viewcube", None)
        if vc is not None and vc.visible and self.config.kind == "3d":
            vc.layout()
            x0, y0, _x1, _y1 = vc.ren.GetViewport()
            cube = max((1.0 - x0) * size[0], (1.0 - y0) * size[1])
        key = (size, dpi, cube, tuple(id(a) for a in acts))
        if key != getattr(self, "_legend_key", None):
            self._legend_key = key
            self._legend_boxes = scene.lay_out_legend(acts, size, dpi, cube)

    def legend_tip(self, x: float, y: float) -> str:
        """The whole legend, with its case, for the pointer over its words (pixels from the bottom left); "" elsewhere."""
        if not any(a <= x <= c and b <= y <= d for a, b, c, d in getattr(self, "_legend_boxes", ())):
            return ""
        case = getattr(self._result_display(), "display_case", None)
        return "\n".join(([f"Case {case}"] if case else []) + [a.words for a in self._overlay_actors if getattr(a, "legend", "")])

    def _view_sets(self):
        """(frames, areas, points) this window shows - its story plan or frame line,
        without the objects made invisible - or (None, None, None) for everything."""
        kind = self.config.kind
        vis = scene.visible_sets(self.doc.model, self.config.story if kind == "plan" else None, self._scene_plane(),
                                 tower=self.tower_filter() if hasattr(self, "tower_filter") else None,
                                 same_level=bool(getattr(self.config, "same_level", True)))
        hf, ha, hp = self.hidden_now()
        if vis is None:
            if not (hf or ha or hp):
                return None, None, None
            m = self.doc.model
            vis = (set(m.frames), set(m.areas), set(m.points))
        fr, ar, pt = vis
        return fr - hf, ar - ha, pt - hp

    def _world_per_px(self) -> float:
        cam = self.renderer.GetActiveCamera()
        h = max(1, self.renderer.GetSize()[1] or self.vtk_widget.height())
        if cam.GetParallelProjection():
            return 2.0 * cam.GetParallelScale() / h
        return 2.0 * cam.GetDistance() * math.tan(math.radians(cam.GetViewAngle()) / 2.0) / h

    def _screen_dashes(self):
        """Before every frame: the dashed lines' dashes at their pixel size for this zoom (and
        the texts of the references at the sizes that can be read)."""
        for actor in getattr(self, "_overlay_actors", ()):
            if isinstance(actor, vtk.vtkScalarBarActor):
                win = self.renderer.GetRenderWindow()
                if win:
                    scene.fit_legend_width(actor, self.renderer.GetSize()[0], win.GetDPI())
        self._place_legend()
        wpp = self._world_per_px()
        self._text_sizes(wpp)
        acts = self.renderer.GetActors()
        acts.InitTraversal()
        for _ in range(acts.GetNumberOfItems()):
            a = acts.GetNextActor()
            t = a.GetTexture() if a is not None else None
            if t is not None and t.GetObjectName() == scene.SCREEN_DASH:
                scene.set_dash_scale(t, wpp)

    def render(self):
        """Draw now (synchronous).  Navigation asks for frames with request_render()."""
        self._frame_pending = False
        t = getattr(self, "_frame_timer", None)
        if t is not None and t.isActive():
            t.stop()
        if getattr(self, "_finalized", False):
            return  # the program is closing: the native window / GL context is gone
        self._last_frame_t = time.perf_counter()
        if self.isVisible() or not self._camera_set:
            cube = getattr(self, "viewcube", None)
            if cube is not None:
                show = self.config.kind == "3d"
                if show != cube.visible:
                    cube.set_visible(show)
                cube.sync()
            self._apply_clipping()
            if getattr(self, "_cut_box", None) is not None and self._cut_box.active:
                self._cut_box.sync_camera()
            self.vtk_widget.GetRenderWindow().Render()

    # ------------------------------------------------- frame scheduling
    # Navigation (drag, wheel, keys, ViewCube, camera animation) changes the camera on
    # every event, in order, but asks for a frame with request_render(): at most one
    # frame is pending per window, drawn on this window's GUI-thread timer no sooner
    # than FRAME_BUDGET_MS after the previous one.  A burst of events is drawn once
    # with the final camera instead of once per intermediate state.  The timer is
    # never restarted by later requests (no starvation), and a request left waiting
    # for more than STARVE_MS (an event loop flooded with input) is drawn at once.
    FRAME_BUDGET_MS = 16
    STARVE_MS = 50

    def request_render(self):
        if getattr(self, "_finalized", False):
            return
        now = time.perf_counter()
        if getattr(self, "_frame_pending", False):
            if (now - self._pending_since) * 1000.0 >= self.STARVE_MS:
                self.render()
            return
        self._frame_pending, self._pending_since = True, now
        t = getattr(self, "_frame_timer", None)
        if t is None:
            t = self._frame_timer = QtCore.QTimer(self)
            t.setSingleShot(True)
            t.setTimerType(QtCore.Qt.PreciseTimer)
            t.timeout.connect(self._frame_due)
        since = (now - getattr(self, "_last_frame_t", 0.0)) * 1000.0
        t.start(int(max(0.0, min(self.FRAME_BUDGET_MS, self.FRAME_BUDGET_MS - since))))

    def _frame_due(self):
        if getattr(self, "_frame_pending", False):
            self.render()

    def flush_render(self):
        """Draw the pending frame now (end of a navigation, before a picture is taken)."""
        if getattr(self, "_frame_pending", False):
            self.render()

    @property
    def frame_pending(self) -> bool:
        return bool(getattr(self, "_frame_pending", False))

    # --------------------------------------------- interaction lifecycle
    # Every way of moving the view goes through begin_interaction / end_interaction
    # (reasons: "drag", "cube", "wheel", "keys", "animate"): while any is active,
    # windows with many labels hide them; when the last ends the labels come back and
    # the final frame is drawn at full quality.  Wheel and key steps have no release,
    # so they end after a short pause (pulse_interaction).
    WHEEL_LABEL_IDLE_MS = 180  # labels hidden while the wheel turns come back after this pause

    def begin_interaction(self, reason: str):
        act = self.__dict__.setdefault("_interactions", set())
        act.add(reason)
        self._drag_labels(True)

    def end_interaction(self, reason: str):
        act = self.__dict__.setdefault("_interactions", set())
        act.discard(reason)
        t = getattr(self, "_idle_timers", {}).get(reason)
        if t is not None:
            t.stop()
        if not act:
            self._drag_labels(False)  # (draws when it shows labels again)
            self.flush_render()

    def end_all_interactions(self):
        """Back to the full picture now (Esc, a picture or export, closing)."""
        for reason in list(getattr(self, "_interactions", ())):
            self.end_interaction(reason)
        self.camera_animator.stop()
        self.flush_render()

    @property
    def interacting(self) -> bool:
        return bool(getattr(self, "_interactions", None))

    def pulse_interaction(self, reason: str):
        """An interaction without a release (a wheel notch, an arrow key): it ends
        WHEEL_LABEL_IDLE_MS after the last step."""
        self.begin_interaction(reason)
        timers = self.__dict__.setdefault("_idle_timers", {})
        t = timers.get(reason)
        if t is None:
            t = timers[reason] = QtCore.QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(lambda r=reason: self.end_interaction(r))
        t.setInterval(int(self.WHEEL_LABEL_IDLE_MS))
        t.start()  # (restarting only delays the label restore, never a frame)

    # ----------------------------------------------------------- viewcube
    def _viewcube_pick(self, key):
        from .viewcube import describe, view_for
        d, up = view_for(key)
        self.camera_animator.go(d, up, animate=self.isVisible())
        self.state.status.emit(f"View: {describe(key)}")

    def view_from(self, key, animate: bool = False):
        """Turn the 3D camera to a ViewCube piece (e.g. (0, -1, 0) = Front, (1, -1, 1) = iso)."""
        from .viewcube import view_for
        d, up = view_for(tuple(int(v) for v in key))
        self.camera_animator.go(d, up, animate=animate)

    def _cube_event(self, kind: str, x: int, y: int) -> bool:
        """Mouse events over the ViewCube (3D windows); True when the cube took the event."""
        cube = self.viewcube
        if self.config.kind != "3d" or not cube.visible:
            return False
        if kind == "press":
            if not cube.contains(x, y):
                return False
            self._cube_press, self._cube_moved = (x, y), False
            return True
        if kind == "move":
            if self._cube_press is not None:
                lx, ly = self._cube_press
                if self._cube_moved or abs(x - lx) > 3 or abs(y - ly) > 3:
                    if not self._cube_moved:
                        self.begin_interaction("cube")
                    self._cube_moved = True
                    navigation.orbit(self.renderer, (x - lx) * navigation.ROTATE_DEG_PER_PIXEL * 1.5,
                                     -(y - ly) * navigation.ROTATE_DEG_PER_PIXEL * 1.5)
                    self._cube_press = (x, y)
                    self.request_render()
                return True
            changed = cube.hover(x, y)
            if changed:
                self.request_render()
            if cube.contains(x, y):
                self.vtk_widget.setToolTip("ViewCube: click a face, edge or corner for that view; drag to rotate")
                return True
            self.vtk_widget.setToolTip("")
            return False
        if kind == "release":
            if self._cube_press is None:
                return False
            moved, self._cube_press = self._cube_moved, None
            self._cube_moved = False
            if moved:
                self.end_interaction("cube")
            else:
                cube.click(x, y)
            return True
        return False

    # ------------------------------------------------------------- camera
    def apply_camera(self):
        kind = self.config.kind
        scene.set_view(self.renderer, {"plan": "plan", "xz": "xz", "yz": "yz"}.get(kind, "3d"))
        cam = self.renderer.GetActiveCamera()
        p = self.plane()
        fx, fy, fz = cam.GetFocalPoint()
        if kind == "plan":
            cam.SetFocalPoint(fx, fy, p.value)
            cam.SetPosition(fx, fy, p.value + 1000.0 * max(scene.model_extent(self.doc.model), 1.0))
        elif kind == "xz":
            cam.SetFocalPoint(fx, p.value, fz)
            cam.SetPosition(fx, p.value - 1000.0 * max(scene.model_extent(self.doc.model), 1.0), fz)
        elif kind == "yz":
            cam.SetFocalPoint(p.value, fy, fz)
            cam.SetPosition(p.value + 1000.0 * max(scene.model_extent(self.doc.model), 1.0), fy, fz)
        self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        if kind != "3d":
            cam.Zoom(1.1)
        self._camera_set = True
        if getattr(self, "_legend_room", False):  # ResetCamera centred the model again
            self._legend_room = False
            self._make_legend_room(True)
        self.render()

    def fit(self):
        lim = self.view_limits
        if lim is not None and lim.active():  # (the part of the building shown)
            b = list(self.renderer.ComputeVisiblePropBounds())
            for k, (lo, hi) in enumerate(lim.bounds()):
                b[2 * k] = max(b[2 * k], lo)
                b[2 * k + 1] = min(b[2 * k + 1], hi)
            if all(b[2 * k] <= b[2 * k + 1] for k in range(3)):
                self.renderer.ResetCamera(*b)
            else:
                self.renderer.ResetCamera()
        else:
            self.renderer.ResetCamera()
        self._fit_references()
        if getattr(self, "_legend_room", False):
            self._legend_room = False
            self._make_legend_room(True)
        self.render()

    # ------------------------------------------------------- locate an object
    FLASH_COUNT = 6  # on/off toggles
    FLASH_MS = 260
    FLASH_DOT_PX = 14  # end dots of the flash, constant on screen
    FLASH_RGB = (1.0, 0.1, 0.65)  # magenta: unlike the selection blue and every object colour

    def shows_points(self, X) -> bool:
        """Would these coordinates be drawn in this window (its plan story /
        elevation plane, or always in 3-D)?"""
        kind = self.config.kind
        if kind == "3d":
            return True
        m = self.doc.model
        tol = max(m.options.merge_tolerance, 1e-6) * 10
        X = np.atleast_2d(np.asarray(X, float))
        if kind == "plan":  # on the level, or a column / wall of the story below it
            zs = float(self.plane().value)
            story = m.stories.get(self.config.story) if self.config.story else None
            below = m.story_below(story.name) if story is not None else None
            z0 = below.elevation if below is not None else zs
            z = X[:, 2]
            return bool(np.any(np.abs(z - zs) <= tol) and np.all((z <= zs + tol) & (z >= z0 - tol)))
        pl = self.plane()
        return all(pl.contains(tuple(x), tol) for x in X)

    def go_to_objects(self, X, story: Optional[str] = None) -> bool:
        """Turn this window to where the points ``X`` are: a plan to ``story`` (their story),
        an elevation to the plane that holds them all - on a grid line when one is there, else
        at their ordinate (the window's own direction first; a beam along the other direction
        turns it); a 3-D window stays.  Whether it shows them now."""
        kind = self.config.kind
        X = np.atleast_2d(np.asarray(X, float))
        if kind == "plan":
            if story and self.config.story != story and not self.shows_points(X):
                self.set_story(story)
        elif kind in ("xz", "yz") and not self.shows_points(X):
            m = self.doc.model
            tol = max(m.options.merge_tolerance, 1e-6) * 10
            fits = []
            if np.ptp(X[:, 1]) <= tol:
                fits.append(("xz", float(X[:, 1].mean())))
            if np.ptp(X[:, 0]) <= tol:
                fits.append(("yz", float(X[:, 0].mean())))
            if fits:
                new_kind, value = next((f for f in fits if f[0] == kind), fits[0])
                old = self.config.kind
                self.config.kind = new_kind  # (the grid lines of that direction)
                grid = next((n for n, _lab, v in self._elevation_lines() if abs(v - value) <= tol), None)
                self.config.kind = old
                self.set_view(new_kind, grid=grid, ordinate=None if grid else value)
        return self.shows_points(X)

    def zoom_to(self, X, margin: float = 0.6):
        """Zoom this window onto the coordinates (keeps the view direction)."""
        X = np.atleast_2d(np.asarray(X, float))
        cam = self.renderer.GetActiveCamera()
        c = (X.min(axis=0) + X.max(axis=0)) / 2
        up = np.array(cam.GetViewUp(), float)
        dop = np.array(cam.GetDirectionOfProjection(), float)
        right = np.cross(dop, up)
        right /= np.linalg.norm(right) or 1.0
        up = np.cross(right, dop)
        D = X - c
        w = float(np.ptp(D @ right)) if len(X) > 1 else 0.0
        h = float(np.ptp(D @ up)) if len(X) > 1 else 0.0
        size = max(w, h, scene.model_extent(self.doc.model) * 0.08) * (1 + 2 * margin)
        width_px, height_px = max(self.vtk_widget.width(), 1), max(self.vtk_widget.height(), 1)
        aspect = width_px / height_px
        half = max(h * (1 + 2 * margin), size / aspect if w >= h else 0.0, size * 0.5) / 2
        half = max(half, (w * (1 + 2 * margin)) / aspect / 2)
        dist = float(np.linalg.norm(np.subtract(cam.GetPosition(), cam.GetFocalPoint()))) or 1.0
        cam.SetFocalPoint(*c)
        if cam.GetParallelProjection():
            cam.SetPosition(*(c - dop * dist))
            cam.SetParallelScale(half)
        else:  # perspective: back off so the object fills about half the window
            d = half / math.tan(math.radians(cam.GetViewAngle()) / 2)
            cam.SetPosition(*(c - dop * d))
        self.renderer.ResetCameraClippingRange()
        self.render()

    def flash(self, X, closed: bool = False):
        """Blink a bright outline on the object so it is easy to find."""
        self._stop_flash()
        X = np.atleast_2d(np.asarray(X, float))
        rgb = self.FLASH_RGB
        actors = []
        if len(X) >= 2:
            pts = vtk.vtkPoints()
            for x in X:
                pts.InsertNextPoint(*x)
            line = vtk.vtkPolyLine()
            idx = list(range(len(X))) + ([0] if closed and len(X) > 2 else [])
            line.GetPointIds().SetNumberOfIds(len(idx))
            for k, i in enumerate(idx):
                line.GetPointIds().SetId(k, i)
            cells = vtk.vtkCellArray()
            cells.InsertNextCell(line)
            poly = vtk.vtkPolyData()
            poly.SetPoints(pts)
            poly.SetLines(cells)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(poly)
            a = vtk.vtkActor()
            a.SetMapper(mapper)
            a.GetProperty().SetColor(*rgb)
            a.GetProperty().SetLineWidth(7)
            a.GetProperty().SetLighting(False)
            a.GetProperty().RenderLinesAsTubesOn()
            actors.append(a)
        # end / corner dots of a fixed size on the screen: a radius tied to the model
        # size became a ball metres across on a tall building, filling the window
        # once the camera zoomed onto a short member
        pts = vtk.vtkPoints()
        verts = vtk.vtkCellArray()
        for k, x in enumerate(X):
            pts.InsertNextPoint(*x)
            verts.InsertNextCell(1)
            verts.InsertCellPoint(k)
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetVerts(verts)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        a = vtk.vtkActor()
        a.SetMapper(mapper)
        a.GetProperty().SetColor(*rgb)
        a.GetProperty().SetPointSize(self.FLASH_DOT_PX)
        a.GetProperty().RenderPointsAsSpheresOn()
        actors.append(a)
        for a in actors:
            self.renderer.AddActor(a)
        self._flash_actors = actors
        self._flash_left = self.FLASH_COUNT
        timer = QtCore.QTimer(self)
        timer.setInterval(self.FLASH_MS)
        timer.timeout.connect(self._flash_tick)
        self._flash_timer = timer
        timer.start()
        self.render()

    def _flash_tick(self):
        self._flash_left -= 1
        if self._flash_left <= 0:
            self._stop_flash()
            return
        on = self._flash_left % 2 == 0
        for a in self._flash_actors:
            a.SetVisibility(on)
        self.render()

    def _stop_flash(self):
        t = getattr(self, "_flash_timer", None)
        if t is not None:
            t.stop()
            self._flash_timer = None
        for a in getattr(self, "_flash_actors", []):
            self.renderer.RemoveActor(a)
        had = bool(getattr(self, "_flash_actors", []))
        self._flash_actors = []
        if had:
            self.render()

    # ---------------------------------------------------------- geometry
    def _world_tolerance(self) -> float:
        """World size of PICK_PIXELS (logical, device-independent pixels) at the focal
        plane: the logical height of the widget, so it is the same on every display
        scaling - like the snap aperture (D16)."""
        cam = self.renderer.GetActiveCamera()
        h = self.vtk_widget.height() or 1
        if cam.GetParallelProjection():
            return 2.0 * cam.GetParallelScale() / h * self.PICK_PIXELS
        d = float(np.linalg.norm(np.subtract(cam.GetPosition(), cam.GetFocalPoint())))
        return 2.0 * d * math.tan(math.radians(cam.GetViewAngle()) / 2) / h * self.PICK_PIXELS

    def _sync_aspect(self):
        """World <-> screen conversions use the renderer's aspect ratio from its last
        render; after a resize without a render (a panel shown, the palette flowing into
        two columns, the splitter moved) it is stale, and every snap, pick and marker would
        be computed for the old shape of the window: the click landing beside the joint
        the cursor is on.  Recompute it from the window's current size first."""
        try:
            self.renderer.ComputeAspect()
        except Exception:
            pass

    def _display(self, xyz) -> Tuple[float, float]:
        self._sync_aspect()
        self.renderer.SetWorldPoint(xyz[0], xyz[1], xyz[2], 1.0)
        self.renderer.WorldToDisplay()
        d = self.renderer.GetDisplayPoint()
        return d[0], d[1]

    def _ray(self, x: int, y: int):
        ren = self.renderer
        self._sync_aspect()
        ren.SetDisplayPoint(x, y, 0.0)
        ren.DisplayToWorld()
        w0 = ren.GetWorldPoint()
        p0 = np.array(w0[:3], float) / (w0[3] or 1.0)
        ren.SetDisplayPoint(x, y, 1.0)
        ren.DisplayToWorld()
        w1 = ren.GetWorldPoint()
        p1 = np.array(w1[:3], float) / (w1[3] or 1.0)
        return p0, p1 - p0

    def _plane_point(self, x: int, y: int) -> Optional[Tuple[float, float, float]]:
        """Intersect the view ray through display (x, y) with the drawing plane."""
        pl = self.plane()
        if pl.kind == "3d":
            return None
        p0, d = self._ray(x, y)
        k = {"plan": 2, "xz": 1, "yz": 0}[pl.kind]
        if abs(d[k]) < 1e-12:
            return None
        t = (pl.value - p0[k]) / d[k]
        p = p0 + t * d
        p[k] = pl.value
        return float(p[0]), float(p[1]), float(p[2])

    def _dpr(self) -> float:
        return view_dpr(self)

    def _snap_objects(self):
        return view_snap_objects(self)

    def _snap_engine(self, x: int, y: int):
        from .snap import SnapEngine, reference_lines_for
        from .tools import plane_band
        st = self.state
        pl = self.plane()
        prev = st.tool.points[-1] if getattr(st.tool, "points", None) else None
        refs = ()
        o = self.display_options
        if st.snap.reference and getattr(o, "reference_lines", False):
            refs = reference_lines_for(self.doc.model, pl, (o.reference_x, o.reference_y, o.reference_z))
        depth = near = None
        cam = self.renderer.GetActiveCamera()
        if pl.kind == "3d":
            eye = np.asarray(cam.GetPosition(), float)
            dop = np.asarray(cam.GetDirectionOfProjection(), float)
            depth = lambda xyz: float(np.dot(np.asarray(xyz, float) - eye, dop))  # noqa: E731
            # behind the eye / in front of the near clipping plane: not a target (perspective
            # would mirror it onto the screen)
            near = max(float(cam.GetClippingRange()[0]), 0.0) if not cam.GetParallelProjection() else None
        m = self.doc.model
        eng = SnapEngine(m, pl, st.snap, self._display, self._plane_point, prev,
                         max(m.options.merge_tolerance, 1e-6), refs, depth=depth,
                         objects=view_snap_objects(self), near=near, px_scale=view_dpr(self),
                         plane_tol=plane_band(m),
                         tower=self.window_tower() if hasattr(self, "window_tower") else None,
                         same_level=bool(getattr(self.config, "same_level", True)))
        eng.override = getattr(st, "snap_override", None)
        cut_of = getattr(self, "_cut_clip", None)  # (a stand-in window of the tests has none)
        clip = cut_of() if (cut_of is not None and pl.kind == "3d") else None
        eng.keep = clip.inside if clip is not None else None  # (nothing snapped in the part cut away)
        refs_of = getattr(self, "reference_snapper", None)  # CAD references of this window
        eng.cad = refs_of() if refs_of is not None and pl.kind != "3d" else None
        # large models: the view's snap targets are listed once (until the model or what the
        # window shows changes) and only those near the cursor are tested (see SnapEngine)
        many_fn = getattr(self, "_display_many_fn", None)
        many = many_fn(near) if many_fn is not None else None
        if many is None:  # (not a model window, or its projection is not the plain camera matrix)
            return eng
        objs = eng.objects
        sig = (id(m), getattr(self, "_doc_serial", 0), len(m.points), len(m.frames), len(m.areas),
               pl.kind, float(pl.value), pl.story, repr(eng.gmodel is m), repr(self.window_tower() if hasattr(
                   self, "window_tower") else None), bool(getattr(self.config, "same_level", True)),
               tuple(None if q is None else (len(q), hash(frozenset(q))) for q in objs),
               tuple((tuple(a), tuple(b)) for a, b in refs), float(eng.plane_tol))
        cache = getattr(self, "_snap_cache", None)
        if cache is None or cache.get("sig") != sig:
            cache = self._snap_cache = {"sig": sig}
        eng.cache = cache
        eng.project_many = many
        return eng

    def _display_many_fn(self, near):
        """World points -> display, many at once (the camera's own matrix): the function
        the snap engine culls with, or None when it does not reproduce the renderer's own
        projection here (checked on three points each time)."""
        try:
            self._sync_aspect()
            ren = self.renderer
            cam = ren.GetActiveCamera()
            M = cam.GetCompositeProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1.0, 1.0)
            T = np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)], float)
            sx, sy = ren.GetRenderWindow().GetSize()
            v0, v1, v2, v3 = ren.GetViewport()
            parallel = bool(cam.GetParallelProjection())
        except Exception:
            return None
        if sx <= 0 or sy <= 0 or not np.all(np.isfinite(T)):
            return None

        def many(X):
            X = np.asarray(X, float).reshape(-1, 3)
            H = X @ T[:, :3].T + T[:, 3]
            w = H[:, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                px = (H[:, 0] / w + 1.0) * (sx * (v2 - v0)) / 2.0 + sx * v0
                py = (H[:, 1] / w + 1.0) * (sy * (v3 - v1)) / 2.0 + sy * v1
            if parallel or near is None:
                ok = w > 0.0 if not parallel else np.ones(len(X), bool)
            else:
                ok = w > max(near, 0.0) * 1.001 + 1e-12
            return np.column_stack([px, py]), ok & np.isfinite(px) & np.isfinite(py)

        # the three points of a check: the focal point and two points off it
        f = np.asarray(cam.GetFocalPoint(), float)
        r = max(float(cam.GetParallelScale()) if parallel else float(cam.GetDistance()) * 0.2, 1e-6)
        up = np.asarray(cam.GetViewUp(), float)
        side = np.cross(np.asarray(cam.GetDirectionOfProjection(), float), up)
        probe = np.array([f, f + 0.37 * r * up, f + 0.53 * r * side - 0.21 * r * up])
        P, ok = many(probe)
        for q, pq, k in zip(probe, P, ok):
            if not k or np.max(np.abs(np.subtract(self._display(q), pq))) > 1e-3:
                return None
        return many

    def _snapped(self, x: int, y: int):
        """(point, SnapHit) on the drawing plane for display (x, y).

        All enabled snap types compete; the N key cycles through the hits inside
        the tolerance (``_snap_index``).  Without a hit the free cursor point on
        the plane is used (none in 3D views, or with *Draw Using Snap Only*)."""
        from .snap import SnapHit, SnapResolution
        st = self.state
        pl = self.plane()
        tool = st.tool
        # hovering is read-only: a command with picked points keeps its plane (and its
        # points) when the cursor passes over another window; the plane changes when a
        # point is clicked there (D06)
        if not getattr(tool, "points", None):
            tool.set_plane(pl, view=self)
            tool.tolerance = self._world_tolerance() * 2.0
        eng = self._snap_engine(x, y)
        hits = eng.find(x, y)
        self._snap_hits = hits
        hit, where = None, ""
        if hits:
            # the candidate chosen with N stays chosen while it is under the cursor (D04)
            idx = self._snap_index % len(hits)
            pick = getattr(self, "_snap_pick", None)
            if pick is not None:
                j = next((k for k, h in enumerate(hits) if _hit_key(h) == pick), None)
                if j is None:
                    self._snap_pick, idx = None, 0
                else:
                    idx = j
            self._snap_index = idx
            if idx or pick is not None:
                self._snap_pick = _hit_key(hits[idx])
            hit = eng.apply_increments(hits[idx])  # increments on lines / tracking too (D10)
        else:
            self._snap_pick, self._snap_index = None, 0  # left the candidates: the N choice ends
        if not hits and not st.snap.snap_only:
            if pl.kind == "3d":
                xyz, where = view_work_plane_point(self, x, y)
            else:
                xyz = self._plane_point(x, y)
                if xyz is not None:
                    where = {"plan": f"plane Z = {xyz[2]:g}", "xz": f"plane Y = {xyz[1]:g}",
                             "yz": f"plane X = {xyz[0]:g}"}[pl.kind]
            if xyz is not None:
                hit = eng.apply_increments(SnapHit(tuple(xyz), "free"))
        if hit is None:
            self._resolution = SnapResolution(pl.kind, (float(x), float(y)), None, "none", None, float("inf"),
                                              candidates=len(hits))
            return None, None
        err = float(np.linalg.norm(np.subtract(self._display(hit.xyz), (x, y))))
        self._resolution = SnapResolution(pl.kind, (float(x), float(y)), tuple(hit.xyz), hit.kind, hit.target, err,
                                          depth=eng.depth(hit.xyz) if eng.depth else None,
                                          candidates=len(hits), index=self._snap_index if hits else 0,
                                          plane=where)
        return hit.xyz, hit

    def _work_plane_point(self, x: int, y: int):
        return view_work_plane_point(self, x, y)

    # ------------------------------------------------------------- events
    def _on_left_press(self, obj, event):
        self.activate()
        x, y = self.interactor.GetEventPosition()
        if self._cube_event("press", x, y):
            return
        cb = getattr(self, "_cut_box", None)  # (made when the 3-D Cut Box is first used)
        if cb is not None and cb.active and cb.press(x, y):  # 3-D Cut Box: a face's handle
            return
        mode = getattr(self.state, "nav_mode", None)
        hot_reshape = self.state.tool.name == "reshape" and getattr(self.state.tool, "hot", None) is not None
        if (self.interactor.GetShiftKey() and not hot_reshape) or mode in ("rotate", "pan", "zoom_window"):
            # Shift + left drag rotates the 3D view in every tool; toolbar navigation modes
            kind = {"rotate": "orbit", "pan": "pan", "zoom_window": "zoom_window"}.get(mode, "orbit")
            self._start_nav(kind, x, y)
            return
        st = self.state
        if self.DIRECT_EDIT and st.tool.name == "select" and not self.interactor.GetShiftKey():
            # CAD direct editing: drag a grip (joint of the selection) or the selection itself
            grip = self._grip_at(x, y)
            if grip is not None or (st.count and self._on_selection(x, y)):
                if grip is not None:
                    base = self.doc.model.points[grip].xyz
                else:
                    base, _ = self._snapped(x, y)
                    if base is None:
                        base = self._plane_point(x, y)
                if base is not None:
                    self._drag = {"mode": "grip" if grip else "move", "grip": grip, "base": tuple(base),
                                  "start": (x, y), "moved": False}
                    self._press = (x, y)
                    self._dragging = False
                    return
        if st.tool.name == "reshape" and not getattr(st.tool, "selecting", False) and st.tool.hot is None:
            # Reshape: press on a grip and drag it (or click it, then click the new place);
            # elsewhere a click / window selects, so the next object is picked in the command
            if self.config.kind not in st.tool.views:
                return
            grip = self._reshape_grip_at(x, y)
            if grip is None:
                self._press = (x, y)  # released: click / window selection (Ctrl = add)
                self._dragging = False
                return
            from .reshape import HOVER
            if grip[0] == HOVER:  # the grip of the object under the cursor: select it and drag
                grip = st.tool.adopt(grip, add=bool(self.interactor.GetControlKey()))
            st.tool.set_plane(self.plane(), view=self)
            st.tool.tolerance = self._world_tolerance() * 2.0
            if st.tool.pick_grip(grip):
                self._press = (x, y)
                self._reshape_drag = True
                self._dragging = False
                self._draw_grips()
                self._update_preview(x, y)
            return
        if getattr(st.tool, "grid_selecting", False):  # Grid Mode select: grid lines only
            if self.config.kind not in st.tool.views:
                st.status.emit("Grid Mode: edit the grid lines in a plan window")
                return
            # a bubble, or a selected line: drag it to move the line
            hit = self.grid_bubble_under(x, y)
            on_line = self.grid_line_under(x, y)
            if hit is None and on_line in st.grid_sel:
                hit = on_line
            if hit is not None and self.interactor.GetRepeatCount() == 0:
                self._grid_drag = {"system": hit[0], "name": hit[1], "moved": False, "xy": None}
            self._press = (x, y)
            self._dragging = False
            return
        if st.tool.name in ("select", "select_line") or getattr(st.tool, "picks", None) \
                or getattr(st.tool, "selecting", False):
            # select tools, load commands picking their objects, and modify commands asking
            # for their objects (click or window)
            self._press = (x, y)
            self._dragging = False
            return
        if getattr(st.tool, "picks_grids", False):  # Offset Grid Line: click a grid line
            if self.config.kind not in st.tool.views:
                st.status.emit(f"{st.tool.title} works in plan windows")
                return
            st.tool.set_plane(self.plane(), view=self)
            cursor = self._snapped(x, y)[0] if getattr(st.tool, "wants_snap", False) else None
            cursor = cursor if cursor is not None else self._plane_point(x, y)
            try:
                st.tool.grid_click(self.grid_line_under(x, y), None if cursor is None else (cursor[0], cursor[1]))
            except Exception as exc:
                st.report(exc)
            st.update_hint()
            self._update_preview(x, y)
            return
        if getattr(st.tool, "picks_frames", False):  # Trim / Extend / Offset: click a frame
            if self.config.kind not in st.tool.views:
                st.status.emit(f"{st.tool.title} works in plan and elevation windows")
                return
            st.tool.set_plane(self.plane(), view=self)
            cursor = self._plane_point(x, y)
            try:
                st.tool.frame_click(self._frame_under(x, y), cursor)
            except Exception as exc:
                st.report(exc)
            st.update_hint()
            self._update_preview(x, y)
            return
        if self.config.kind not in st.tool.views:
            st.status.emit(f"{st.tool.name.replace('_', ' ').title()} works in "
                           f"{', '.join(v.upper() if v != 'plan' else 'plan' for v in st.tool.views)} views")
            return
        # the window clicked in becomes the command's window: its plane is used from now
        # on (a straight chain goes on across windows; polygons / arcs start again)
        st.tool.set_plane(self.plane(), view=self)
        st.tool.tolerance = self._world_tolerance() * 2.0
        pt, snap = self._snapped(x, y)
        if pt is None:
            st.status.emit("3D: a click must land on something - a joint, a line or a grid point (the snap "
                           "marker shows it). Or type x,y,z + Enter, or set '3D: point off the snaps' to a "
                           "work plane in Properties of Object")
            return
        try:
            if self.interactor.GetRepeatCount() > 0:
                done = st.tool.double_click(pt)
            else:
                done = st.tool.click(pt, snap)
            st.snap_override = None  # a one-shot snap is used up by the point
            self._snap_pick, self._snap_index = None, 0
            self.drop_reference(redraw=False)
            self._held_second = ""
        except Exception as exc:
            st.report(exc)
            st.tool.cancel()
            self._clear_preview()
            self.render()
            return
        st.update_hint()
        self._update_preview(x, y)
        self._check_pending_panel()

    def _near_grid_point_unsnapped(self, p) -> bool:
        """The cursor is at a grid intersection but grid snapping is switched off (the
        status bar GRID button turns grid snapping off, not the grid display)."""
        o = self.state.snap
        if o.grid and o.osnap:
            return False
        try:
            from .tools import grid_ordinates
            xs, ys = grid_ordinates(self.doc.model)
            if not xs or not ys or self._last_xy is None:
                return False
            cx, cy = self._last_xy
            tol = 12.0 * view_dpr(self)
            for x in xs:
                for y in ys:
                    dx, dy = self._display((x, y, p[2]))
                    if abs(dx - cx) <= tol and abs(dy - cy) <= tol:
                        return True
        except Exception:
            return False
        return False

    def _check_pending_panel(self):
        tool = self.state.tool
        pending = getattr(tool, "pending", None)
        if pending:
            tool.pending = None
            self._clear_preview()
            self.render()
            self.panel_requested.emit(list(pending))

    def _on_left_release(self, obj, event):
        x0, y0 = self.interactor.GetEventPosition()
        if self._cube_event("release", x0, y0):
            return
        cb = getattr(self, "_cut_box", None)
        if cb is not None and cb.release():
            return
        if self._nav is not None:
            self._end_nav()
            return
        st = self.state
        if getattr(self, "_reshape_drag", False):
            self._reshape_drag = False
            p0, self._press = self._press, None
            x, y = self.interactor.GetEventPosition()
            tool = st.tool
            if tool.name == "reshape" and tool.hot is not None and p0 is not None and \
                    (self._dragging or abs(x - p0[0]) > 4 or abs(y - p0[1]) > 4):
                tool.shift_lock = bool(self.interactor.GetShiftKey())
                pt, snap = self._snapped(x, y)
                if pt is not None:
                    try:
                        tool.click(pt, snap)
                    except Exception as exc:
                        st.report(exc)
                        tool.cancel()
                    st.snap_override = None
                    self._typed = ""
            self._dragging = False
            st.update_hint()
            self._draw_grips()
            self._update_preview(x, y)
            return
        gd = getattr(self, "_grid_drag", None)
        if gd is not None and gd["moved"]:
            self._grid_drag = None
            self._press = None
            self._dragging = False
            self._clear_preview()
            if gd["xy"] is not None:
                self._grid_drag_apply(gd)
            self.render()
            return
        self._grid_drag = None
        if getattr(st.tool, "grid_selecting", False) and self._press is not None:
            x, y = self.interactor.GetEventPosition()
            p0, self._press = self._press, None
            ctrl = bool(self.interactor.GetControlKey())
            if self._rubber.hide():
                self.render()
            if self._dragging:
                from .grid_tools import lines_in_box
                self._dragging = False
                keys = lines_in_box(self.doc.model, lambda u, v: self._display((u, v, self.plane().value)),
                                    (p0, (x, y)), crossing=x < p0[0], story=self.config.story,
                                    tower=self.window_tower())
                st.set_grid_selection((st.grid_sel | set(keys)) if ctrl else keys)
            else:
                hit = self.grid_line_under(x, y)
                if self.interactor.GetRepeatCount() > 0 and hit is not None:  # double-click: properties
                    st.set_grid_selection([hit])
                    opener = getattr(self.window(), "grid_line_properties", None)
                    if callable(opener):
                        opener(hit)
                elif hit is not None:
                    st.toggle_grid(hit, add=ctrl)
                elif not ctrl:
                    st.set_grid_selection(())
            return
        if self._press is None:
            return
        x, y = self.interactor.GetEventPosition()
        ctrl = bool(self.interactor.GetControlKey())
        p0 = self._press
        self._press = None
        if self._drag is not None:
            if self._drag_finish(x, y):
                self._dragging = False
                return
            self._dragging = False  # a click on the selection without dragging: plain select
            self._click_select(x, y, ctrl)
            return
        if getattr(st.tool, "selecting", False):  # modify command asking for its objects
            if self._rubber.hide():
                self.render()
            if self._dragging:
                self._window_select(p0, (x, y), True, crossing=x < p0[0])
            else:
                hit = self.cycled_hit(x, y) or self.pick(x, y)
                if hit is not None:
                    st.toggle(hit[0], hit[1], True)
            self.end_cycle()
            self._dragging = False
            st.update_hint()
            return
        if self._rubber.hide():
            self.render()
        self._hide_line()
        if st.tool.name == "select_line":
            if self._dragging:
                self._line_select(p0, (x, y), ctrl)
            self._dragging = False
            return
        picks = getattr(st.tool, "picks", None)
        if picks:  # load command: picking adds / removes objects of its kind
            if self._dragging:
                self._window_select(p0, (x, y), True, crossing=x < p0[0])
                st.keep_only(*picks)
            else:
                hit = self.cycled_hit(x, y) or next((h for h in self.pick_all(x, y) if h[0] in picks), None)
                if hit is not None and hit[0] in picks:
                    st.toggle(hit[0], hit[1], True)
            self.end_cycle()
            self._dragging = False
            return
        if self._dragging:
            self._window_select(p0, (x, y), ctrl, crossing=x < p0[0])
        else:
            self._click_select(x, y, ctrl)
        self._dragging = False

    def _on_mouse_move(self, obj, event):
        x, y = self.interactor.GetEventPosition()
        st = self.state
        if self._nav is None and self._press is None and self._cube_event("move", x, y):
            return
        cb = getattr(self, "_cut_box", None)
        if self._nav is None and cb is not None and cb.move(x, y, free=bool(self.interactor.GetShiftKey())):
            return
        if self._nav is not None:
            self._drag_nav(x, y)
            return
        self._last_xy = (x, y)
        if (getattr(self, "_hinge_places", None) or getattr(self, "_legend_boxes", None)) and self._press is None:
            self.vtk_widget.setToolTip(self.hinge_tip(x, y) or self.legend_tip(x, y))
        self._focus_on_hover()
        cyc = getattr(self, "_cycle", None)
        if cyc is not None and (abs(cyc["xy"][0] - x) > self.CYCLE_PIXELS or abs(cyc["xy"][1] - y) > self.CYCLE_PIXELS):
            self.end_cycle()
        if st.tool.name == "reshape":
            st.tool.shift_lock = bool(self.interactor.GetShiftKey())
        if self._press is not None and getattr(self, "_reshape_drag", False):
            if abs(x - self._press[0]) > 4 or abs(y - self._press[1]) > 4:
                self._dragging = True
            self._update_preview(x, y)
            return
        if self._press is not None and getattr(self, "_grid_drag", None) is not None:
            if self._grid_drag["moved"] or abs(x - self._press[0]) > 4 or abs(y - self._press[1]) > 4:
                self._grid_drag["moved"] = True
                self._grid_drag_update(x, y)
            return
        if self._press is not None and getattr(st.tool, "grid_selecting", False):
            if self._dragging or abs(x - self._press[0]) > 4 or abs(y - self._press[1]) > 4:
                self._dragging = True
                self._rubber.show(self._press, (x, y), crossing=x < self._press[0])
                self.render()
            return
        if self._press is not None and self._drag is not None:
            dx, dy = x - self._press[0], y - self._press[1]
            if self._drag["moved"] or abs(dx) > 4 or abs(dy) > 4:
                self._drag["moved"] = True
                self._drag_update(x, y)
            return
        if self._press is not None:
            dx, dy = x - self._press[0], y - self._press[1]
            if self._dragging or abs(dx) > 4 or abs(dy) > 4:
                self._dragging = True
                if st.tool.name == "select_line":
                    self._show_line(self._press, (x, y))
                else:
                    # window (left to right, solid) or crossing (right to left, dashed) box
                    self._rubber.show(self._press, (x, y), crossing=x < self._press[0])
                    self.render()
            return
        if st.tool.name == "reshape" and st.tool.hot is None and not getattr(st.tool, "selecting", False):
            self._reshape_hover_later(x, y)
        grid_sel_tool = bool(getattr(st.tool, "grid_selecting", False))
        on_bubble = grid_sel_tool and self.config.kind == "plan" and \
            (self.grid_bubble_under(x, y) is not None or
             (bool(st.grid_sel) and self.grid_line_under(x, y) in st.grid_sel))
        if st.tool.name not in ("select", "select_line") and not getattr(st.tool, "picks", None) \
                and not getattr(st.tool, "selecting", False) and not grid_sel_tool:
            self._update_preview(x, y)
        elif on_bubble:  # a grid bubble can be dragged
            self.vtk_widget.setCursor(QtCore.Qt.SizeAllCursor)
            self._grid_cursor = True
        elif getattr(self, "_grid_cursor", False) and (grid_sel_tool or not (st.frames or st.areas or st.points)):
            self._grid_cursor = False
            if getattr(self.state, "nav_mode", None) is None:
                self.vtk_widget.unsetCursor()
        elif self.DIRECT_EDIT and st.tool.name == "select" and (st.frames or st.areas or st.points):
            grip = self._grip_at(x, y)
            want = QtCore.Qt.SizeAllCursor if (grip or self._on_selection(x, y)) else None
            if want is not None:
                self.vtk_widget.setCursor(want)
            elif getattr(self.state, "nav_mode", None) is None:
                self.vtk_widget.unsetCursor()
        xyz = self._plane_point(x, y)
        if xyz is not None:
            pl = self.plane()
            where = self.config.story if pl.kind == "plan" else (self.config.grid or "3D")
            # (2026-12-11: in the unit of the coordinates - they were in the model's - with its decimals)
            unit, uf = self._length_unit()
            x_, y_, z_ = (self._len_text(c * uf) for c in xyz[:3])
            st.cursor_moved.emit(f"X {x_}  Y {y_}  Z {z_} {unit}  [{where}]")

    def _on_right_press(self, obj, event):
        self._right_press = self.interactor.GetEventPosition()
        self._start_nav("orbit", *self._right_press)  # 3D: rotate, plan / elevation: pan

    def _on_right_release(self, obj, event):
        moved = self._nav_moved
        self._end_nav()
        if self._right_press is None:
            return
        x, y = self.interactor.GetEventPosition()
        if not moved and abs(x - self._right_press[0]) <= 3 and abs(y - self._right_press[1]) <= 3:
            st = self.state
            cb = getattr(self, "_cut_box", None)
            if cb is not None and cb.shown() and cb.handle_at(x, y) is not None:  # 3D Cut: a handle's menu
                self._right_press = None
                self.cut_box_menu(x, y)
                return
            if (self.interactor.GetShiftKey() or self.interactor.GetControlKey()) and self._takes_points():
                self._right_press = None
                self.snap_menu(x, y)  # CAD: Shift / Ctrl + right-click = object snap menu
                return
            if getattr(st.tool, "grid_selecting", False):  # Grid Mode: the grid line's menu
                self._right_press = None
                hit = self.grid_line_under(x, y)
                if hit is not None and hit not in st.grid_sel:
                    st.set_grid_selection([hit])
                from .grid_tools import grid_mode_menu
                grid_mode_menu(self.window(), self, hit, x, y)
                return
            if st.tool.name in ("select", "select_line") and not getattr(st.tool, "points", None):
                # a command waits for its objects (command first, then select): the right
                # click runs it, instead of the object's / window's own right-click menu
                hook = getattr(self, "intercept_right_click", None)
                if hook is not None and hook(self.pick(x, y)):
                    self._right_press = None
                    return
                # right click on an object: its menu (Information first, ETABS), with
                # "Select Other" listing the objects under it (Inventor); on the background
                # the window context menu.  (Shift + right click is the snap menu only.)
                rows = self.hinges_at(x, y)
                if rows:
                    self._right_press = None
                    self.end_cycle()
                    self.hinge_menu(rows, x, y)
                    return
                hits = self.cycled_hit(x, y)
                hits = self.hits_under(x, y) if hits is None else \
                    [hits] + [h for h in self.hits_under(x, y) if h != hits]
                self.end_cycle()
                if hits:
                    self.object_menu(hits[0][0], hits[0][1], x, y, others=hits[1:])
                else:
                    # (the window's menu: a pending assignment, a grid line's menu come first; a line
                    # of a drawing under the cursor adds the reference's menu to it)
                    self.background_menu_requested.emit(self, x, y)
            elif getattr(st.tool, "picks", None):
                st.apply_load_tool()  # load command: right click applies to the picked objects
                self.render()
            elif getattr(st.tool, "selecting", False):
                st.tool.done_selecting(st)  # modify command: right click = objects chosen
                self.render()
            elif getattr(st.tool, "closes_polygon", False) and len(getattr(st.tool, "points", []) or []) >= 3:
                # floors / walls / panels: right click closes the outline back to the first corner
                try:
                    st.tool.finish()
                except Exception as exc:
                    st.report(exc)
                st.update_hint()
                self._clear_preview()
                self._share_clear()
                self.render()
                self._check_pending_panel()
            elif getattr(st.tool, "finishes_on_right", False) and len(getattr(st.tool, "points", []) or []) >= 2:
                # an open line that is an object of its own (a design strip): right click finishes it
                try:
                    st.tool.finish()
                except Exception as exc:
                    st.report(exc)
                st.update_hint()
                self._clear_preview()
                self._share_clear()
                self.render()
            else:
                # right click without drag ends the current chain (ETABS behaviour)
                st.tool.cancel()
                self._clear_preview()
                self._share_clear()
                self.render()
        self._right_press = None

    def _takes_points(self) -> bool:
        """The command is waiting for a point (draw, move / copy base or target ...)."""
        t = self.state.tool
        if t.name in ("select", "select_line"):
            return False
        return not (getattr(t, "picks", None) or getattr(t, "selecting", False) or getattr(t, "picks_frames", False))

    def snap_menu(self, x: int, y: int):
        """AutoCAD Object Snap shortcut menu: the chosen snap is used for the next point only."""
        from .snap_icons import OVERRIDE_MENU, qicon
        st = self.state
        menu = QtWidgets.QMenu(self.window())  # (owned by the program window, not the native drawing)
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        menu.setToolTipsVisible(True)
        title = menu.addAction("Snap for the next point")
        title.setEnabled(False)
        menu.addSeparator()
        chosen = {}
        for key, label, marker in OVERRIDE_MENU:
            if key == "none":
                menu.addSeparator()
            a = menu.addAction(qicon(marker), label)
            a.setCheckable(True)
            a.setChecked(st.snap_override == key)
            chosen[a] = key
        menu.addSeparator()
        opts = menu.addAction(qicon("grid"), "Snap Options...")
        h = self.vtk_widget.height()
        r = self.vtk_widget.devicePixelRatioF() or 1.0
        a = menu.exec(self.vtk_widget.mapToGlobal(QtCore.QPoint(int(x / r), int(h - y / r))))
        if a is None:
            return
        if a is opts:
            act = getattr(self.window(), "menu_actions", {}).get("draw.snap_options")
            if act is not None:
                act.trigger()
            return
        key = chosen.get(a)
        st.snap_override = None if key == st.snap_override else key
        if st.snap_override:
            label = next(lb for k, lb, _ in OVERRIDE_MENU if k == key)
            st.status.emit(f"Snap override: {label} - for the next point only")
        lx, ly = getattr(self, "_last_xy", (x, y))
        self._update_preview(lx, ly)

    # --------------------------------------------------------- navigation
    def _start_nav(self, kind: str, x: int, y: int):
        if kind == "orbit" and self.config.kind != "3d":
            kind = "pan"  # plan and elevation windows stay 2D
        self._nav, self._nav_last, self._nav_start, self._nav_moved = kind, (x, y), (x, y), False

    # placing many labels is the slowest part of a frame: while the view is dragged
    # (rotate / pan) windows with more than this many labels hide them, and show
    # them again the moment the button is released
    DRAG_LABEL_LIMIT = 400

    def _drag_labels(self, hide: bool):
        if hide:
            if getattr(self, "_drag_hidden", None):
                return
            acts, n = [], 0
            # View props include 3-D actors, volumes and assemblies too.
            for a in self.renderer.GetViewProps():
                if not isinstance(a, vtk.vtkActor2D):
                    continue
                mp = a.GetMapper()
                if isinstance(mp, vtk.vtkLabelPlacementMapper) and a.GetVisibility():
                    src = mp.GetInputAlgorithm()
                    data = src.GetInputDataObject(0, 0) if src is not None else None
                    n += data.GetNumberOfPoints() if data is not None and hasattr(data, "GetNumberOfPoints") else 0
                    acts.append(a)
            if n > self.DRAG_LABEL_LIMIT:
                for a in acts:
                    a.SetVisibility(False)
                self._drag_hidden = acts
        else:
            acts = getattr(self, "_drag_hidden", None)
            self._drag_hidden = None
            if acts:
                for a in acts:
                    a.SetVisibility(True)
                self.render()

    def _drag_nav(self, x: int, y: int):
        lx, ly = self._nav_last
        if abs(x - self._nav_start[0]) > 2 or abs(y - self._nav_start[1]) > 2:
            if self._nav in ("orbit", "pan") and not self._nav_moved:
                self.begin_interaction("drag")
            self._nav_moved = True
        if self._nav == "orbit":
            navigation.orbit(self.renderer, (x - lx) * navigation.ROTATE_DEG_PER_PIXEL,
                             -(y - ly) * navigation.ROTATE_DEG_PER_PIXEL)
        elif self._nav == "pan":
            navigation.pan(self.renderer, lx, ly, x, y)
        elif self._nav == "zoom_window":
            self._rubber.show(self._nav_start, (x, y), crossing=False)
            self._nav_last = (x, y)
            self.request_render()
            return
        self._nav_last = (x, y)
        self.request_render()

    def _end_nav(self):
        if self._nav == "zoom_window" and self._nav_start and self._nav_last:
            self._rubber.hide()
            sz = self.vtk_widget.GetRenderWindow().GetSize()
            navigation.zoom_window(self.renderer, *self._nav_start, *self._nav_last, sz[0], sz[1])
            self.render()
            if getattr(self.state, "nav_mode", None) == "zoom_window":
                self.state.set_nav_mode(None)  # one-shot, like ETABS Zoom Window
        self._nav = None
        self._nav_last = self._nav_start = None
        self._nav_moved = False
        self.end_interaction("drag")  # labels back + the final frame now

    def _on_nav_changed(self, mode: str):
        cursors = {"rotate": QtCore.Qt.SizeAllCursor, "pan": QtCore.Qt.OpenHandCursor,
                   "zoom_window": QtCore.Qt.CrossCursor}
        if mode in cursors:
            self.vtk_widget.setCursor(cursors[mode])
        else:
            self.vtk_widget.unsetCursor()

    def _on_middle_press(self, obj, event):
        self.activate()
        x, y = self.interactor.GetEventPosition()
        if self.interactor.GetRepeatCount() > 0:  # double click on the wheel: full view
            self.fit()
            return
        self._start_nav("orbit" if self.interactor.GetShiftKey() else "pan", x, y)

    def _on_middle_release(self, obj, event):
        self._end_nav()

    def _on_wheel(self, direction: int):
        x, y = self.interactor.GetEventPosition()
        f = navigation.WHEEL_FACTOR if direction > 0 else 1.0 / navigation.WHEEL_FACTOR
        # many labels (force diagrams of a large model): hidden while zooming, like a drag
        self.pulse_interaction("wheel")
        navigation.zoom_at(self.renderer, x, y, f)
        self.request_render()

    def rotate_view(self, d_azimuth: float, d_elevation: float):
        if self.config.kind == "3d":
            self.pulse_interaction("keys")
            navigation.orbit(self.renderer, d_azimuth, d_elevation)
            self.request_render()

    def zoom(self, factor: float):
        sz = self.vtk_widget.GetRenderWindow().GetSize()
        self.pulse_interaction("keys")
        navigation.zoom_at(self.renderer, sz[0] / 2, sz[1] / 2, factor)
        self.request_render()

    def pan_view(self, fx: float, fy: float):
        """Pan by a fraction of the window size."""
        sz = self.vtk_widget.GetRenderWindow().GetSize()
        cx, cy = sz[0] / 2, sz[1] / 2
        self.pulse_interaction("keys")
        navigation.pan(self.renderer, cx, cy, cx + fx * sz[0], cy + fy * sz[1])
        self.request_render()

    def default_3d(self):
        self.set_view("3d")  # (the standard 3-D direction; the window and the menus told of it)

    _TYPED_KEYS = {"period": ".", "KP_Decimal": ".", "comma": ",", "minus": "-", "KP_Subtract": "-",
                   "less": "<", "at": "@", "plus": "+", "KP_Add": "+", "e": "e", "E": "e", "numbersign": "#"}

    def _accepts_typing(self) -> bool:
        """CAD dynamic input: a point tool with a first point (or a tool reading a
        typed value of its own: rotate angle, offset distance)."""
        tool = self.state.tool
        if tool.name in ("select", "select_line") or getattr(tool, "picks", None) or getattr(tool, "selecting", False):
            return False
        if self.config.kind not in getattr(tool, "views", ()):
            return False
        # a first point can be typed as coordinates too (x,y,z) (D14)
        return bool(tool.points) or type(tool).typed is not Tool.typed or \
            (getattr(tool, "takes_typed_points", False) and not getattr(tool, "picks_frames", False))

    def _typed_char(self, key: str) -> Optional[str]:
        if len(key) == 1 and key.isdigit():
            return key
        if key.startswith("KP_") and key[3:].isdigit():
            return key[3:]
        ch = self._TYPED_KEYS.get(key)
        if ch == "e" and not self._typed:
            return None  # letters only inside a number (1e3)
        if ch == "#" and self._typed:
            return None  # '#' (absolute point) only at the start
        if ch in ("+",) and not self._typed:
            return None  # +/- zoom when nothing is typed
        return ch

    def _len_text(self, shown: float) -> str:
        """(2026-12-11) A length read while drawing, already in the display unit: with one
        decimal more than the unit is shown with (m 3, cm 2, mm 1) - to draw to."""
        from ..display_units import DisplayUnits, decimals_text
        try:
            n = DisplayUnits.of(self.doc.model).decimals("coordinates") + 1
        except Exception:
            n = 3
        return decimals_text(shown, n)

    def _length_unit(self):
        """(label, factor model -> shown) of the lengths typed / shown while drawing:
        the "Structure dimensions, coordinates" item of the display units."""
        from ..display_units import DisplayUnits
        try:
            du = DisplayUnits.of(self.doc.model)
            return du.label("coordinates"), du.factor("coordinates")
        except Exception:
            return self.doc.model.units.length, 1.0

    def _typed_to_model(self, text: str) -> str:
        """Typed distances are in the display length unit: convert them to model units
        (an angle after '<' stays in degrees)."""
        _, f = self._length_unit()
        if abs(f - 1.0) < 1e-12:
            return text
        import re
        num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
        t = text.strip()
        head, sep, ang = t.partition("<")
        conv = re.sub(num, lambda m: f"{float(m.group(0)) / f:.12g}", head)
        return conv + (sep + ang if sep else "")

    def _apply_typed(self):
        st = self.state
        text, self._typed = self._typed, ""
        held, self._held_second = getattr(self, "_held_second", ""), ""
        if held and self._boxes_sep() not in text and not text.strip().startswith(("#", "@")):
            text = text + self._boxes_sep() + held  # Enter in the first box: the second keeps its value
        if self._box_mode() == "abs" and self._point_tool() and "," not in text and "<" not in text \
                and not text.strip().startswith(("#", "@")):
            text = text + ","  # X only: Y where the cursor is
        text = self._fill_boxes(text)
        if not getattr(st.tool, "typed_is_angle", False):  # (an angle typed for a rotation is no length)
            text = self._typed_to_model(text)
        try:
            pt = None
            if self._box_mode() == "abs" and self._point_tool() and self.config.kind != "3d" and \
                    not text.strip().startswith("#") and text.count(",") == 1:
                # the first point typed as X, Y in the window's plane (CAD pointer input)
                u, v = (float(c) for c in text.split(","))
                pt = self.plane().to3((u, v))
            elif self._ref is not None and self._point_tool() and not text.strip().startswith("#"):
                # typed from the reference point (CAD "From"): 1.5 towards the cursor, or dx,dy
                from .modify import parse_typed
                pt = parse_typed(text.strip().lstrip("@"), self._ref[0], self._last_cursor, st.tool.plane)
                self.drop_reference(redraw=False)
            else:
                pt = st.tool.typed(text, self._last_cursor)
            if pt is not None:
                st.tool.click(pt, None)
        except Exception as exc:
            st.report(exc) if not isinstance(exc, ValueError) else st.error.emit(str(exc))
        st.update_hint()
        x, y = self._last_xy
        self._update_preview(x, y)
        self._check_pending_panel()

    def _on_key(self, obj, event):
        key = self.interactor.GetKeySym()
        st = self.state
        cb = getattr(self, "_cut_box", None)
        if cb is not None and cb.shown() and key == "Escape" and cb.drag is None:  # 3D Cut: the handles hidden (the cut stays)
            cb.set_handles(False)
            self.state.status.emit("3D Cut: handles hidden (the cut stays) - the toolbar's 3D Cut Box button "
                                   "shows them again (or the window's 3D Cut button > Show Handles)")
            return
        ctrl = bool(self.interactor.GetControlKey())
        if not ctrl and self._accepts_typing():
            ch = self._typed_char(key or "")
            if ch is not None and not (ch == "-" and not self._typed and not st.tool.points
                                       and self._box_mode() != "abs" and self._ref is None):
                self._typed += ch
                self._update_preview(*self._last_xy, keep_index=True)
                return
            if key == "BackSpace" and self._typed:
                self._typed = self._typed[:-1]
                self._update_preview(*self._last_xy, keep_index=True)
                return
            if key in ("Return", "KP_Enter") and self._typed:
                self._apply_typed()
                return
            if key == "Escape" and self._typed:
                self._typed = ""
                self._held_second = ""
                self._update_preview(*self._last_xy, keep_index=True)
                return
            if key == "Escape" and self._ref is not None:
                self.drop_reference()
                return
        tool_key = getattr(st.tool, "key", None)
        if not ctrl and callable(tool_key) and key and tool_key(key):
            if self._last_xy is not None:
                self._update_preview(*self._last_xy, keep_index=True)
            st.update_hint()
            self.render()
            return
        arrows = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, 1), "Down": (0, -1)}
        if key in arrows:
            dx, dy = arrows[key]
            if self.config.kind == "3d" and not ctrl:
                self.rotate_view(15 * dx, 10 * dy)
            else:
                self.pan_view(-0.1 * dx, -0.1 * dy)
            return
        if key in ("plus", "equal", "KP_Add"):
            self.zoom(navigation.WHEEL_FACTOR)
            return
        if key in ("minus", "KP_Subtract"):
            self.zoom(1.0 / navigation.WHEEL_FACTOR)
            return
        if key == "Home":
            self.apply_camera()
            return
        if key in ("Prior", "Next", "Page_Up", "Page_Down"):
            self.step_where(+1 if key in ("Prior", "Page_Up") else -1)
            return
        if key in ("n", "N") and st.tool.name not in ("select", "select_line"):
            if len(self._snap_hits) > 1:
                self._snap_pick = None  # the next candidate becomes the chosen one
                self._snap_index = (self._snap_index + 1) % len(self._snap_hits)
                x, y = self.interactor.GetEventPosition()
                self._update_preview(x, y, keep_index=True)
            return
        if key == "Escape":
            if self.interacting:
                self.end_all_interactions()
            self.escape()
        elif key in ("Return", "KP_Enter"):
            self.enter()
        elif key == "Delete":
            st.delete_selected()

    def escape(self):
        """Esc: end the chain / drop the picks / clear the selection / back to Select."""
        st = self.state
        if True:  # (kept as a block: the body was the key handler's)
            st.snap_override = None
            if getattr(self, "_reshape_drag", False):
                self._reshape_drag = False
                self._press = None
                self._dragging = False
            if self._drag is not None:
                self._drag = None
                self._press = None
                self._clear_preview()
                self.render()
                return
            st.cancel_tool()
            self._clear_preview()
            self._share_clear()
            self.render()

    def enter(self):
        """Enter: apply the command (picks), end the selection step, or finish the tool."""
        st = self.state
        if True:
            if getattr(st.tool, "picks", None):
                st.finish_load_tool()  # Enter = assign and finish (Apply in the box: assign, go on)
                self.render()
                return
            if getattr(st.tool, "selecting", False):
                st.tool.done_selecting(st)
                self.render()
                return
            try:
                st.tool.finish()
                st.update_hint()
            except Exception as exc:
                st.report(exc)
            self._clear_preview()
            self._share_clear()
            self.render()
            self._check_pending_panel()

    # ----------------------------------------------------------- selection
    # ---- what is seen of a member across the 3D Cut (picked / window-selected by that part only)
    def _cut_clip(self):
        """The cut-away box of this window (3-D, 3D Cut on, members cut at the faces), or None."""
        lim = self.view_limits
        if lim is None or not lim.active() or not lim.cut:
            return None
        from .view_limits import CutClip
        return CutClip(lim, max(float(self.doc.model.options.merge_tolerance), 1e-9))

    def _seen_segment(self, f, clip, disp=None):
        """The screen ends of the part of frame ``f`` that is seen (None: all of it cut away)."""
        m = self.doc.model
        a, b = m.points[f.point_i].xyz, m.points[f.point_j].xyz
        if clip is not None and not (clip.inside(a) and clip.inside(b)):
            s = clip.seg(a, b)
            return None if s is None else (self._display(s[0]), self._display(s[1]))
        if disp is not None and f.point_i in disp and f.point_j in disp:
            return disp[f.point_i], disp[f.point_j]
        return self._display(a), self._display(b)

    def _seen_polygon(self, a, clip, disp=None):
        """The screen outline of the part of area ``a`` that is seen (None: all of it cut away)."""
        m = self.doc.model
        pts = [m.points[n].xyz for n in a.points]
        if clip is not None and not all(clip.inside(p) for p in pts):
            poly = clip.poly(pts)
            return None if poly is None else [self._display(p) for p in poly]
        if disp is not None and all(n in disp for n in a.points):
            return [disp[n] for n in a.points]
        return [self._display(p) for p in pts]

    def pick(self, x: int, y: int):
        """Screen-space pick: ('point'|'frame'|'area', name) or None."""
        m = self.doc.model
        vis = self.visible()
        tol = self.PICK_PIXELS * view_dpr(self)  # logical pixels -> display (physical) pixels (D16)
        frames = [f for f in m.frames.values() if vis(f)]
        areas = [a for a in m.areas.values() if vis(a)]
        shown_pts = {n for f in frames for n in (f.point_i, f.point_j)} | {n for a in areas for n in a.points}
        clip = self._cut_clip()
        if self.config.kind == "3d":
            shown_pts = set(m.points) - self.hidden_now()[2]  # (not those made invisible / cut away)
        else:
            pl = self.plane()
            tolw = max(m.options.merge_tolerance, 1e-6)
            shown_pts |= {p.name for p in m.points.values() if pl.contains(p.xyz, tolw)}
            shown_pts -= self.hidden[2]  # (joints made invisible in this window)
        disp = {n: self._display(m.points[n].xyz) for n in shown_pts | {n for f in frames for n in (f.point_i, f.point_j)}
                | {n for a in areas for n in a.points}}
        best, best_d = None, tol
        for n in shown_pts:
            d = math.hypot(disp[n][0] - x, disp[n][1] - y)
            if d < best_d:
                best, best_d = ("point", n), d
        if best:
            return best
        # design strips shown: a column strip lies on its beam - the beam is picked first
        # (Tab cycles to the strip under it), except in a strip command (strips first)
        strip_first = self._strip_first()
        if strip_first:
            strip = self._pick_strip(x, y, tol)
            if strip:
                return ("strip", strip)
        for f in frames:
            seg = self._seen_segment(f, clip, disp)
            if seg is None:
                continue
            (ax, ay), (bx, by) = seg
            L2 = (bx - ax) ** 2 + (by - ay) ** 2
            if L2 <= 0:
                continue
            t = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
            d = math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y)
            if d < best_d:
                best, best_d = ("frame", f.name), d
        if best:
            return best
        if not strip_first:
            strip = self._pick_strip(x, y, tol)
            if strip:
                return ("strip", strip)
        for a in areas:
            poly = self._seen_polygon(a, clip, disp)
            if poly is not None and point_in_polygon((x, y), poly):
                return ("area", a.name)
        for pl in self.pickable_panels():
            if point_in_polygon((x, y), [self._display(p) for p in pl.points]):
                return ("panel", pl.name)
        return None

    def pick_all(self, x: int, y: int):
        """Every object within the pick tolerance of display (x, y): points, then
        frames, then areas containing the cursor."""
        m = self.doc.model
        vis = self.visible()
        tol = self.PICK_PIXELS * view_dpr(self)  # logical pixels -> display (physical) pixels (D16)
        out = []
        frames = [f for f in m.frames.values() if vis(f)]
        areas = [a for a in m.areas.values() if vis(a)]
        pv = self._point_visible()
        clip = self._cut_clip()
        for p in m.points.values():
            if not pv(p):
                continue
            dx, dy = self._display(p.xyz)
            if math.hypot(dx - x, dy - y) < tol:
                out.append(("point", p.name))
        disp = {}
        for f in frames:
            for n in (f.point_i, f.point_j):
                if n not in disp:
                    disp[n] = self._display(m.points[n].xyz)
            seg = self._seen_segment(f, clip, disp)
            if seg is None:
                continue
            (ax, ay), (bx, by) = seg
            L2 = (bx - ax) ** 2 + (by - ay) ** 2
            if L2 <= 0:
                continue
            t = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
            if math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y) < tol:
                out.append(("frame", f.name))
        for a in areas:
            poly = self._seen_polygon(a, clip)
            if poly is not None and point_in_polygon((x, y), poly):
                out.append(("area", a.name))
        for pl in self.pickable_panels():
            if point_in_polygon((x, y), [self._display(p) for p in pl.points]):
                out.append(("panel", pl.name))
        strip = self._pick_strip(x, y, tol)
        if strip:
            out.append(("strip", strip))
        return out

    def _click_select(self, x: int, y: int, add: bool):
        rows = self.hinges_at(x, y)
        if rows:  # (Hinge Results, when open, goes to it; the member is selected as before)
            self.hinge_requested.emit(rows[0], False)
        self._select_clicked(x, y, add)

    def _select_clicked(self, x: int, y: int, add: bool):
        hit = self.cycled_hit(x, y) or self.pick(x, y)
        self.end_cycle()
        st = self.state
        if hit is None:
            if not add:
                st.clear_selection()
            return
        # (2026-12-15) a click on an object already selected takes it out of the selection (the
        # others stay) - not the second click of a double-click
        chosen = {"frame": st.frames, "area": st.areas, "point": st.points, "panel": st.panels,
                  "strip": st.strips}.get(hit[0], set())
        double = False
        try:
            double = self.interactor.GetRepeatCount() > 0
        except Exception:  # (no interactor: a test)
            pass
        if not add and hit[1] in chosen and not double:
            st.toggle(hit[0], hit[1], True)
            return
        st.toggle(hit[0], hit[1], add)

    def _window_select(self, p0, p1, add: bool, crossing: bool = False):
        x0, x1 = sorted((p0[0], p1[0]))
        y0, y1 = sorted((p0[1], p1[1]))
        m = self.doc.model
        vis = self.visible()
        clip = self._cut_clip()
        if clip is not None:  # (3D Cut: by the part of each member that is seen)
            frames, areas, points = self._cut_window_objects((x0, y0, x1, y1), crossing, vis, clip)
        elif crossing:
            frames, areas, points = objects_crossing(m, self._display, (x0, y0, x1, y1), vis,
                                                     self._point_visible())
        else:
            def inside(p):
                dx, dy = self._display(p.xyz)
                return x0 <= dx <= x1 and y0 <= dy <= y1
            frames, areas, points = objects_in_window(m, inside, None)
            frames = [f for f in frames if vis(m.frames[f])]
            areas = [a for a in areas if vis(m.areas[a])]
            pv = self._point_visible()
            points = [p for p in points if pv(m.points[p])]
        strips = []
        if self.strips_shown():
            for ds in self.visible_strips():
                disp = [self._display(p) for p in ds.points]
                inside_all = all(x0 <= dx <= x1 and y0 <= dy <= y1 for dx, dy in disp)
                touches = any(x0 <= dx <= x1 and y0 <= dy <= y1 for dx, dy in disp)
                if inside_all or (crossing and touches):
                    strips.append(ds.name)
        self.state.set_selection(frames, areas, points, add=add)
        if strips:
            self.state.add_strips(strips)

    def _cut_window_objects(self, rect, crossing: bool, vis, clip):
        """Window / crossing selection in a window with a 3D Cut: a member counts by the
        part of it that is seen (inside the box) - in the window when all of that part is,
        crossing when any of it touches the rectangle."""
        from .tools import segments_intersect
        x0, y0, x1, y1 = rect
        m = self.doc.model
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        def inside(s):
            return x0 <= s[0] <= x1 and y0 <= s[1] <= y1

        def seg_hits(a, b):
            return inside(a) or inside(b) or any(segments_intersect(a, b, corners[k], corners[(k + 1) % 4])
                                                 for k in range(4))
        frames, areas = [], []
        for f in m.frames.values():
            if not vis(f):
                continue
            seg = self._seen_segment(f, clip)
            if seg is None:
                continue
            if (seg_hits(*seg) if crossing else (inside(seg[0]) and inside(seg[1]))):
                frames.append(f.name)
        for a in m.areas.values():
            if not vis(a):
                continue
            poly = self._seen_polygon(a, clip)
            if poly is None:
                continue
            n = len(poly)
            if crossing:
                ok = any(seg_hits(poly[k], poly[(k + 1) % n]) for k in range(n)) \
                    or point_in_polygon(((x0 + x1) / 2, (y0 + y1) / 2), poly)
            else:
                ok = all(inside(s) for s in poly)
            if ok:
                areas.append(a.name)
        pv = self._point_visible()
        points = [p.name for p in m.points.values() if pv(p) and inside(self._display(p.xyz))]
        return frames, areas, points

    def _line_select(self, p0, p1, add: bool):
        clip = self._cut_clip()
        if clip is None:
            frames, areas, points = objects_on_line(self.doc.model, self._display, p0, p1, self.visible())
        else:  # (3D Cut: the line has to cross the part that is seen)
            from .tools import segments_intersect
            m, vis = self.doc.model, self.visible()
            frames, areas, points = [], [], []
            for f in m.frames.values():
                seg = self._seen_segment(f, clip) if vis(f) else None
                if seg is not None and segments_intersect(p0, p1, seg[0], seg[1]):
                    frames.append(f.name)
            for a in m.areas.values():
                poly = self._seen_polygon(a, clip) if vis(a) else None
                if poly is not None and any(segments_intersect(p0, p1, poly[k], poly[(k + 1) % len(poly)])
                                            for k in range(len(poly))):
                    areas.append(a.name)
        self.state.set_selection(frames, areas, points, add=add)

    def _point_visible(self):
        if self.config.kind == "3d":
            hp = self.hidden_now()[2]  # (joints made invisible / outside the 3D Cut: not taken)
            return (lambda p: p.name not in hp) if hp else (lambda p: True)
        pl = self.plane()
        tol = max(self.doc.model.options.merge_tolerance, 1e-6)
        hp = self.hidden[2]  # (joints made invisible: not taken by a window either)
        return lambda p: pl.contains(p.xyz, tol) and p.name not in hp

    def _show_line(self, a, b):
        self._hide_line()
        pts = vtk.vtkPoints()
        pts.InsertNextPoint(a[0], a[1], 0)
        pts.InsertNextPoint(b[0], b[1], 0)
        lines = vtk.vtkCellArray()
        lines.InsertNextCell(2)
        lines.InsertCellPoint(0)
        lines.InsertCellPoint(1)
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetLines(lines)
        mapper = vtk.vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*scene.COLORS["selection"])
        actor.GetProperty().SetLineWidth(2)
        self.renderer.AddActor(actor)
        self._line_preview = actor
        self.render()

    def _hide_line(self):
        if self._line_preview is not None:
            self.renderer.RemoveActor(self._line_preview)
            self._line_preview = None
            self.render()

    # ------------------------------------------------------------- preview
    def _on_shared_preview(self, src, pv):
        """Another model window drew (``pv``) or cleared (None) the drawing preview: show
        the same rubber lines / outline here, and drop this window's own, now stale one."""
        if src is self:
            if self._mirror_actors:
                self._clear_mirror()
            return
        if getattr(self, "_finalized", False):
            return
        had = bool(self._mirror_actors or self._preview_actors)
        self._clear_mirror()
        if self._preview_actors:
            self._clear_preview()
        if pv is not None and self.isVisible():
            color = scene.COLORS["preview"]
            try:
                if pv.lines:
                    self._mirror_actors.append(self._lines_actor(pv.lines, color, 3.0))
                if len(pv.polygon) >= 2:
                    n = len(pv.polygon)
                    coords = [tuple(p) for p in pv.polygon]
                    segs = [(coords[k], coords[(k + 1) % n]) for k in range(n if n > 2 else 1)]
                    self._mirror_actors.append(self._lines_actor(segs, color, 3.0))
                if pv.marker is not None:
                    self._mirror_actors.append(self._snap_marker(pv.marker, "free", False))
            except Exception:
                self._mirror_actors = []
            for a in self._mirror_actors:
                self.renderer.AddActor(a)
        if (had or self._mirror_actors) and not self._mirror_timer.isActive():
            self._mirror_timer.start()  # (at most one redraw per 30 ms while the cursor moves)

    def _clear_mirror(self):
        for a in self._mirror_actors:
            self.renderer.RemoveActor(a)
        self._mirror_actors = []

    def _share_clear(self):
        """This window ended / cancelled the drawing: the other windows drop it too."""
        if hasattr(self.state, "preview_shown"):
            self.state.preview_shown.emit(self, None)

    def _clear_preview(self):
        for a in self._preview_actors:
            self.renderer.RemoveActor(a)
        self._preview_actors = []
        self.text.SetInput("")
        self.tip.SetVisibility(0)

    def _lines_actor(self, segs, color, width):
        coords, lines = [], vtk.vtkCellArray()
        for k, (a, b) in enumerate(segs):
            coords += [tuple(a), tuple(b)]
            lines.InsertNextCell(2)
            lines.InsertCellPoint(2 * k)
            lines.InsertCellPoint(2 * k + 1)
        poly = vtk.vtkPolyData()
        poly.SetPoints(scene._points(np.array(coords, float)))
        poly.SetLines(lines)
        return scene._actor_from_polydata(poly, color, width, lighting=False)

    def _update_preview(self, x: int, y: int, keep_index: bool = False):
        st = self.state
        self._last_xy = (x, y)
        # (the candidate chosen with N is kept by _snapped while it stays under the cursor)
        self._clear_preview()
        if self.config.kind not in st.tool.views:
            self.render()
            return
        if getattr(st.tool, "picks_grids", False):  # Offset Grid Line: the grid line under the cursor
            st.tool.set_plane(self.plane(), view=self)
            snap = None
            cursor = None
            if getattr(st.tool, "wants_snap", False):  # a through point: snapped like any point
                cursor, snap = self._snapped(x, y)
            cursor = cursor if cursor is not None else self._plane_point(x, y)
            self._last_cursor = cursor  # (a typed distance goes to the cursor's side)
            hit = self.grid_line_under(x, y)
            try:
                pv = st.tool.grid_preview(hit, None if cursor is None else (cursor[0], cursor[1]))
            except Exception:
                self.render()
                return
            self._grid_highlight(getattr(st.tool, "picked", None) or hit)
            self._draw_preview(pv, snap, x, y)
            return
        if getattr(st.tool, "picks_frames", False):  # Trim / Extend / Offset: the frame under the cursor
            st.tool.set_plane(self.plane(), view=self)
            cursor = self._plane_point(x, y)
            frame = self._frame_under(x, y)
            try:
                pv = st.tool.frame_preview(frame, cursor)
            except Exception:
                self.render()
                return
            if frame is not None:
                m = self.doc.model
                f = m.frames[frame]
                self._preview_actors.append(self._lines_actor([(m.points[f.point_i].xyz, m.points[f.point_j].xyz)],
                                                              scene.COLORS["select_box"], 5.0))
            self._draw_preview(pv, None, x, y)
            return
        pt, snap = self._snapped(x, y)
        if pt is None:
            self._last_cursor = None  # no direction for a typed distance from here (D09)
            self.render()
            return
        self._raw_cursor = tuple(pt)
        locked = self._locked_point(pt)
        if locked is not None and not np.allclose(locked, pt):
            pt, snap = tuple(locked), None  # the typed values hold the point (CAD lock)
        self._last_cursor = tuple(pt)
        try:
            pv: Preview = st.tool.preview(pt)
        except Exception:
            self.render()
            return
        self._draw_preview(pv, snap, x, y)

    def _draw_preview(self, pv: Preview, snap, x: int, y: int):
        """Draw a tool preview: rubber lines, ghost, guides, the snap glyph and its
        tracking lines, the text (bottom left) and the CAD tooltip at the cursor."""
        color = scene.COLORS["preview"]
        if pv.lines:
            self._preview_actors.append(self._lines_actor(pv.lines, color, 3.0))
        if getattr(pv, "remove", None):
            self._preview_actors.append(self._lines_actor(pv.remove, (0.92, 0.15, 0.15), 6.0))
        if getattr(pv, "guides", None):
            self._preview_actors.append(scene._dashed_lines_actor(
                self.doc.model, [p for seg in pv.guides for p in seg], scene.COLORS["grid_text"], 1.2))
        if getattr(pv, "detach", None):  # reshape: unselected members that stay where they are
            self._preview_actors.append(scene._dashed_lines_actor(
                self.doc.model, [p for seg in pv.detach for p in seg], (0.95, 0.55, 0.10), 3.0))
        if len(pv.polygon) >= 2:
            n = len(pv.polygon)
            coords = [tuple(p) for p in pv.polygon]
            segs = [(coords[k], coords[(k + 1) % n]) for k in range(n if n > 2 else 1)]
            self._preview_actors.append(self._lines_actor(segs, color, 3.0))
            if n >= 3:
                polys = vtk.vtkCellArray()
                polys.InsertNextCell(n)
                for k in range(n):
                    polys.InsertCellPoint(k)
                fill = vtk.vtkPolyData()
                fill.SetPoints(scene._points(np.array(coords, float)))
                fill.SetPolys(polys)
                self._preview_actors.append(scene._actor_from_polydata(fill, color, opacity=0.25))
        if hasattr(self.state, "preview_shown"):
            self.state.preview_shown.emit(self, pv)
        snapped = snap is not None and snap.kind != "free"
        if pv.marker is not None or snapped:
            self._preview_actors.append(self._snap_marker(pv.marker if pv.marker is not None else snap.xyz,
                                                          snap.kind if snap else "free", snapped))
        for track in (getattr(snap, "track", None), getattr(snap, "track2", None)):
            if track:
                self._preview_actors.append(self._tracking_line_actor(track))
        self._track_hover(snap if snapped else None)
        base = self._dim_base()
        if self._ref is not None:
            self._preview_actors += self._ref_marker(self._ref[0])
        cur = self._last_cursor
        if base is not None and cur is not None and self.config.kind != "3d":
            self._preview_actors += self._dimension_actors(base, cur)
        txt = pv.text
        tip = []
        if snapped:
            label = getattr(snap, "label", snap.kind)
            n = len(self._snap_hits)
            tip.append(label + (f"  ({self._snap_index % n + 1}/{n}, N next)" if n > 1 else ""))
            txt = (txt + "   " if txt else "") + f"snap: {label}" + (f"  [{self._snap_index % n + 1}/{n}, N = next]"
                                                                        if n > 1 else "")
        elif snap is not None and getattr(snap, "text", ""):
            txt = (txt + "   " if txt else "") + snap.text
        unit, uf = self._length_unit()
        res = getattr(self, "_resolution", None)
        if snap is not None and res is not None and res.xyz is not None:
            # where the point is, in full: two candidates can overlap on the screen (D04 / D14)
            p = res.xyz
            st_ = self.doc.model.story_at(p[2], max(self.doc.model.options.merge_tolerance, 1e-6))
            where = f"{self._len_text(p[0] * uf)}, {self._len_text(p[1] * uf)}, {self._len_text(p[2] * uf)} {unit}"
            where += f"  {st_.name}" if st_ is not None else ""
            if not snapped and res.plane:
                where += f"  (free, {res.plane})"
            tip.append(where)
            if not snapped and self._near_grid_point_unsnapped(p):
                tip.append("grid snap is off - switch GRID on (status bar) to snap to grid points")
        if pv.text:
            import re
            # lengths of the tools are in model units: show them in the display unit, with the unit
            # (the unit once, after the length; dX dY dZ in the same unit)
            pv.text = re.sub(r"\b(L =|trim|extend)\s+([-+]?\d+(?:\.\d+)?)",
                             lambda m: f"{m.group(1)} {self._len_text(float(m.group(2)) * uf)} {unit}", pv.text)
            pv.text = re.sub(r"\b(dX|dY|dZ)\s+([-+]?\d+(?:\.\d+)?)",
                             lambda m: f"{m.group(1)} {self._len_text(float(m.group(2)) * uf)}", pv.text)
        dyn = self._dyn_text(unit, uf)
        if pv.text and not (dyn and self._box_mode() == "polar"
                            and re.fullmatch(r"L = \S+ \S+(\s+\u2220\s*\S+)?", pv.text.strip())):
            tip.append(pv.text)  # (a bare length / angle: the Length and Angle boxes show it)
        if dyn:
            tip += dyn
        elif self._typed:
            tip.append(f"> {self._typed}_ {unit}  Enter")
        elif self._accepts_typing():
            if getattr(self.state.tool, "points", None):
                tip.append(f"type 6 · 6<30 (°) · 3,4 · #x,y,z  ({unit})")
            else:
                tip.append(f"or type x,y,z ({unit})")
        self.text.SetInput(txt)
        if tip and (x or y):
            self.tip.SetInput("\n".join(tip))
            # beside the cursor, flipped to its left / below so it stays inside the window
            bb = [0.0, 0.0, 0.0, 0.0]
            try:
                self.tip.GetBoundingBox(self.renderer, bb)
            except Exception:
                bb = [0.0, 300.0, 0.0, 16.0 * len(tip)]
            tw, th = bb[1] - bb[0], bb[3] - bb[2]
            W, H = self.renderer.GetSize()
            tx = x + 18 if x + 18 + tw <= W - 4 else max(4, x - 18 - tw)
            ty = y - 22 - th if y - 22 - th >= 4 else min(max(4, H - th - 4), y + 22)
            self.tip.SetPosition(tx, ty)
            self.tip.SetVisibility(1)
        for a in self._preview_actors:
            self.renderer.AddActor(a)
        self.render()

    # ------------------------------------------------ reference point / dynamic input
    REF_HOLD_MS = 500
    REF_KINDS = ("end", "joint", "midpoint", "center", "node", "intersection", "grid", "perpendicular")

    def _point_tool(self) -> bool:
        """A tool that places points and reads typed points the standard way."""
        tool = self.state.tool
        return bool(getattr(tool, "takes_typed_points", False)) and type(tool).typed is Tool.typed \
            and not getattr(tool, "picks_frames", False)

    def _track_hover(self, snap):
        """Rest the cursor on a snap point: after REF_HOLD_MS it becomes the reference."""
        if snap is None or snap.kind not in self.REF_KINDS or not self._point_tool():
            self._hover = None
            self._ref_timer.stop()
            return
        key = (tuple(round(float(c), 9) for c in snap.xyz), getattr(snap, "label", snap.kind))
        if self._ref is not None and np.allclose(self._ref[0], key[0]):
            return
        if self._hover is None or self._hover[0] != key[0]:
            self._hover = key
            self._ref_timer.start(self.REF_HOLD_MS)

    def _acquire_ref(self):
        if self._hover is None or not self._point_tool():
            return
        self._ref = (tuple(self._hover[0]), self._hover[1])
        unit, uf = self._length_unit()
        x, y, z = (c * uf for c in self._ref[0])
        self.state.status.emit(f"Reference point: {self._ref[1]} ({self._len_text(x)}, {self._len_text(y)}, "
                               f"{self._len_text(z)} {unit}) - "
                               "type the distance from it (1.5 towards the cursor, or dx,dy; Tab: next box); "
                               "Esc clears it")
        if self._last_xy:
            self._update_preview(*self._last_xy, keep_index=True)

    def drop_reference(self, redraw: bool = True):
        had = self._ref is not None
        self._ref = None
        self._hover = None
        self._ref_timer.stop()
        if had and redraw and self._last_xy:
            self._update_preview(*self._last_xy, keep_index=True)

    def _dim_base(self):
        """Where the dimension lines start: the reference point, else the last point."""
        if self._ref is not None:
            return self._ref[0]
        tool = self.state.tool
        if self._point_tool() and getattr(tool, "points", None):
            last = getattr(tool, "_raw_last", None)
            return tuple(last if last is not None else tool.points[-1])
        return None

    def _axis_names(self):
        return {"plan": ("dx", "dy"), "xz": ("dx", "dz"), "yz": ("dy", "dz")}.get(self.config.kind, ("dx", "dy"))

    def _offsets(self, base, cur):
        pl = self.plane()
        ub, vb = pl.to2(tuple(base))
        uc, vc = pl.to2(tuple(cur))
        return uc - ub, vc - vb

    def _dimension_actors(self, base, cur) -> list:
        """CAD temporary dimensions from ``base`` to the cursor: the two legs along the
        window axes, dashed, each with its length (display unit) on a label box."""
        du, dv = self._offsets(base, cur)
        if abs(du) < 1e-9 and abs(dv) < 1e-9:
            return []
        if self._box_mode() == "polar":
            return self._polar_dimension(base, du, dv)
        pl = self.plane()
        ub, vb = pl.to2(tuple(base))
        corner = pl.to3((ub + du, vb))
        b3, c3 = np.asarray(base, float), np.asarray(cur, float)
        corner = np.asarray(corner, float)
        color = scene.COLORS.get("tracking", scene.COLORS["snap"])
        segs = []
        if abs(du) > 1e-9:
            segs += [b3, corner]
        if abs(dv) > 1e-9:
            segs += [corner, c3]
        cam = self.renderer.GetActiveCamera()
        h = max(1, self.vtk_widget.height())
        per_px = 2.0 * cam.GetParallelScale() / h if cam.GetParallelProjection() else self._world_tolerance() / 10.0
        pts, lines = scene.dashed_segments(np.array(segs, float), max(per_px * 6.0, 1e-6))
        poly = vtk.vtkPolyData()
        poly.SetPoints(scene._points(pts))
        poly.SetLines(lines)
        out = [scene._actor_from_polydata(poly, color, max(1.0, scene.gsize("tracking_width")), lighting=False)]
        unit, uf = self._length_unit()
        nu, nv = self._axis_names()
        spots, texts = [], []
        if abs(du) > 1e-9:
            spots.append(0.5 * (b3 + corner))
            texts.append(f"{nu} {self._len_text(du * uf)}")
        if abs(dv) > 1e-9:
            spots.append(0.5 * (corner + c3))
            texts.append(f"{nv} {self._len_text(dv * uf)}")
        out.append(scene._text_labels(scene._points_of(spots), scene._strings(texts), color,
                                      scene._text_pt(0), background=True))
        return out

    def _polar_dimension(self, base, du: float, dv: float) -> list:
        """Drawing on from the last point (CAD dynamic dimensions): an aligned dimension
        beside the rubber line (extension lines, ticks, its length) and the angle from
        the 0° direction (+X, or the window's horizontal) as an arc with its value."""
        pl = self.plane()
        ub, vb = pl.to2(tuple(base))
        L = math.hypot(du, dv)
        if L < 1e-9:
            return []
        wpp = self._world_per_px()
        tu, tv = du / L, dv / L
        nu, nv = -tv, tu  # left of the line
        off, ext, tick = 18 * wpp, 22 * wpp, 5 * wpp
        P = lambda u, v: pl.to3((u, v))
        segs = []
        a0, a1 = (ub + nu * off, vb + nv * off), (ub + du + nu * off, vb + dv + nv * off)
        segs += [P(ub + nu * 3 * wpp, vb + nv * 3 * wpp), P(ub + nu * ext, vb + nv * ext)]  # extension lines
        segs += [P(ub + du + nu * 3 * wpp, vb + dv + nv * 3 * wpp), P(ub + du + nu * ext, vb + dv + nv * ext)]
        segs += [P(*a0), P(*a1)]  # the dimension line
        for (cu, cv) in (a0, a1):  # architectural ticks (45°)
            ku, kv = (tu + nu) * tick, (tv + nv) * tick
            segs += [P(cu - ku, cv - kv), P(cu + ku, cv + kv)]
        # angle: a dashed 0° line and an arc from 0° to the line
        ang = math.atan2(dv, du)
        r = min(0.4 * L, 70 * wpp)
        arc = []
        if r > 6 * wpp and abs(ang) > math.radians(0.5):
            n = max(6, int(abs(math.degrees(ang)) / 4))
            for k in range(n):
                t0, t1 = ang * k / n, ang * (k + 1) / n
                arc += [P(ub + r * math.cos(t0), vb + r * math.sin(t0)), P(ub + r * math.cos(t1), vb + r * math.sin(t1))]
        color = scene.COLORS.get("tracking", scene.COLORS["snap"])
        out = [self._lines_actor([(segs[k], segs[k + 1]) for k in range(0, len(segs), 2)], color, 1.4)]
        if arc:
            out.append(self._lines_actor([(arc[k], arc[k + 1]) for k in range(0, len(arc), 2)], color, 1.4))
            out.append(scene._dashed_lines_actor(self.doc.model, [P(ub, vb), P(ub + r * 1.35, vb)], color, 1.2))
        unit, uf = self._length_unit()
        spots = [P(0.5 * (a0[0] + a1[0]) + nu * 10 * wpp, 0.5 * (a0[1] + a1[1]) + nv * 10 * wpp)]
        texts = [self._len_text(L * uf)]
        if arc:
            spots.append(P(ub + 1.25 * r * math.cos(ang / 2), vb + 1.25 * r * math.sin(ang / 2)))
            texts.append(f"{math.degrees(ang):.1f}°")
        out.append(scene._text_labels(scene._points_of(spots), scene._strings(texts), color,
                                      scene._text_pt(0), background=True))
        return out

    def _ref_marker(self, xyz) -> list:
        """The reference point: a ring with a cross (CAD tracking point)."""
        r = self._world_tolerance() * 0.9
        c = np.asarray(xyz, float)
        cam = self.renderer.GetActiveCamera()
        vu = np.asarray(cam.GetViewUp(), float)
        vr = np.cross(np.asarray(cam.GetDirectionOfProjection(), float), vu)
        coords = []
        n = 24
        for k in range(n):
            a0, a1 = 2 * np.pi * k / n, 2 * np.pi * (k + 1) / n
            coords += [c + r * (np.cos(a0) * vr + np.sin(a0) * vu), c + r * (np.cos(a1) * vr + np.sin(a1) * vu)]
        coords += [c - 1.6 * r * vr, c + 1.6 * r * vr, c - 1.6 * r * vu, c + 1.6 * r * vu]
        lines = vtk.vtkCellArray()
        for k in range(len(coords) // 2):
            lines.InsertNextCell(2)
            lines.InsertCellPoint(2 * k)
            lines.InsertCellPoint(2 * k + 1)
        poly = vtk.vtkPolyData()
        poly.SetPoints(scene._points(np.array(coords, float)))
        poly.SetLines(lines)
        return [scene._actor_from_polydata(poly, scene.COLORS.get("tracking", scene.COLORS["snap"]), 2.0,
                                           lighting=False)]

    def _boxes_sep(self) -> str:
        return "<" if self._box_mode() == "polar" else ","

    def _box_values(self):
        """(first, second) numbers typed in the boxes (display units / degrees), None
        for an empty or unfinished box: the typed values lock the preview (CAD)."""
        boxes = self._boxes()
        if boxes is None:
            return None, None
        a, b, second = boxes
        held = getattr(self, "_held_second", "")

        def num(t):
            try:
                return float(t) if t not in ("", "-", ".", "-.") else None
            except ValueError:
                return None
        return num(a), (num(b) if second else num(held))

    def _locked_point(self, pt):
        """The cursor point with the typed box values applied: a typed length keeps the
        rubber line that long (only the angle follows the mouse), a typed angle keeps
        its direction, a typed dx / X keeps that coordinate ... (CAD lock)."""
        if pt is None or (not getattr(self, "_typed", "") and not getattr(self, "_held_second", "")):
            return pt  # nothing typed: the cursor as it is
        if self.config.kind == "3d" or not self._point_tool():
            return pt
        first, second = self._box_values()
        if first is None and second is None:
            return pt
        _unit, uf = self._length_unit()
        pl = self.plane()
        try:
            uc, vc = pl.to2(tuple(pt))
            mode = self._box_mode()
            if mode == "abs":
                u = first / uf if first is not None else uc
                v = second / uf if second is not None else vc
                return pl.to3((u, v))
            base = self._dim_base()
            if base is None:
                return pt
            ub, vb = pl.to2(tuple(base))
            du, dv = uc - ub, vc - vb
            if mode == "polar":
                L = first / uf if first is not None else math.hypot(du, dv)
                ang = math.radians(second) if second is not None else math.atan2(dv, du)
                if first is not None and second is None and math.hypot(du, dv) < 1e-12:
                    ang = 0.0
                return pl.to3((ub + L * math.cos(ang), vb + L * math.sin(ang)))
            u = ub + first / uf if first is not None else uc
            v = vb + second / uf if second is not None else vc
            return pl.to3((u, v))
        except Exception:
            return pt

    def _box_mode(self) -> str:
        """The two input boxes (CAD Dynamic Input): "polar" (Length, Angle - drawing on
        from the last point), "xy" (dx, dy - from a reference point) or "abs" (X, Y -
        the first point of a command, in the window's plane)."""
        tool = self.state.tool
        if self._ref is not None:
            return "xy"
        if getattr(tool, "points", None):
            return "polar"
        return "abs"

    def _boxes(self):
        """(first box, second box, typing in the second) from the typed text."""
        t = self._typed
        if t.startswith("#") or t.startswith("@"):
            return None
        sep = "<" if self._box_mode() == "polar" else ","
        other = "," if sep == "<" else "<"
        if other in t or t.count(sep) > 1:
            return None  # typed in the other form (3,4 / 6<30): shown as typed
        a, has, b = t.partition(sep)
        return a, b, bool(has)

    def _live(self):
        """The cursor's live values in the two boxes (display units / degrees)."""
        cur = self._last_cursor
        _unit, uf = self._length_unit()
        if cur is None:
            return 0.0, 0.0
        if self._box_mode() == "abs":
            u, v = self.plane().to2(tuple(cur))
            return u * uf, v * uf
        base = self._dim_base()
        if base is None:
            return 0.0, 0.0
        du, dv = self._offsets(base, cur)
        if self._box_mode() == "polar":
            return math.hypot(du, dv) * uf, math.degrees(math.atan2(dv, du))
        return du * uf, dv * uf

    def _dyn_text(self, unit: str, uf: float) -> list:
        """Tip lines of the dynamic input: two boxes, the live values of the cursor
        while a box is empty; [ ] marks the box being typed."""
        mode = self._box_mode()
        if (self._dim_base() is None and mode != "abs") or not self._accepts_typing() \
                or self.config.kind == "3d" or not self._point_tool():
            return []
        boxes = self._boxes()
        if boxes is None:
            return []
        a, b, second = boxes
        held = getattr(self, "_held_second", "")
        la, lb = self._live()
        if mode == "abs":
            na, nb = {"plan": ("X", "Y"), "xz": ("X", "Z"), "yz": ("Y", "Z")}.get(self.config.kind, ("X", "Y"))
            ua = ub = f" {unit}"
            head = "Point:  "
        elif mode == "polar":
            na, nb, ua, ub = "Length", "Angle", f" {unit}", "°"
            head = ""
        else:
            na, nb = self._axis_names()
            ua = ub = f" {unit}"
            head = f"From {self._ref[1]}:  " if self._ref is not None else "From last:  "
        lock = " (locked)"
        # the box being typed in: [typed_] - empty: [the cursor's value]; the other box: its
        # typed (locked) value or the cursor's
        live_a = self._len_text(la)
        live_b = f"{lb:.1f}" if ub == "°" else self._len_text(lb)
        fa = (f"[{a}_]{ua}" if a else f"[{live_a}]{ua}") if not second else \
            (f"{a}{ua}{lock}" if a else f"{live_a}{ua}")
        fb = (f"[{b}_]{ub}" if b else f"[{live_b}]{ub}") if second else \
            (f"{held}{ub}{lock}" if held else f"{live_b}{ub}")
        lines = [f"{head}{na} {fa}   {nb} {fb}"]
        if second:
            lines.append(f"Enter place · Tab {na}")
        elif mode == "polar":
            lines.append("type length, Enter · Tab angle · @dx,dy · #x,y,z")
        elif mode == "abs":
            lines.append(f"type {na}, Tab, {nb}, Enter · or click")
        else:
            lines.append("Tab next · Enter place · 1 value = toward cursor · #x,y,z")
        return lines

    def _fill_boxes(self, text: str) -> str:
        """An empty box takes the cursor's present value: ``5<`` -> ``5<{angle}``,
        ``1.5,`` -> ``1.5,{dy}``.  ``@dx,dy``: relative to the last point."""
        t = text.strip()
        if t.startswith("@"):
            return t[1:]
        if t.startswith("#"):
            return t
        for sep in ("<", ","):
            if t.count(sep) == 1 and ("<" if sep == "," else ",") not in t:
                a, _, b = t.partition(sep)
                if a.strip() and b.strip():
                    return t
                base, cur = self._dim_base(), self._last_cursor
                _unit, uf = self._length_unit()
                if self._box_mode() == "abs" and sep == "," and cur is not None:
                    u, v = self.plane().to2(tuple(cur))
                    a = a.strip() or f"{u * uf:.12g}"
                    b = b.strip() or f"{v * uf:.12g}"
                    return f"{a}{sep}{b}"
                if base is None or cur is None:
                    return t.strip(sep)
                du, dv = self._offsets(base, cur)
                if sep == "<":
                    a = a.strip() or f"{math.hypot(du, dv) * uf:.12g}"
                    b = b.strip() or f"{math.degrees(math.atan2(dv, du)):.12g}"
                else:
                    a = a.strip() or f"{du * uf:.12g}"
                    b = b.strip() or f"{dv * uf:.12g}"
                return f"{a}{sep}{b}"
        return t

    def _on_tab(self, back: bool = False) -> bool:
        """Tab: in the dynamic input first box <-> second box (what was typed in each
        box stays, CAD); where a click selects, the next of the objects under the cursor
        (Revit)."""
        if not self._accepts_typing() or self.config.kind == "3d" or not self._point_tool() or \
                (self._dim_base() is None and self._box_mode() != "abs"):
            return self.cycle_objects(back)
        boxes = self._boxes()
        if boxes is None:
            return False
        a, b, second = boxes
        sep = "<" if self._box_mode() == "polar" else ","
        if second:
            self._held_second = b  # back to the first box; the second keeps its value
            self._typed = a
        else:
            self._typed = a + sep + getattr(self, "_held_second", "")
            self._held_second = ""
        self._update_preview(*self._last_xy, keep_index=True)
        return True

    def _tracking_line_actor(self, track) -> vtk.vtkActor:
        """A tracking / extension guide (CAD object snap tracking): dashed, from its base
        point (the end of the line being extended, the previous point ...) through the
        snapped point and on across the window, dashes of a fixed size on the screen.
        Colour and line: Options > Graphics Colors (tracking, tracking_width)."""
        a, b = np.asarray(track[0], float), np.asarray(track[1], float)
        cam = self.renderer.GetActiveCamera()
        h = max(1, self.vtk_widget.height())
        w = max(1, self.vtk_widget.width())
        per_px = 2.0 * cam.GetParallelScale() / h if cam.GetParallelProjection() else self._world_tolerance() / 10.0
        d = b - a
        L = float(np.linalg.norm(d))
        far = b + (d / L) * per_px * 2.0 * max(w, h) if L > 1e-12 else b  # on past the cursor, off the screen
        pts, lines = scene.dashed_segments(np.array([a, far]), max(per_px * 9.0, 1e-6))
        poly = vtk.vtkPolyData()
        poly.SetPoints(scene._points(pts))
        poly.SetLines(lines)
        color = scene.COLORS.get("tracking", scene.COLORS["snap"])
        return scene._actor_from_polydata(poly, color, scene.gsize("tracking_width"), lighting=False)

    # ETABS draws a dot and a text at the snap location; here each snap kind has its
    # own marker shape so it can be told at a glance (CAD style)
    def _snap_marker(self, xyz, kind: str, snapped: bool) -> vtk.vtkActor:
        r = self._world_tolerance() * 0.7
        c = np.asarray(xyz, float)
        cam = self.renderer.GetActiveCamera()
        vu = np.asarray(cam.GetViewUp(), float)
        vd = np.asarray(cam.GetDirectionOfProjection(), float)
        vr = np.cross(vd, vu)
        from .snap_icons import FREE_SHAPES, strokes
        if not snapped:  # the free point: shape and size from Options > Graphics Colors / Sizes
            r *= scene.gsize("free_point_size")
        shape = strokes(kind) if snapped else FREE_SHAPES.get(scene.gchoice("free_point_shape"), FREE_SHAPES["cross"])
        coords = []
        for st in shape:
            for k in range(len(st) - 1):
                coords += [c + r * (st[k][0] * vr + st[k][1] * vu), c + r * (st[k + 1][0] * vr + st[k + 1][1] * vu)]
        lines = vtk.vtkCellArray()
        for k in range(len(coords) // 2):
            lines.InsertNextCell(2)
            lines.InsertCellPoint(2 * k)
            lines.InsertCellPoint(2 * k + 1)
        poly = vtk.vtkPolyData()
        poly.SetPoints(scene._points(np.array(coords, float)))
        poly.SetLines(lines)
        # no snap: the free-point marker (pink X cross by default; colour, shape, size and
        # line set in Options > Graphics Colors); a snap: the snap kind's own symbol
        color = scene.COLORS["snap"] if snapped else scene.COLORS.get("free_point", (0.93, 0.20, 0.62))
        width = 2.5 if snapped else scene.gsize("free_point_width")
        return scene._actor_from_polydata(poly, color, width, lighting=False)

    # ------------------------------------------------------------ capture
    def screenshot(self, path: str):
        self.end_all_interactions()  # full picture: labels back, no frame pending
        self.vtk_widget.GetRenderWindow().Render()
        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(self.vtk_widget.GetRenderWindow())
        w2i.ReadFrontBufferOff()
        w2i.Update()
        wr = vtk.vtkPNGWriter()
        wr.SetFileName(path)
        wr.SetInputConnection(w2i.GetOutputPort())
        wr.Write()

    # ---------------------------------------------------- compatibility API
    def set_tool(self, name: str):
        self.state.set_tool(name)

    def delete_selected(self):
        return self.state.delete_selected()

    def set_selection(self, frames=(), areas=(), points=()):
        self.state.set_selection(frames, areas, points)

    def hidden_objects(self):
        """(frames, areas, points) of the model this window does not show although they are in
        its view: made invisible, outside its view limits / cut away, or of a type switched off
        in its Display Options.  (Objects of other stories in a plan are not "hidden".)"""
        m = self.doc.model
        hf, ha, hp = (set(x) for x in self.hidden_now())
        o = self.display_options
        if hasattr(o, "shows_frame_type"):
            hf |= {f.name for f in m.frames.values() if not o.shows_frame_type(f.type)}
        if hasattr(o, "shows_area_type"):
            ha |= {a.name for a in m.areas.values() if not o.shows_area_type(a.type)}
        clip = self._cut_clip() if self.config.kind == "3d" else None
        if clip is not None:  # cut away entirely by the 3D Cut
            hf |= {f.name for f in m.frames.values() if f.name not in hf and self._seen_segment(f, clip) is None}
            ha |= {a.name for a in m.areas.values() if a.name not in ha and self._seen_polygon(a, clip) is None}
        return hf & set(m.frames), ha & set(m.areas), hp & set(m.points)

    def shown_objects(self):
        """(frames, areas, points) this window shows: what Select All takes (and Invert turns)."""
        m = self.doc.model
        if self.config.kind == "3d":
            hf, ha, hp = self.hidden_objects()
            return set(m.frames) - hf, set(m.areas) - ha, set(m.points) - hp
        vis = self.visible()
        frames = {f.name for f in m.frames.values() if vis(f)}
        return (frames, {a.name for a in m.areas.values() if vis(a)},
                {p for f in m.frames.values() if f.name in frames for p in (f.point_i, f.point_j)})

    def invert_selection(self):
        """Select > Invert: within what this window shows (a hidden object is neither taken
        nor dropped - Delete would otherwise remove what is not seen)."""
        st = self.state
        f, a, p = self.shown_objects()
        st.set_selection((st.frames - f) | (f - st.frames), (st.areas - a) | (a - st.areas),
                         (st.points - p) | (p - st.points))

    def select_all(self):
        if self.config.kind == "3d" and any(self.hidden_now()):
            # (objects made invisible / cut away are not taken: Delete would remove what is not seen)
            m, vis, clip = self.doc.model, self.visible(), self._cut_clip()
            hp = self.hidden_now()[2]
            frames = [f.name for f in m.frames.values() if vis(f) and self._seen_segment(f, clip) is not None]
            areas = [a.name for a in m.areas.values() if vis(a) and self._seen_polygon(a, clip) is not None]
            self.state.set_selection(frames, areas, [n for n in m.points if n not in hp])
            return
        self.state.select_all(None if self.config.kind == "3d" else self.visible())

    def clear_selection(self):
        self.state.clear_selection()

    def finalize(self):
        """Release the OpenGL context while the native window still exists (before Qt
        destroys it): otherwise VTK reports a flood of context errors on exit."""
        if getattr(self, "_finalized", False):
            return
        self._finalized = True
        self._frame_pending = False
        self._interactions = set()
        try:
            self.camera_animator.stop()
        except Exception:
            pass
        for t in (getattr(self, "_redraw_timer", None), getattr(self, "_frame_timer", None),
                  *getattr(self, "_idle_timers", {}).values()):
            if t is not None:
                t.stop()
        self.vtk_widget.release()
