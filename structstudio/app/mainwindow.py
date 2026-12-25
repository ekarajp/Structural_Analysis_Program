"""Main window: menus, toolbars (draw palette on the left), docks, tiled
model windows and the analysis runner."""
from __future__ import annotations

import json
import os
import time
import traceback
from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets

from .. import __version__, analyze
from ..model import ModelError
from . import dialogs, icons, theme
from .colors_dialog import GraphicsColorsDialog
from .document import Document
from .dialog_release import retire
from .icons import icon
from .menu_commands import MenuCommandsMixin
from .ref_ui import ReferenceCommandsMixin
from .panels import LogPanel, ModelExplorer, ResultsPanel
from .state import ViewState
from .viewport import ModelViewport
from .workspace import LAYOUT_LABELS, ViewportArea, WindowsDialog

DIAGRAMS = ["None", "P", "V2", "V3", "T", "M2", "M3", "F11", "F22", "F12", "M11", "M22", "M12", "V13", "V23"]
FRAME_COLORS = ["None", "P", "V2", "V3", "T", "M2", "M3", "Stress ratio"]



def use_english_numbers() -> None:
    """Numbers in every widget with Arabic digits 0-9, '.' decimals and no group
    separators - independent of the Windows region (a Thai region may otherwise
    show Thai digits in spin boxes and tables)."""
    loc = QtCore.QLocale(QtCore.QLocale.English, QtCore.QLocale.UnitedStates)
    loc.setNumberOptions(QtCore.QLocale.OmitGroupSeparator | QtCore.QLocale.RejectGroupSeparator)
    QtCore.QLocale.setDefault(loc)
    from . import numbers
    numbers._STATE["display_locale"] = loc.name()  # (not the user's choice of decimal sign)


# (key, label, shortcut, icon) grouped like the ETABS / SAP2000 draw toolbars
SELECT_TOOLS = [
    ("select", "Select Object (pointer / window / crossing)", "S", "select"),
    ("select_line", "Select by Intersecting Line", "Ctrl+L", "select_line"),
]
DRAW_TOOLS = [
    ("point", "Draw Joint Objects", "J", "point"),
    ("beam", "Draw Beam / Column / Brace (line)", "B", "beam"),
    ("quick_beam", "Quick Draw Beams (click grid segment)", "Shift+B", "quick_beam"),
    ("rigid_link", "Draw Rigid Links (joints move as one rigid body)", "R, L", "beam"),
    ("secondary_beams", "Quick Draw Secondary Beams", "Shift+E", "secondary_beams"),
    ("column", "Draw Columns (plan click)", "C, L", "column"),
    ("quick_column", "Quick Draw Columns (grid intersections)", "Shift+C", "quick_column"),
    ("brace", "Draw Braces", "Shift+R", "brace"),
    ("quick_brace", "Quick Draw Braces (click a bay in elevation)", "Shift+X", "quick_brace"),
    ("wall", "Draw Walls", "W", "wall"),
    ("quick_wall", "Quick Draw Walls", "Shift+W", "quick_wall"),
    ("slab", "Draw Floor / Slab (polygon)", "A", "slab"),
    ("rect_slab", "Draw Rectangular Floor", "Shift+R+A", "rect_slab"),
    ("quick_slab", "Quick Draw Floor (click grid cell)", "Shift+A", "quick_slab"),
    ("opening", "Draw Openings", "O, P", "opening"),
    ("strip", "Draw Design Strips (slab design)", "D, S", "strip"),
    ("panel_load", "Load Panel (drawn load area)", "Shift+P", "panel_load"),
    ("area_load", "Area Load (floors / walls)", "Ctrl+Alt+A", "area_load"),
    ("frame_load", "Frame Load", "Ctrl+Alt+F", "frame_load"),
    ("joint_load", "Joint Load", "Ctrl+Alt+J", "joint_load"),
]
# CAD modify commands (Revit / AutoCAD shortcuts: type the two letters in a window)
MODIFY_TOOLS = [
    ("move", "Move (base point, destination)", "M, V", "move"),
    ("copy", "Copy (base point, destinations)", "C, O", "copy"),
    ("reshape", "Reshape (drag the joints of the selection)", "R, S", "reshape"),
    ("rotate", "Rotate (centre, start, end / typed angle)", "R, O", "rotate"),
    ("mirror", "Mirror (draw the axis)", "M, M", "mirror"),
    ("offset", "Offset (parallel copy of a frame)", "O, F", "offset"),
    ("trim", "Trim (cut a frame at crossing frames / grids)", "T, R", "trim"),
    ("extend", "Extend (to the next frame / grid)", "E, X", "extend"),
]
TOOL_ITEMS = [(k, l, s) for k, l, s, _ in SELECT_TOOLS + DRAW_TOOLS + MODIFY_TOOLS]

# left palette, in ETABS workflow order: each entry is one button; a group of
# several tools becomes a fly-out button that remembers the last tool used
DRAW_PALETTE = [
    ("Select", ["select", "select_line"]),
    ("Reshape", ["reshape"]),  # drag joints: right under Select (the selection's own grips)
    ("Draw Joints", ["point"]),
    ("Draw Beams", ["beam", "quick_beam", "secondary_beams", "rigid_link"]),
    ("Draw Columns", ["column", "quick_column"]),
    # braces: drawn with the line tool (Draw Beam / Column / Brace); only the bay click here
    ("Quick Draw Braces", ["quick_brace"]),
    ("Draw Floors", ["slab", "rect_slab", "quick_slab"]),
    ("Draw Walls", ["wall", "quick_wall"]),
    ("Draw Openings", ["opening"]),
    ("Modify", ["move", "copy", "rotate", "mirror", "offset", "trim", "extend"]),
]
# the load tools are on the top Loads toolbar (the left palette: select, draw, modify only)
LOAD_PALETTE = ["area_load", "frame_load", "joint_load", "panel_load"]



def _build_tag() -> str:
    """' [candidate ...]' when started by a candidate launcher (STRUCTSTUDIO_BUILD_TAG), so
    the window shows which program build is running."""
    import os
    tag = os.environ.get("STRUCTSTUDIO_BUILD_TAG", "").strip()
    return f" [{tag}]" if tag else ""

def _is_backup(path: str) -> bool:
    """The program's own backup of a model file (Save keeps the version before as .bak)."""
    return path.lower().endswith(".json.bak")


def _beside_backup(path: str) -> str:
    """Where Save As starts for a model opened from a backup: beside it, a name of its own
    (never the project's)."""
    base = path[:-len(".bak")]
    stem = base[:-len(".ssj.json")] if base.lower().endswith(".ssj.json") else os.path.splitext(base)[0]
    return f"{stem}-from-backup.ssj.json"


_ABANDONED: list = []  # import threads of windows that closed while they ran (kept until they end)


class AnalysisWorker(QtCore.QThread):
    finished_ok = QtCore.Signal(object)
    failed = QtCore.Signal(str, object)  # message, issues (diagnostics.Issue list)
    progress = QtCore.Signal(float, str)

    def __init__(self, model, mode: str = "analysis"):
        super().__init__()
        self.model = model
        self.mode = mode  # analysis | check_mesh

    cancelled = QtCore.Signal()

    class Cancelled(Exception):
        pass

    def cancel(self):
        """Stop at the next progress step (between load cases / solver stages)."""
        self._cancel = True

    def _progress(self, p, msg):
        if getattr(self, "_cancel", False):
            raise AnalysisWorker.Cancelled()
        self.progress.emit(p, msg)

    def run(self):
        from .. import diagnostics as dg
        self._cancel = False
        try:
            if self.mode == "check_mesh":
                from ..api import check_mesh
                res = check_mesh(self.model, progress=self._progress)
            else:
                res = analyze(self.model, progress=self._progress)
            if self._cancel:
                raise AnalysisWorker.Cancelled()
            self.finished_ok.emit(res)
        except AnalysisWorker.Cancelled:
            self.cancelled.emit()
        except dg.AnalysisError as exc:
            self.failed.emit(f"{exc.code}: {exc.message}", exc.issues)
        except ModelError as exc:
            self.failed.emit(f"{exc.code}: {exc.message}", [dg.Issue("error", f"{exc.code}: {exc.message}")])
        except Exception:
            tb = traceback.format_exc()
            self.failed.emit(tb, [dg.Issue("error", "Internal error - please report it: "
                                           + tb.strip().splitlines()[-1])])


class ImportLossReview(QtWidgets.QDialog):
    """Review all omissions, including items beyond the short text report."""
    def __init__(self, parent, path, losses, counts):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setWindowTitle(f"Not imported - {os.path.basename(path)}")
        self.resize(720, 510)
        layout = QtWidgets.QVBoxLayout(self)
        if counts:
            self.counts = table = QtWidgets.QTableWidget(len(counts), 5)
            table.setHorizontalHeaderLabels(["Kind", "In file", "Read", "Skipped", "Rejected"])
            table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            table.verticalHeader().hide()
            for i, (kind, c) in enumerate(counts.items()):
                values = [kind] + [str(c.get(k, 0)) for k in ("source", "read", "skipped", "rejected")]
                for j, value in enumerate(values):
                    table.setItem(i, j, QtWidgets.QTableWidgetItem(value))
            table.resizeColumnsToContents()
            table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
            layout.addWidget(table, 1)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText(f"Find by object name or reason ({len(losses)} items)")
        self.search.setClearButtonEnabled(True)
        layout.addWidget(self.search)
        self.items = QtWidgets.QListView()
        source = QtCore.QStringListModel(losses, self)
        filtered = QtCore.QSortFilterProxyModel(self)
        filtered.setSourceModel(source)
        filtered.setFilterCaseSensitivity(QtCore.Qt.CaseInsensitive)
        self.items.setModel(filtered)
        self.items.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.items.setUniformItemSizes(True)
        self.items.setTextElideMode(QtCore.Qt.ElideNone)
        self.items.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.search.textChanged.connect(filtered.setFilterFixedString)
        layout.addWidget(self.items, 2)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.search.setFocus()


class ImportWorker(QtCore.QThread):
    """Imports a CSI file off the GUI thread (native files are converted by the
    installed program, which takes a while)."""

    finished_ok = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, path: str, encoding: Optional[str] = None):
        super().__init__()
        self.path = path
        self.encoding = encoding  # (the code page chosen for a file that does not say its own)

    def run(self):
        from ..io.importers import import_model
        try:
            self.finished_ok.emit(import_model(self.path, encoding=self.encoding) if self.encoding
                                  else import_model(self.path))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(MenuCommandsMixin, ReferenceCommandsMixin, QtWidgets.QMainWindow):
    def __init__(self, document: Optional[Document] = None, settings: Optional[QtCore.QSettings] = None):
        super().__init__()
        use_english_numbers()
        from . import enter_guard  # (Enter never presses a window's OK - the program's windows too)
        app_ = QtWidgets.QApplication.instance()
        if app_ is not None:
            enter_guard.install(app_)
        from . import dialog_release
        dialog_release.install()  # forms run with exec() are freed when they are done with
        self.doc = document or Document()
        self.qsettings = settings
        from . import numbers as _numbers
        if settings is not None:
            _numbers.load_mode(settings)  # Options > Number Format
        else:
            _numbers.set_mode("auto")
        self.setWindowTitle(f"Structural Studio {__version__}{_build_tag()}")
        self.resize(1600, 950)
        self.state = ViewState(self.doc, self)
        # Delete asks before removing what the active window hides
        self.state.hidden_of_active = lambda: self.viewport.hidden_objects()
        self.doc.name_hint = self._tool_title  # (Undo Draw Beam: what a tool's click made)
        # display theme + graphics colours (before any window is drawn)
        raw = settings.value("graphics/colors", "") if settings is not None else ""
        self.color_settings = theme.ColorSettings.from_json(raw if isinstance(raw, str) else "")
        self._apply_theme_globals(self.color_settings)
        self.views = ViewportArea(self.doc, self.state, settings)
        # Merge Joints / Move / grip drag onto a joint with different values: the user chooses
        from ..model import point_ops
        point_ops.CONFLICT_RESOLVER = self._ask_merge_choices
        self.setCentralWidget(self.views)
        for vp in self.views.viewports:
            self._join_window(vp)
        self.views.window_made.connect(self._join_window)
        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbars()
        self.doc.on_change(self._on_doc_change)
        self.doc.keep_with(self._keep)
        self._start_recovery()
        self.doc.ask_unlock = self._ask_unlock
        self.state.selection_changed.connect(self._selection_changed)
        self.state.status.connect(self._status)
        self.state.cursor_moved.connect(self.coord_label.setText)
        self.state.error.connect(self._error)
        self.state.tool_changed.connect(self._tool_changed)
        self.views.active_changed.connect(self._active_changed)
        self.views.display_applied.connect(self._sync_display_actions)
        self._build_hint_bar()
        self._worker: Optional[AnalysisWorker] = None
        self._on_doc_change("model")
        self._sync_display_actions()

    def _join_window(self, vp):
        """A model window's right clicks and drawn panels come to the program.  (24 Dec 2026: only the four windows made
        at the start were joined - windows 5 to 9 had no right-click menus.)"""
        vp.object_info_requested.connect(self.show_object_info)
        vp.hinge_requested.connect(self.follow_hinge)
        vp.background_menu_requested.connect(self.show_background_menu)
        vp.panel_requested.connect(self.add_panel_load)
        vp.intercept_right_click = self._pending_right_click
        if hasattr(self, "act_axes") and not self.act_axes.isChecked():
            vp.orientation.SetEnabled(False)

    def _limits_window(self, vp=None):
        """The 3-D window the view limits are for: this one if it is 3-D, else a 3-D window
        of the layout, else this one turned to 3-D."""
        vp = vp or self.views.active
        if vp.config.kind != "3d":
            other = next((v for v in self.views.visible_viewports() if v.config.kind == "3d"), None)
            if other is not None:
                vp = other
                vp.activate()
            else:
                vp.set_view("3d")
        return vp

    def toggle_cut_box(self, checked: bool):
        """View > 3D Cut Box: the 3-D cut of the active 3-D window on / off (off: nothing
        cut, all seen - the box kept for the next time)."""
        vp = self._limits_window() if checked else self.views.active
        cb = getattr(vp, "_cut_box", None)
        if not checked and vp.cut_on() and cb is not None and cb.active and not cb.handles:
            # (on, its handles hidden by Esc: the button brings them back - a second press turns it off)
            cb.set_handles(True)
            self.act_cutbox.blockSignals(True)
            self.act_cutbox.setChecked(True)
            self.act_cutbox.blockSignals(False)
            self.statusBar().showMessage("3D Cut: handles shown again - drag one to move the cut", 6000)
            return
        vp.set_cut(checked)

    def view_limits(self, vp=None):
        """3D Cut by Numbers (the 3-D Cut Box's right-click menu and the window's Limits button;
        no View-menu item of its own since 2026-11-30): the part of the building a 3-D window shows
        (this window if it is 3-D, else a 3-D window of the layout, else this one turned
        to 3-D)."""
        from .view_limits import ViewLimitsDialog
        vp = self._limits_window(vp)
        unit, k = vp._length_unit()
        had = vp.view_limits
        dlg = ViewLimitsDialog(self.doc.model, had, k, unit, vp.title.text(), self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        lim = dlg.values()
        if lim is None:  # (Show All: the box round all the building - the 3D Cut stays on)
            from .view_limits import ViewLimits
            lim = ViewLimits()
        lim.on = True
        vp.set_view_limits(lim)
        vp.set_cut(True)
        vp.flush()
        if getattr(vp, "_cut_box", None) is None or not vp._cut_box.active:  # (dragging the box: the view as it is)
            vp.fit()
        self.statusBar().showMessage("3D Cut: " + (lim.text(k, unit) if lim.any() else "nothing cut (the box round "
                                                                                    "all the building)"), 8000)

    @property
    def viewport(self) -> ModelViewport:
        """The active model window."""
        return self.views.active

    # ------------------------------------------------------------ layout
    def _build_docks(self):
        self.explorer = ModelExplorer(self.doc)
        self.tree = self.explorer.tree
        self.results = ResultsPanel(self.doc)
        self.results.object_marked.connect(self._spring_row_marked)
        self.logger = LogPanel()
        from .object_props import ObjectPropertiesPanel
        self.object_props = ObjectPropertiesPanel(self.state, self.doc)
        for title, widget, area in (
            ("Model", self.explorer, QtCore.Qt.LeftDockWidgetArea),
            ("Properties of Object", self.object_props, QtCore.Qt.LeftDockWidgetArea),
            ("Results", self.results, QtCore.Qt.BottomDockWidgetArea),
            ("Log", self.logger, QtCore.Qt.BottomDockWidgetArea),
        ):
            # the object name stays "Model" (saved window layouts and dock_model use it);
            # the title the user reads is "Model Explorer"
            dock = QtWidgets.QDockWidget("Model Explorer" if title == "Model" else title, self)
            dock.setWidget(widget)
            dock.setObjectName(title)
            self.addDockWidget(area, dock)
            setattr(self, "dock_" + title.lower().replace(" ", "_"), dock)
        self.tabifyDockWidget(self.dock_results, self.dock_log)
        # Assign / load commands: their form in a window of its own (Apply / OK / Cancel)
        from .object_props import AssignWindow
        self.assign_window = AssignWindow(self.state, self.doc, self)
        self.assign_panel = self.assign_window.panel
        # ETABS: the Properties of Object form sits below the Model Explorer
        self.splitDockWidget(self.dock_model, self.dock_properties_of_object, QtCore.Qt.Vertical)
        self.dock_results.raise_()
        # the drawing gets the room: Results / Log (bottom) start hidden; the toolbar
        # button and Options > Panels bring them back.  There is no right-hand raw
        # property panel: the common items are in Properties of Object (left), the
        # full list in right-click > Show Information and Properties.
        for dock in (self.dock_results, self.dock_log):
            dock.hide()
        self.panel_actions = {}
        for key, dock, tip in (
                ("model", self.dock_model, "Model explorer (left)"),
                ("properties_of_object", self.dock_properties_of_object, "Properties of Object (left)"),
                ("results", self.dock_results, "Results tables (bottom)"),
                ("log", self.dock_log, "Messages / log (bottom)")):
            a = dock.toggleViewAction()
            a.setToolTip(f"Show / hide: {tip}")
            self.panel_actions[key] = a
        self.tree.item_selected.connect(self._tree_selected)
        self.tree.object_activated.connect(lambda attr, name: self.locate_object(attr, name, zoom=True))
        self.tree.set_clicked.connect(self._tree_set_clicked)
        self.tree.story_clicked.connect(self._tree_story_clicked)
        self.tree.object_action.connect(self._tree_object_action)

    def _make(self, text, slot, shortcut=None, checkable=False, checked=False, icon_name=None, tip=None):
        a = QtGui.QAction(text, self)
        if icon_name:
            a.setIcon(icon(icon_name))
            a.setProperty("icon_name", icon_name)
        if shortcut:
            a.setShortcut(shortcut)
        a.setCheckable(checkable)
        a.setChecked(checked)
        a.setToolTip(tip or (f"{text} ({shortcut})" if shortcut else text))
        from .menus import guarded_call
        import inspect
        try:
            takes_arg = any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
                            for p in inspect.signature(slot).parameters.values())
        except (TypeError, ValueError):
            takes_arg = False
        if takes_arg:
            a.triggered.connect(lambda checked=False, s=slot: guarded_call(s, self, checked, name=a.text()))
        else:
            a.triggered.connect(lambda checked=False, s=slot: guarded_call(s, self, name=a.text()))
        return a

    def _menu_tool(self, cid: str, icon_name: str, tip: Optional[str] = None):
        """The menu's action for a command, with an icon, for a toolbar (None if the
        command does not exist)."""
        a = self.menu_actions.get(cid)
        if a is None or a.property("planned"):
            return None
        a.setIcon(icon(icon_name))
        a.setProperty("icon_name", icon_name)
        sc = a.shortcut().toString()
        if tip:
            a.setToolTip(tip if (not sc or sc in tip) else f"{tip} ({sc})")
        return a

    def _build_actions(self):
        st = self.state
        self.tool_actions = {}
        self.tool_group = QtGui.QActionGroup(self)
        for key, label, shortcut, ic in SELECT_TOOLS + DRAW_TOOLS + MODIFY_TOOLS:
            sc = shortcut if "+" not in shortcut or shortcut.count("+") == 1 else None
            a = self._make(label, lambda _=False, k=key: st.set_tool(k), sc, checkable=True,
                           checked=(key == "select"), icon_name=ic)
            self.tool_group.addAction(a)
            self.tool_actions[key] = a
        # Load Panel: a small window of panel commands (draw, edit shape / load, move, copy, delete)
        pa = self.tool_actions["panel_load"]
        pa.triggered.disconnect()
        pa.triggered.connect(lambda _=False: self.show_panel_commands())
        # Move = the CAD Move command (Ctrl+M as in ETABS, or M V); exact distances are typed
        # in the window (dx,dy,dz), which replaces the old ETABS Move form
        self.act_move = self.tool_actions["move"]
        self.act_move.setShortcuts([QtGui.QKeySequence("Ctrl+M"), QtGui.QKeySequence("M, V")])
        self.act_move.setToolTip("Move (Ctrl+M or M V): base point, destination - or type dx,dy,dz")
        self.act_replicate = self._make("Array / Replicate to Stories...", self.edit_replicate_tabs, "Ctrl+R",
                                        icon_name="replicate")
        self.act_divide = self._make("Divide Frames...", self.edit_divide, icon_name="divide")
        self.act_delete = self._make("Delete", lambda: st.delete_selected(), "Del", icon_name="delete")
        self.act_undo = self._make("Undo", lambda: self.doc.undo(), "Ctrl+Z", icon_name="undo")
        self.act_redo = self._make("Redo", lambda: self.doc.redo(), "Ctrl+Y", icon_name="redo")
        self.act_run = self._make("Run Analysis", self.run_analysis, "F5", icon_name="run")
        self.act_check_mesh = self._make("Check Mesh", self.check_mesh, icon_name="check_mesh",
                                         tip="Check Mesh: find the fine mesh of the floors and walls (solves the "
                                             "model on several meshes; slower) - then tick Use fine mesh")
        self.act_use_fine = self._make("Use Fine Mesh", self.set_fine_mesh, checkable=True,
                                       tip="Analyse with the fine mesh found by Check Mesh")
        self.act_lock = self._make("Lock Model", self.toggle_lock, checkable=True, icon_name="unlock",
                                   tip="Lock / Unlock Model: after an analysis the model is locked; "
                                       "unlocking deletes the analysis results")
        self.act_tension_side = self._make(
            "Moment Diagrams on Tension Side", self.set_moment_tension_side, checkable=True,
            checked=self.color_settings.option("moment_tension_side"),
            tip="Positive moment drawn below a beam and negative above (off: plotted along the local axis)")
        self.act_plan_below = self._make(
            "Plan Diagrams: Positive Below / Right", self.set_plan_positive_below, checkable=True,
            checked=self.color_settings.option("plan_positive_below"),
            tip="In a plan, every diagram turned into the plan has its positive side the same way: "
                "below horizontal members, right of vertical ones (off: above / left)")
        # snapping: toolbar toggles for the common snaps, the Snap Options form for all
        raw = self.qsettings.value("draw/snap", "") if self.qsettings is not None else ""
        from .snap import SnapOptions
        st.snap = SnapOptions.from_json(raw if isinstance(raw, str) else "", self.doc.model.units.factor("length"))

        def snap_toggle(key):
            def f(c):
                st.snap.set(key, c)
                self.apply_snap_options(st.snap)
            return f

        self.snap_actions = {}
        self.act_snap_grid = self._make("Snap to grid intersections", snap_toggle("grid"),
                                        checkable=True, checked=st.snap.grid, icon_name="snap_grid")
        self.act_snap_pts = self._make("Snap to joints", snap_toggle("joints"),
                                       checkable=True, checked=st.snap.joints, icon_name="snap_point")
        self.act_snap_mid = self._make("Snap to line ends and midpoints", snap_toggle("ends_midpoints"),
                                       checkable=True, checked=st.snap.ends_midpoints, icon_name="snap_mid")
        self.act_snap_lines = self._make("Snap to lines and edges (nearest)", snap_toggle("lines"),
                                         checkable=True, checked=st.snap.lines, icon_name="snap_line")
        self.act_snap_perp = self._make("Snap to perpendicular projections", snap_toggle("perpendicular"),
                                        checkable=True, checked=st.snap.perpendicular, icon_name="snap_perp")
        self.act_snap_int = self._make("Snap to intersections", snap_toggle("intersections"),
                                       checkable=True, checked=st.snap.intersections, icon_name="snap_int")
        self.act_snap_ortho = self._make("Orthogonal tracking", snap_toggle("ortho"),
                                         checkable=True, checked=st.snap.ortho, icon_name="snap_ortho")
        self.act_snap_only = self._make("Draw Using Snap Only", self.toggle_snap_only, checkable=True,
                                        checked=st.snap.snap_only)
        self.snap_actions = {"grid": self.act_snap_grid, "joints": self.act_snap_pts,
                             "ends_midpoints": self.act_snap_mid, "lines": self.act_snap_lines,
                             "perpendicular": self.act_snap_perp, "intersections": self.act_snap_int,
                             "ortho": self.act_snap_ortho, "snap_only": self.act_snap_only}
        # every other snap / guide of the Snap Options form gets its toggle too (Snap To menu,
        # status bar), so each can be switched on and off in one click
        from .snap import SNAP_ITEMS
        for key, label, hint in SNAP_ITEMS:
            if key not in self.snap_actions:
                a = self._make(label, snap_toggle(key), checkable=True, checked=st.snap.enabled(key), tip=hint)
                self.snap_actions[key] = a

        def osnap_toggle(c):
            st.snap.osnap = bool(c)
            self.apply_snap_options(st.snap)
        self.act_osnap = self._make("Object Snaps On (master switch)", osnap_toggle, checkable=True,
                                    checked=st.snap.osnap,
                                    tip="All object snaps on / off at once (joints, ends, grid, lines ...); "
                                        "tracking (ortho, polar, alignment) keeps its own switch")
        self.snap_actions["osnap"] = self.act_osnap
        self.act_snap_options = self._make("Snap Options...", self.draw_snap_options, icon_name="snap_options")
        self.act_select_all = self._make("Select All (active window)", lambda: self.viewport.select_all(),
                                         "Ctrl+A", icon_name="select_all")
        self.act_select_prev = self._make("Get Previous Selection", st.previous_selection, "Ctrl+P",
                                          icon_name="select_previous")
        self.act_select_clear = self._make("Clear Selection", st.clear_selection, "Ctrl+Shift+A",
                                           icon_name="select_clear")
        self.act_theme_toggle = self._make("Dark / Light Mode", self.toggle_theme, icon_name="theme",
                                           tip="Switch between dark and light display (Window menu)")
        self.layout_actions = {}
        group = QtGui.QActionGroup(self)
        group.setExclusionPolicy(QtGui.QActionGroup.ExclusionPolicy.ExclusiveOptional)  # none: own arrangement
        for key, label in LAYOUT_LABELS.items():
            a = self._make(label, lambda _=False, k=key: self.views.set_layout(k), checkable=True,
                           checked=(key == self.views.layout_name), icon_name="layout_" + key)
            group.addAction(a)
            self.layout_actions[key] = a
        self.act_new_window = self._make("New Model Window", self.new_model_window, icon_name="layout_1",
                                         tip="Open one more model window (up to 9) beside the active one; "
                                             "drag its title to place it, double-click it to take it out")
        self.views.layout_changed.connect(self._layout_changed)
        self.grid_mode_actions = {}
        gm_group = QtGui.QActionGroup(self)
        for mode, label in dialogs.GRID_MODE_LABELS.items():
            a = self._make(label.replace("  ", " "), lambda _=False, k=mode: self.set_grid_mode(k), checkable=True,
                           tip="X, Y grid lines + stories" if mode == "story" else "X, Y, Z grid lines")
            gm_group.addAction(a)
            self.grid_mode_actions[mode] = a
        # ---- navigation (ETABS Zoom / Pan / Rotate toolbar)
        self.nav_actions = {}
        for key, label, sc, ic, tip in (
                ("rotate", "Rotate 3D View", "Ctrl+Shift+R", "rotate3d",
                 "Left-drag rotates the 3D view (also: right-drag, Shift + middle-drag, arrow keys)"),
                ("pan", "Pan", "Ctrl+Shift+P", "pan", "Left-drag pans the view (also: middle-drag, Ctrl + arrows)"),
                ("zoom_window", "Rubber Band Zoom", "Ctrl+Shift+Z", "zoom_window",
                 "Drag a rectangle around the region to enlarge")):
            a = self._make(label, lambda c, k=key: st.set_nav_mode(k if c else None), sc, checkable=True,
                           icon_name=ic, tip=f"{label} ({sc}) - {tip}. Esc returns to Select.")
            self.nav_actions[key] = a
        st.nav_changed.connect(self._sync_nav)
        self.act_zoom_in = self._make("Zoom In One Step", lambda: self.viewport.zoom(1.25), None,
                                      icon_name="zoom_in", tip="Zoom in (also: mouse wheel at the cursor, +)")
        self.act_zoom_out = self._make("Zoom Out One Step", lambda: self.viewport.zoom(0.8), None,
                                       icon_name="zoom_out", tip="Zoom out (also: mouse wheel, -)")
        self.act_full_view = self._make("Restore Full View", lambda: self.viewport.fit(), "F",
                                        icon_name="zoom_full",
                                        tip="Fit the whole model in the active window (F, double-click the wheel)")
        self.act_default_3d = self._make("Default 3D View", lambda: self.viewport.default_3d(), None,
                                         icon_name="view_3d",
                                         tip="Active window to the standard 3D view direction (Home in a 3D window "
                                             "restores it too)")
        self.view_actions = {}
        for key, label in (("plan", "Plan view"), ("3d", "3D view"), ("xz", "Elevation X-Z"), ("yz", "Elevation Y-Z")):
            self.view_actions[key] = self._make(label, lambda _=False, k=key: self.viewport.set_view(k),
                                                icon_name="view_" + key, tip=f"{label} in the active window")

    def _build_menus(self):
        """Menu bar in the ETABS layout (see :mod:`.menus`)."""
        st = self.state
        # ---- checkable / shared actions used by menus and toolbars
        self.act_labels = self._make("Object Labels", self.toggle_labels, "L", checkable=True)
        self.act_extrude = self._make("Extruded View (real sections)", self.toggle_extrude, "Ctrl+E", checkable=True,
                                      checked=False, icon_name="extrude",
                                      tip="Draw members with their real cross-sections and areas with their "
                                          "thickness (Ctrl+E)")
        self.act_limits = self._make("3D Cut by Numbers...", lambda: self.view_limits(),
                                     tip="Building View Limits by numbers: X / Y / Z limits or by stories "
                                         "(this 3-D window)")
        self.act_cutbox = self._make("3D Cut Box", self.toggle_cut_box, checkable=True, checked=False,
                                     icon_name="view_limits",
                                     tip="3D Cut on / off in this 3-D window - off: nothing cut, all seen (the box "
                                         "kept).  On: drag the handle of a face of the box to cut the model there "
                                         "(it holds to grid lines and levels; Shift: free); right click on a handle: "
                                         "Reset Box and more; Esc: hide the handles - this button shows them "
                                         "again.  The model is not changed.")
        self.act_display = self._make("Set Display Options...", lambda: self.views.edit_display(), "Ctrl+W",
                                      icon_name="display",
                                      tip="Display Settings")
        self.act_grid = self._make("Show Grid Lines", lambda c: self.views.set_option_all("grid_lines", c),
                                   "Ctrl+D", checkable=True, checked=True, icon_name="grid",
                                   tip="Show / hide the grid lines (Ctrl+D)")
        self.act_bubbles = self._make("Show Grid Bubbles (A, B, 1, 2)",
                                      lambda c: self.views.set_option_all("grid_bubbles", c), checkable=True,
                                      checked=True)
        self.act_grid_dims = self._make("Show Grid Dimensions (plans)",
                                        lambda c: self.views.set_option_all("grid_dimensions", c), checkable=True,
                                        checked=False, tip="The spacings of the grid lines as dimension chains "
                                                           "in the plan windows (always shown in Grid Mode)")
        self.act_grid_vertical = self._make("Show Vertical Grid Lines in 3D",
                                            lambda c: self.views.set_option_all("grid_vertical", c),
                                            checkable=True, checked=True,
                                            tip="Column lines at the grid intersections in 3D windows")
        self.act_story_plane = self._make("Show Bounding Plane (plan story in 3D)",
                                          lambda c: self.views.set_option_all("story_plane", c), checkable=True,
                                          checked=True)
        self.act_reference = self._make("Show Reference Lines (through joints)",
                                        lambda c: self.views.set_option_all("reference_lines", c), checkable=True,
                                        checked=False, tip="Reference lines through every joint, "
                                                           "parallel to the global axes (own colour)")
        self.reference_menu = QtWidgets.QMenu("Reference Lines", self)
        self.reference_menu.addAction(self.act_reference)
        self.reference_menu.addSeparator()
        self.reference_dir_actions = {}
        for key, label in (("reference_x", "Parallel to X"), ("reference_y", "Parallel to Y"),
                           ("reference_z", "Parallel to Z")):
            a = self._make(label, lambda c, k=key: self.views.set_option_all(k, c), checkable=True, checked=True)
            self.reference_menu.addAction(a)
            self.reference_dir_actions[key] = a
        self.grid3d_menu = QtWidgets.QMenu("Grid in 3D Windows", self)
        self.grid3d_actions = {}
        g3 = QtGui.QActionGroup(self)
        from .display import GRID_3D, GRID_3D_LABELS
        for k in GRID_3D:
            a = self._make(GRID_3D_LABELS[k], lambda _=False, k=k: self.views.set_option_all("grid_3d", k),
                           checkable=True, checked=(k == "all"))
            g3.addAction(a)
            self.grid3d_menu.addAction(a)
            self.grid3d_actions[k] = a
        # where the grid dimensions are written in plans (choosing one shows them)
        self.grid_dims_menu = QtWidgets.QMenu("Grid Dimensions Place (plans)", self)
        self.grid_dim_actions = {}
        from .display import GRID_DIM_LABELS, GRID_DIM_X, GRID_DIM_Y
        for field_, keys, what in (("grid_dim_x", GRID_DIM_X, "X spacings"), ("grid_dim_y", GRID_DIM_Y, "Y spacings")):
            grp = QtGui.QActionGroup(self)
            for k in keys:
                a = self._make(f"{what}: {GRID_DIM_LABELS[k]}",
                               lambda _=False, f_=field_, k=k: self._grid_dims_at(f_, k), checkable=True,
                               checked=(k in ("top", "left")))
                grp.addAction(a)
                self.grid_dims_menu.addAction(a)
                self.grid_dim_actions[(field_, k)] = a
            self.grid_dims_menu.addSeparator()
        self.act_axes = self._make("Show Axes", self.toggle_axes, checkable=True, checked=True,
                                   tip="Global axes marker in the corner of every window")
        self.act_deformed = self._make("Deformed shape", self.toggle_deformed, checkable=True)
        self.act_mesh = self._make("Show Analysis Mesh", self.toggle_mesh, checkable=True,
                                   tip="Show the analysis mesh of the floors and walls (red dots: where columns, "
                                       "joints and beams are tied into it)")
        self.act_reactions = self._make("Reactions", self.toggle_deformed, checkable=True)
        # theme / colour choices (Options menu)
        self.theme_group = QtGui.QActionGroup(self)
        self.theme_actions = {}
        for t in theme.THEMES:
            a = self._make(theme.THEME_LABELS[t] + " mode", lambda _=False, t=t: self.set_theme(t), checkable=True,
                           checked=(t == self.color_settings.theme))
            self.theme_group.addAction(a)
            self.theme_actions[t] = a
        self.color_by_group = QtGui.QActionGroup(self)
        self.color_by_actions = {}
        for b in theme.COLOR_BY:
            a = self._make(theme.COLOR_BY_LABELS[b], lambda _=False, b=b: self.set_color_by(b), checkable=True,
                           checked=(b == self.color_settings.color_by))
            self.color_by_group.addAction(a)
            self.color_by_actions[b] = a
        # Grid Mode (Edit > Edit Grids on Screen): its tools are on the Grid Mode toolbar only
        for key, label, sc in (("grid_select", "Select Grid Lines", None), ("grid_line", "Draw Grid Line", None),
                               ("grid_offset", "Offset Grid Line", None), ("grid_move", "Move Grid Lines", None),
                               ("grid_copy", "Copy Grid Lines", None)):
            a = self._make(label, lambda _=False, k=key: self._grid_tool(k), checkable=True)
            self.tool_group.addAction(a)
            self.tool_actions[key] = a
        self.act_grid_mode = self._make(
            "Edit Grids on Screen", lambda on: st.set_grid_mode(on), "G, G", checkable=True, icon_name="grid",
            tip="Grid Mode: draw, select, move, copy, offset and delete grid lines in the plan windows like CAD "
                "- the model is shown faded and is not changed.  The grid lines are the same as in Edit "
                "Stories and Grid Systems (table).  Esc or Done leaves the mode")
        st.grid_mode_changed.connect(self._grid_mode_changed)
        store = self.settings_store()
        v = store.value("grid/move_objects", False)
        self.doc.glue_grids = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
        self.act_glue_grids = self._make(
            "Move Objects with Grid Lines", self.set_glue_grids, checkable=True, checked=self.doc.glue_grids,
            tip="Off (default): moving a grid line - on screen or a new ordinate in the table - moves only the "
                "line.  On: the joints on it, and the members on them, move with it")
        v = store.value("stories/move_objects", True)
        self.doc.stories_carry = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
        self.act_carry_stories = self._make(
            "Keep Objects on Their Stories", self.set_stories_carry, checkable=True, checked=self.doc.stories_carry,
            tip="On (default): a new story height or elevation (Edit Stories) moves the objects of the story "
                "with it, as the stories are the levels the objects are on.  Off: only the levels change")
        # measure tools (View > Measure) are tools like the draw commands
        for key, label in (("measure_line", "Measure Line"), ("measure_area", "Measure Area"),
                           ("measure_angle", "Measure Angle")):
            a = self._make(label, lambda _=False, k=key: st.set_tool(k), checkable=True)
            self.tool_group.addAction(a)
            self.tool_actions[key] = a

        from .start_page import StartDialog
        self.act_start_page = self._make("Show Start Page at Startup", self.set_start_page_at_startup, checkable=True,
                                         checked=StartDialog.show_at_startup(self.settings_store()))
        # ---- command id -> existing action
        acts = {f"tool.{k}": a for k, a in self.tool_actions.items()}
        acts.update({
            "edit.glue_joints": self.act_glue_grids, "edit.carry_stories": self.act_carry_stories,
            "edit.grids_on_screen": self.act_grid_mode,
            "edit.undo": self.act_undo, "edit.redo": self.act_redo, "edit.delete": self.act_delete,
            "edit.move": self.act_move, "edit.divide_frames": self.act_divide, "edit.replicate": self.act_replicate,
            "analyze.run": self.act_run, "analyze.lock": self.act_lock,
            "analyze.check_mesh": self.act_check_mesh, "analyze.use_fine_mesh": self.act_use_fine,
            "view.display": self.act_display, "view.limits": self.act_limits, "view.cut_box": self.act_cutbox, "view.zoom_window": self.nav_actions["zoom_window"],
            "view.full": self.act_full_view, "view.zoom_in": self.act_zoom_in, "view.zoom_out": self.act_zoom_out,
            "view.pan": self.nav_actions["pan"], "view.rotate": self.nav_actions["rotate"],
            "view.default_3d": self.act_default_3d, "view.3d": self.view_actions["3d"],
            "view.labels": self.act_labels, "view.extrude": self.act_extrude, "view.axes": self.act_axes,
            "select.add.all": self.act_select_all, "select.previous": self.act_select_prev,
            "select.clear": self.act_select_clear,
            "options.bounding_plane": self.act_story_plane, "options.start_page": self.act_start_page,
            "draw.snap_only": self.act_snap_only, "draw.snap_options": self.act_snap_options,
            "options.model_explorer": self.dock_model.toggleViewAction(),
            "options.moment_tension": self.act_tension_side,
            "options.plan_positive_below": self.act_plan_below,
            "display.mesh": self.act_mesh,
            "window.theme": self.act_theme_toggle,
        })
        acts.update(self.reference_actions())  # References: show in this window, snap
        cmds_extra = {"analyze.problems": self.show_analysis_issues,
                      "edit.find": lambda: self.find_box.focus_for_typing()}
        cmds = self.menu_commands()
        cmds.update(self.reference_commands())
        cmds.update(cmds_extra)
        cmds.update({
            "file.new": self.new_model, "file.open": self.open_model, "file.save": self.save_model,
            "file.save_as": self.save_model_as, "file.import_csi": self.import_csi,
            "file.start_page": self.show_start_page,
        })
        for k in acts:
            cmds.pop(k, None)
        from .menus import MenuBuilder
        self.menu_builder = MenuBuilder(self, acts, cmds, self.menu_fillers(), self._make)
        self.menus = self.menu_builder.build(self.menuBar())
        self.menu_actions = self.menu_builder.actions
        self._menu_icons()

    MENU_ICONS = {"define.point_springs": "spring_point", "define.line_springs": "spring_line", "define.area_springs": "spring_area",
                  "define.link_properties": "spring_link", "define.soil": "soil_profile", "assign.point_springs": "spring_point",
                  "assign.line_springs": "spring_line", "assign.area_springs": "spring_area", "assign.wall_springs": "spring_area"}

    def _menu_icons(self):
        """(24 Dec 2026, the owner's ask) The spring commands have their picture in the menus - the same where a spring is
        defined and where it is assigned."""
        for cid, name in self.MENU_ICONS.items():
            a = self.menu_actions.get(cid)
            if a is not None and not a.property("planned") and not a.property("icon_name"):
                a.setIcon(icon(name))
                a.setProperty("icon_name", name)
        for a in self.menus["Define"].actions():
            if a.menu() is not None and a.text().replace("&", "") == "Spring Properties":
                a.setIcon(icon("spring_point"))
                a.setProperty("icon_name", "spring_point")

    def _build_toolbars(self):
        """Top toolbars, one per category, in the order of the work (as the ETABS /
        SAP2000 / SAFE toolbars):

        row 1 - the model:  File | Edit | Define (materials, sections) | Loads (patterns,
                 cases, combinations) | Analyze | Find ......... grid system (right end)
        row 2 - looking at it:  View (directions, zoom, pan, rotate) | Display (options,
                 grid, extruded sections, load assigns) | Results (case, mode, shapes,
                 reactions, forces, diagram, colours, tables)

        Window layouts, panels and the theme are in the Window menu."""
        def bar(title, name):
            tb = self.addToolBar(title)
            tb.setObjectName(name)
            tb.setIconSize(QtCore.QSize(22, 22))
            return tb

        def add_cmds(tb, items):
            for cid, ic, tip in items:
                a = self._menu_tool(cid, ic, tip)
                if a is not None:
                    tb.addAction(a)

        # =============================================================== row 1
        top = bar("File", "main")
        add_cmds(top, (("file.new", "file_new", "New Model"), ("file.open", "file_open", "Open"),
                       ("file.save", "file_save", "Save")))
        edit = bar("Edit", "edit")
        for a in (self.act_undo, self.act_redo):
            edit.addAction(a)
        dfn = bar("Define", "define")
        self.define_toolbar = dfn
        add_cmds(dfn, (("define.materials", "materials", "Material Properties"),
                       ("define.frame_sections", "frame_sections", "Frame Sections"),
                       ("define.slab_sections", "slab_sections", "Slab / Wall Sections")))
        # (owner's ask, 17 Dec 2026) the menu's Deck / Precast Sections with an icon like its neighbours
        a_ = self.menu_actions.get("define.deck_sections")
        if a_ is not None:
            a_.setIcon(icon("deck_sections"))
            a_.setProperty("icon_name", "deck_sections")
        loads = bar("Loads", "loads")
        # workflow order: define the load patterns / cases / combinations, then assign loads
        add_cmds(loads, (("define.load_patterns", "load_patterns", "Load Patterns"),
                         ("define.load_cases", "load_cases", "Load Cases"),
                         ("define.combos", "combos", "Load Combinations")))
        loads.addSeparator()
        for k in LOAD_PALETTE:  # drawing / assigning loads (area, panel, frame, joint)
            loads.addAction(self.tool_actions[k])
        ana = bar("Analyze", "analyze")
        # Check Model before Run: duplicates, overlaps, zero-length / zero-area objects ...
        a = self._menu_tool("analyze.check", "check_model", "Check Model: duplicate or overlapping members, "
                            "joints not merged, objects with no length / area, missing definitions")
        if a is not None:
            ana.addAction(a)
        ana.addAction(self.act_run)
        # (the fine mesh is found / chosen in Assign > Floor Auto Mesh Options and the Analyze menu:
        # not used often enough for the toolbar)
        self._sync_fine_mesh()
        ana.addAction(self.act_lock)
        self._build_rebar_toolbar(bar)
        find = bar("Find", "find")
        from .find_ui import FindBox
        self.find_box = FindBox(lambda: self.doc.model, self.go_to_find_hit,
                                lambda t: self.statusBar().showMessage(t, 10000), self)
        find.addWidget(self.find_box)
        # grid-system "persona" switch (like Affinity's Photo / Designer / Publisher
        # personas): X·Y·Story <-> X·Y·Z, any time (undoable).  Last on the row and
        # pushed to its right end: a mode of the whole model, set apart from commands
        persona = self.addToolBar("Grid System")
        persona.setObjectName("grid_system")
        persona.setMovable(False)
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        persona.addWidget(spacer)
        self.grid_switch = dialogs.GridModeSwitch()
        self.persona_bar = persona
        self._style_grid_switch()
        self.grid_switch.mode_changed.connect(self.set_grid_mode)
        persona.addWidget(self.grid_switch)

        # =============================================================== row 2
        self.addToolBarBreak()
        # ---- view: directions, then zoom / pan / rotate (ETABS "View" / "Zoom" toolbars)
        nav = bar("View", "navigation")
        for a in self.view_actions.values():
            nav.addAction(a)
        nav.addSeparator()
        for a in (self.nav_actions["zoom_window"], self.act_full_view, self.act_zoom_in, self.act_zoom_out,
                  self.nav_actions["pan"], self.nav_actions["rotate"]):  # (3D view: the first button)
            nav.addAction(a)
        self.nav_toolbar = nav
        # ---- display: how the model is drawn, and its load assignments
        disp = bar("Display", "display")
        for a in (self.act_display, self.act_grid, self.act_extrude, self.act_cutbox):
            disp.addAction(a)
        disp.addSeparator()
        disp.addWidget(QtWidgets.QLabel(" Loads "))
        self.load_box = QtWidgets.QComboBox()
        self.load_box.setMinimumWidth(100)
        self.load_box.setToolTip("Show the loads of a load pattern (Load > Show Loads: several patterns, a load "
                                 "case or a combination, and which load types)")
        self.load_box.currentTextChanged.connect(self._display_changed)
        disp.addWidget(self.load_box)
        # which loads: joint / frame / area / panel, or the panel loads as applied to members
        self.load_kind_button = QtWidgets.QToolButton()
        self.load_kind_button.setText("Show")
        self.load_kind_button.setToolTip("Which loads are displayed")
        self.load_kind_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        lk_menu = QtWidgets.QMenu(self.load_kind_button)
        self.load_kind_actions = {}
        from .scene import LOAD_KIND_LABELS
        for key in ("joint", "frame", "area", "panel", "applied"):
            a = QtGui.QAction(LOAD_KIND_LABELS[key], self)
            a.setCheckable(True)
            a.setChecked(key in self.state.load_kinds)
            a.toggled.connect(lambda on, k=key: self._load_kind_toggled(k, on))
            lk_menu.addAction(a)
            self.load_kind_actions[key] = a
        lk_menu.addSeparator()
        for text, kinds in (("All loads", {"joint", "frame", "area", "panel"}),
                            ("Only loads on members (panels applied)", {"joint", "frame", "applied"}),
                            ("Only panel loads", {"panel"})):
            a = QtGui.QAction(text, self)
            a.triggered.connect(lambda _=False, kk=kinds: self.set_load_kinds(kk))
            lk_menu.addAction(a)
        self.load_kind_button.setMenu(lk_menu)
        disp.addWidget(self.load_kind_button)
        # ---- results: which case, which shape / force, tables (ETABS Display toolbar F4-F8)
        res = bar("Results", "results")
        res.addWidget(QtWidgets.QLabel(" Case "))
        self.case_box = QtWidgets.QComboBox()
        self.case_box.setMinimumWidth(130)
        self.case_box.currentTextChanged.connect(self._case_chosen)
        res.addWidget(self.case_box)
        res.addWidget(QtWidgets.QLabel(" Mode "))
        self.mode_box = QtWidgets.QSpinBox()
        self.mode_box.setRange(0, 999)
        self.mode_box.setSpecialValueText("-")
        # a typed number counts on Enter / leaving the box (typing "12" must not draw
        # mode 1 first); the arrows still step at once
        self.mode_box.setKeyboardTracking(False)
        self.mode_box.setToolTip("Mode number (Enter to show a typed number)")
        self.mode_box.valueChanged.connect(self._display_changed)
        res.addWidget(self.mode_box)
        res.addSeparator()
        add_cmds(res, (("display.undeformed", "undeformed", "Undeformed Shape (F4)"),
                       ("display.deformed", "deformed", "Deformed Shape (F6)"),
                       ("display.reactions", "reactions", "Support Reactions (F7)"),
                       ("display.frame_forces", "frame_forces", "Frame Forces (F8)")))
        res.addWidget(QtWidgets.QLabel(" Diagram "))
        self.diagram_box = QtWidgets.QComboBox()
        self.diagram_box.addItems(DIAGRAMS)
        self.diagram_box.setToolTip("Member force diagram (P V2 V3 T M2 M3) or shell contour (F11 ... V23)")
        self.diagram_box.currentTextChanged.connect(self._display_changed)
        res.addWidget(self.diagram_box)
        res.addWidget(QtWidgets.QLabel(" Colour "))
        self.frame_color_box = QtWidgets.QComboBox()
        self.frame_color_box.addItems(FRAME_COLORS)
        self.frame_color_box.setToolTip(
            "Colour the members along their length by a result (blue small - red large).\n"
            "Stress ratio = elastic |P|/A + |M2|/S22 + |M3|/S33 over fy (steel) or fc' (concrete),\n"
            "shown in ratio colours (0.5 / 0.7 / 0.9 / 1.0) - an indication, not a design check.\n"
            "Lines or real sections: the Extrude button (Display toolbar, Ctrl+E).")
        self.frame_color_box.currentTextChanged.connect(self._display_changed)
        res.addWidget(self.frame_color_box)
        res.addSeparator()
        # panel toggles live in the Window menu; Tables also here, next to the results
        self.act_tables = self.panel_actions["results"]
        self.act_tables.setText("Tables")
        self.act_tables.setIcon(icon("tables"))
        self.act_tables.setProperty("icon_name", "tables")
        self.act_tables.setToolTip("Show / hide the Results tables (Ctrl+T) - use it after an analysis")
        res.addAction(self.act_tables)
        self.results_toolbar = res
        # ---- left: select / draw / edit / snap palette (vertical, like ETABS)
        left = QtWidgets.QToolBar("Draw and Select")
        left.setObjectName("draw")
        left.setOrientation(QtCore.Qt.Vertical)
        left.setIconSize(QtCore.QSize(26, 26))
        self.draw_toolbar = left
        self.palette_buttons = {}
        # every tool its own button by default ("ui/palette" replaces the former key that
        # defaulted to the compact palette)
        raw = self.qsettings.value("ui/palette", "full") if self.qsettings is not None else "full"
        self.palette_mode = raw if raw in ("compact", "full") else "full"
        self.act_palette_mode = self._make("Show every tool (full palette)", self.toggle_palette_mode,
                                           checkable=True, checked=self.palette_mode == "full",
                                           icon_name="palette",
                                           tip="Left palette: compact (tools of a group in a drop-down) or "
                                               "full (every tool as its own button)")
        self._fill_palette()
        for k, a in getattr(self, "palette_mode_actions", {}).items():
            a.setChecked(k == self.palette_mode)
        self.addToolBar(QtCore.Qt.LeftToolBarArea, left)
        self._build_snap_bar()
        self._restore_toolbars()
        self.coord_label = QtWidgets.QLabel("")
        self.lock_label = QtWidgets.QToolButton()
        self.lock_label.setDefaultAction(self.act_lock)
        self.lock_label.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.lock_label.setAutoRaise(True)
        self.lock_label.setVisible(False)
        # the state of the results against the model, always in sight: a message of a
        # selection or a command (shown at the left) never covers it (P-D)
        self.results_label = QtWidgets.QLabel("")
        self.results_label.setObjectName("results_state")
        self.statusBar().addPermanentWidget(self.results_label)
        self.statusBar().addPermanentWidget(self.lock_label)
        self.statusBar().addPermanentWidget(self.coord_label)
        # the units of the model, lower right corner (as ETABS / SAP2000): click to change
        from .units_ui import UnitsButton
        self.units_button = UnitsButton(lambda: self.doc.model.units, self.change_units, self.options_units, self,
                                        get_display=lambda: self.doc.model.display_units,
                                        set_display=self.set_display_units,
                                        get_project=self.project_units,
                                        save_project=self.save_project_units)
        self.statusBar().addPermanentWidget(self.units_button)

    def _fill_palette(self):
        """(Re)build the left palette in the current mode.  Compact: one button per
        group with a drop-down (ETABS style); full: every tool its own button."""
        left = self.draw_toolbar
        for btn in self.palette_buttons.values():
            if btn is not None:
                btn.deleteLater()
        self.palette_buttons = {}
        left.clear()
        full = self.palette_mode == "full"
        left.setIconSize(QtCore.QSize(22, 22) if full else QtCore.QSize(26, 26))
        edit = [self.act_replicate, self.act_divide, self.act_delete]
        sel = [self.act_select_all, self.act_select_prev, self.act_select_clear]
        if full:
            # every tool its own button; a window too short for one column gets a second one
            from .flyout import PaletteGrid
            items = []
            for title, keys in DRAW_PALETTE:
                if items and title in ("Draw Joints", "Loads", "Modify"):
                    items.append(None)  # a thin line between categories: select | draw | loads | modify
                items += [self.tool_actions[k] for k in keys]
                self.palette_buttons[title] = None
            items += [None] + edit + [None] + sel + [None, self.act_palette_mode]
            self.palette_grid = PaletteGrid(items, left.iconSize(), left)
            left.addWidget(self.palette_grid)
            self._fit_palette()
            return
        self.palette_grid = None
        for title, keys in DRAW_PALETTE:
            if title in ("Draw Joints",):
                left.addSeparator()  # select | draw groups
            self._palette_button(left, title, keys)
        left.addSeparator()  # draw | edit
        # (Move / Copy / Rotate ... are in the Modify fly-out above; snaps live in the status bar)
        for a in edit:
            left.addAction(a)
        left.addSeparator()  # edit | selection
        for a in sel:
            left.addAction(a)
        left.addSeparator()
        left.addAction(self.act_palette_mode)

    def _fit_palette(self):
        """Full palette: flow into more columns when the window is not tall enough."""
        grid = getattr(self, "palette_grid", None)
        if grid is None:
            return
        cw = self.centralWidget()
        # the room the toolbar gives the grid: the dock area's height less the grid's own offset in
        # the toolbar (handle, margins).  The palette no longer sets the window's minimum height,
        # so this is the window's real height, not one the palette pushed up (no feedback loop).
        h = (cw.height() if cw is not None and cw.height() > 50 else self.height() - 120)
        h -= max(grid.y(), 0) + 6
        grid.set_available_height(h)
        self.draw_toolbar.updateGeometry()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if getattr(self, "palette_grid", None) is not None:
            QtCore.QTimer.singleShot(0, self._fit_palette)

    def changeEvent(self, ev):
        """Maximised / restored / minimised and back: every model window draws again once
        the new size is settled (a native VTK window may not be told to repaint)."""
        super().changeEvent(ev)
        if ev.type() in (QtCore.QEvent.WindowStateChange, QtCore.QEvent.ActivationChange):
            views = getattr(self, "views", None)
            if views is not None and not getattr(views, "_closing", False):
                QtCore.QTimer.singleShot(60, views.render_all)
                QtCore.QTimer.singleShot(250, views.render_all)

    # status bar snap strip (AutoCAD style): one click per snap / guide
    SNAP_BAR = [("osnap", "SNAP"), ("grid", "GRID"), ("ortho", "ORTHO"), ("polar", "POLAR"),
                ("alignment", "TRACK"), ("extensions", "EXT"), ("perpendicular", "PERP"),
                ("length_increments", "INC")]

    def _build_snap_bar(self):
        bar = QtWidgets.QWidget()
        bar.setObjectName("snap_bar")
        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(1)
        self.snap_buttons = {}
        for key, text in self.SNAP_BAR:
            b = QtWidgets.QToolButton()
            self.snap_actions[key].setIconText(text)  # the button's label (menus show the full text)
            b.setDefaultAction(self.snap_actions[key])
            b.setAutoRaise(True)
            b.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
            b.setToolTip(self.snap_actions[key].toolTip())
            self.snap_buttons[key] = b
            lay.addWidget(b)
        more = QtWidgets.QToolButton()
        more.setText("\u25be")
        more.setToolTip("All snaps and guides, Snap Options...")
        more.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(more)
        self._fill_snap_menu(menu)
        more.setMenu(menu)
        more.setAutoRaise(True)
        lay.addWidget(more)
        self.snap_bar = bar
        self._style_snap_bar()
        self.statusBar().addPermanentWidget(bar)

    def _style_snap_bar(self):
        bar = getattr(self, "snap_bar", None)
        if bar is None:
            return
        from .theme import UI
        u = UI.get(getattr(self, "color_settings", None).theme if getattr(self, "color_settings", None) else "light",
                   UI["light"])
        bar.setStyleSheet(
            "QToolButton { font-size: 11px; font-weight: 600; padding: 1px 5px; border-radius: 3px;"
            f" color: {u['text']}; }}"
            f"QToolButton:checked {{ background: {u['accent']}; color: white; }}"
            "QToolButton:!checked { color: gray; }")

    def _fill_snap_menu(self, menu):
        """Draw > Snap To and the status bar menu: every snap and guide, one place."""
        from .snap import SNAP_ITEMS
        menu.addAction(self.act_osnap)
        menu.addSeparator()
        guides = ("ortho", "polar", "alignment", "length_increments", "angle_increments")
        for key, _, _ in SNAP_ITEMS:
            if key not in guides:
                menu.addAction(self.snap_actions[key])
        menu.addSeparator()
        for key in guides:
            menu.addAction(self.snap_actions[key])
        menu.addSeparator()
        menu.addAction(self.act_snap_only)
        menu.addAction(self.act_snap_options)

    def set_palette_mode(self, mode: str):
        self.palette_mode = "full" if mode == "full" else "compact"
        self.act_palette_mode.blockSignals(True)
        self.act_palette_mode.setChecked(self.palette_mode == "full")
        self.act_palette_mode.blockSignals(False)
        for k, a in getattr(self, "palette_mode_actions", {}).items():
            a.setChecked(k == self.palette_mode)
        if self.qsettings is not None:
            self.qsettings.setValue("ui/palette", self.palette_mode)
        self._fill_palette()

    # ---- Window > Toolbars: which top toolbars are shown (kept in the settings)
    def top_toolbars(self):
        return [tb for tb in self.findChildren(QtWidgets.QToolBar)
                if tb.parent() is self and self.toolBarArea(tb) == QtCore.Qt.TopToolBarArea]

    def set_toolbar_visible(self, name: str, on: bool):
        for tb in self.top_toolbars():
            if tb.objectName() == name:
                tb.setVisible(bool(on))
        self._save_toolbars()

    def show_all_toolbars(self):
        for tb in self.findChildren(QtWidgets.QToolBar):
            if tb.parent() is self:
                tb.show()
        self._save_toolbars()

    def _save_toolbars(self):
        if self.qsettings is not None:
            hidden = [tb.objectName() for tb in self.top_toolbars() if tb.isHidden()]
            self.qsettings.setValue("ui/hidden_toolbars", ",".join(hidden))

    def _restore_toolbars(self):
        raw = self.qsettings.value("ui/hidden_toolbars", "") if self.qsettings is not None else ""
        hidden = {n for n in str(raw or "").split(",") if n}
        for tb in self.top_toolbars():
            if tb.objectName() in hidden:
                tb.hide()

    def fill_toolbars_menu(self, menu: QtWidgets.QMenu):
        menu.clear()
        for tb in self.top_toolbars():
            a = menu.addAction(tb.windowTitle())
            a.setCheckable(True)
            a.setChecked(not tb.isHidden())
            a.setObjectName("toolbar:" + tb.objectName())
            a.toggled.connect(lambda on, n=tb.objectName(): self.set_toolbar_visible(n, on))
        menu.addSeparator()
        menu.addAction("Show All Toolbars", self.show_all_toolbars)

    def toggle_palette_mode(self, checked: bool):
        self.set_palette_mode("full" if checked else "compact")

    def _palette_button(self, bar: QtWidgets.QToolBar, title: str, keys) -> None:
        """One palette button; several tools make a CAD-style fly-out: pressing the
        face opens the group's tools in a row beside the button at once (no arrow,
        no vertical menu), and the face shows the tool picked last."""
        from .flyout import FlyoutButton
        acts = [self.tool_actions[k] for k in keys]
        if len(acts) == 1:
            bar.addAction(acts[0])
            self.palette_buttons[title] = None
            return
        btn = FlyoutButton(title, acts, bar, side="right" if bar.orientation() == QtCore.Qt.Vertical else "down")
        btn.setIconSize(bar.iconSize())
        bar.addWidget(btn)
        self.palette_buttons[title] = btn

    def _sync_nav(self, mode: str):
        for k, a in self.nav_actions.items():
            a.blockSignals(True)
            a.setChecked(k == mode)
            a.blockSignals(False)

    def _tool_title(self):
        t = getattr(getattr(self, "state", None), "tool", None)
        if t is None or getattr(t, "name", "select") in ("select", "select_line"):
            return None
        return t.title or t.name.replace("_", " ").title()

    def _sync_undo_names(self):
        """Undo / Redo say which command they take back (Undo Move, Redo Delete)."""
        for a, can, name, word in ((self.act_undo, self.doc.can_undo, self.doc.undo_name(), "Undo"),
                                   (self.act_redo, self.doc.can_redo, self.doc.redo_name(), "Redo")):
            a.setEnabled(can)
            text = f"{word} {name}" if can and name else word
            if a.text() != text:
                a.setText(text)
                sc = a.shortcut().toString()
                a.setToolTip(f"{text} ({sc})" if sc else text)

    # ----------------------------------------------------------- handlers
    def _keep(self):
        """The case, step, loads and the windows shown, for when a file that was to take the model's place cannot
        (Document._taking_over)."""
        boxes = [(b, b.currentText()) for b in (self.load_box, self.case_box, self.diagram_box, self.frame_color_box)]
        ticks = [(a, a.isChecked()) for a in (self.act_deformed, self.act_reactions)]
        mode, display = self.mode_box.value(), self.state.window_display()
        views = [vp.keep() for vp in self.views.viewports]

        def back():
            for b in [b for b, _t in boxes] + [self.mode_box] + [a for a, _on in ticks]:
                b.blockSignals(True)
            for b, t in boxes:
                b.setCurrentIndex(b.findText(t))
            self._sync_mode_range()
            self.mode_box.setValue(mode)
            for a, on in ticks:
                a.setChecked(on)
            for b in [b for b, _t in boxes] + [self.mode_box] + [a for a, _on in ticks]:
                b.blockSignals(False)
            self.state.set_display(**display)
            self._sync_results_state()
            for v in views:
                v()
        return back

    def _on_doc_change(self, what: str):
        if what == "file" and not self.doc.dirty and getattr(self, "recovery", None) is not None:
            self.recovery.clear()  # (saved: nothing to recover)
        if what == "model" and getattr(self, "_issues_serial", None) is not None:
            self._current_issues()  # another project opened: the last one's problems list goes
        dlg = getattr(self, "_issues_dlg", None)
        if what == "model" and dlg is not None and not dlg.stale:
            try:  # the same project changed: the open list is out of date (said, not used as is)
                if self.doc.model.to_json() != getattr(self, "_issues_model", None):
                    dlg.mark_stale()
            except Exception:
                dlg.mark_stale()
        if what in ("lock", "results", "model", "units", "replaced"):
            self._sync_lock()
            self._sync_fine_mesh()
        self.setWindowTitle(f"Structural Studio {__version__}{_build_tag()} - {self.doc.title}")
        self._sync_undo_names()
        if what == "model":
            self._sync_grid_mode()
            if self.doc.notes or self.doc.duplicates:  # after the command has finished speaking
                QtCore.QTimer.singleShot(0, self._report_command_notes)
            self._follow_model_units()
            if getattr(self, "units_button", None) is not None:
                self.units_button.refresh()
            self.load_box.blockSignals(True)
            cur = self.load_box.currentText()
            multi = self.load_box.currentData() == self.LOAD_SELECTION
            self.load_box.clear()
            self.load_box.addItems(["(none)"] + list(self.doc.model.load_patterns))
            if multi and self.state.load_factors:
                self.load_box.addItem(self.state.load_title or "(selection)", self.LOAD_SELECTION)
                self.load_box.setCurrentIndex(self.load_box.count() - 1)
            elif cur:
                self.load_box.setCurrentText(cur)
            self.load_box.blockSignals(False)
        if what in ("results", "model", "replaced"):
            self._reconcile_window_cases()
        if what in ("results", "model"):
            self.case_box.blockSignals(True)
            cur = self.case_box.currentText()
            self.case_box.clear()
            if self.doc.results is not None:
                self.case_box.addItems(list(self.doc.results.cases) + list(self.doc.model.load_combinations))
                if cur:
                    self.case_box.setCurrentText(cur)
            self.case_box.blockSignals(False)
            self._display_changed()

    def _follow_model_units(self):
        """The values typed in the Properties of Object form and the snap settings
        are in the model's units: when the units change (Display Units, undo, a model
        opened or created in other units) they are converted with it.  Forms show
        values in the model's display units (Options > Display Units)."""
        from ..display_units import DisplayUnits
        from . import forms
        forms.DISPLAY["units"] = DisplayUnits.of(self.doc.model)
        # the values themselves are converted by the shared ViewState (convert_units), the
        # first to hear of the change, so a window never sees half-converted values

    def _frame_color(self):
        box = getattr(self, "frame_color_box", None)
        t = box.currentText() if box is not None else ""
        return None if t in ("", "None") else t

    def _mode_count(self, case: str) -> int:
        """Number of modes of ``case`` (0: not a modal case / no results)."""
        res = self.doc.results
        r = getattr(res, "cases", {}).get(case) if res is not None and case else None
        md = getattr(r, "modal", None)
        return len(md.periods) if md is not None else 0

    def _sync_mode_range(self):
        """Mode numbers 1 .. modes of the case shown (none for other cases)."""
        n = self._mode_count(self.case_box.currentText())
        top = n if n else 0
        if self.mode_box.maximum() != top:
            self.mode_box.blockSignals(True)
            self.mode_box.setMaximum(top)
            self.mode_box.blockSignals(False)

    def _case_chosen(self, case: str):
        """A modal case shows its first mode at once (it has nothing else to show); any other case
        starts without a mode."""
        r = getattr(self.doc.results, "cases", {}).get(case) if self.doc.results is not None else None
        if r is not None and getattr(r, "type", "") == "Modal" and self._mode_count(case):
            self._sync_mode_range()
            if self.mode_box.value() == 0:
                self.mode_box.blockSignals(True)
                self.mode_box.setValue(1)
                self.mode_box.blockSignals(False)
        self._sync_results_state()
        self._display_changed()

    def _display_changed(self, *_):
        self._sync_mode_range()
        mode = self.mode_box.value()
        d = self.diagram_box.currentText()
        lp = self.load_box.currentText()
        multi = self.load_box.currentData() == self.LOAD_SELECTION  # Load > Show Loads: patterns / case / combo
        from . import scene
        case = self.case_box.currentText() or None
        self.state.set_display(display_case=case,
                               display_hinges=scene.DISPLAY.get("hinges", "performance"),
                               display_step=(scene.DISPLAY.get("nl_step") or {}).get(case),
                               display_pick=scene.DISPLAY.get("hinge_pick"),
                               display_mode=mode if mode > 0 else None,
                               display_diagram=None if d == "None" else d,
                               display_frame_color=self._frame_color(),
                               deformed=self.act_deformed.isChecked(),
                               show_reactions=self.act_reactions.isChecked(),
                               load_pattern=None if lp in ("", "(none)") or multi else lp,
                               load_factors=self.state.load_factors if multi else None,
                               load_title=self.state.load_title if multi else "")
        self._say_trace()

    def _shown_step(self, case: str):
        """The step of a pushover the active window shows (None: the last)."""
        from . import scene
        return scene.view_step(self.state)

    def displacement_trace_text(self) -> str:
        """What the coloured deformed shape on screen shows at its largest value: the value and
        unit, where, the signed components, the case / item, the time when there is one and
        what kind of value it is ("" when no deformed shape of a case is shown) - P-F."""
        res, case = self.doc.results, self.case_box.currentText()
        if res is None or not case or not self.act_deformed.isChecked() or self.mode_box.value() > 0:
            return ""
        try:
            from . import scene
            return " | ".join(scene.trace_lines(self.doc.model, res.displacement_trace(case, step=self._shown_step(case))))
        except Exception:
            return ""

    def joint_trace_text(self, point: str) -> str:
        """The displacement the deformed shape on screen gives joint ``point`` - value, unit,
        signed components, case / item, time, kind ("" when no deformed shape is shown or the
        joint has no result) - P-F: any joint, not only the largest."""
        res, case = self.doc.results, self.case_box.currentText()
        if res is None or not case or not self.act_deformed.isChecked() or self.mode_box.value() > 0:
            return ""
        try:
            from . import scene
            return " | ".join(scene.trace_lines(self.doc.model, res.displacement_trace(case, point=point,
                                                                                        step=self._shown_step(case))))
        except Exception:
            return ""

    def diagram_trace_text(self) -> str:
        """Where the diagram or contour on screen is largest: the value with its sign and
        unit, the member or area and the place, the case / item and the kind of value ("" when
        none is shown) - P-F.  Of the frames / areas selected when there are some."""
        res, case = self.doc.results, self.case_box.currentText()
        d = self.diagram_box.currentText()
        if res is None or not case or d in ("", "None") or self.mode_box.value() > 0:
            return ""
        try:
            from . import scene
            from ..results import FORCE_LABELS
            st = self.state
            if d in FORCE_LABELS:
                tr = res.frame_trace(case, d, [f for f in st.frames if f in self.doc.model.frames] or None)
            else:
                tr = res.shell_trace(case, d, [a for a in st.areas if a in self.doc.model.areas] or None)
            return " | ".join(scene.value_trace_lines(self.doc.model, tr))
        except Exception:
            return ""

    def _say_trace(self):
        parts = []
        text = self.displacement_trace_text()
        if text:
            parts.append("Max displacement: " + text)
        text = self.diagram_trace_text()
        if text:
            parts.append("Largest: " + text)
        if parts:
            self.state.status.emit("  ||  ".join(parts))
        elif getattr(self, "_trace_said", False):  # (the diagram is off: its largest value goes too)
            self.statusBar().clearMessage()
        self._trace_said = bool(parts)

    LOAD_SELECTION = "__show_loads__"

    def show_loads_dialog(self):
        """Load > Show Loads: load types and patterns / a case / a combination, in one form."""
        from .load_display import ShowLoadsDialog
        m = self.doc.model
        if not m.load_patterns:
            return QtWidgets.QMessageBox.information(self, "Show Loads", "No load patterns are defined.")
        st = self.state
        cur = dict(st.load_factors) if st.load_factors else ({st.load_pattern: 1.0} if st.load_pattern else {})
        d = ShowLoadsDialog(m, st.load_kinds, cur, st.load_title, self)
        if not d.exec():
            return
        if d.hidden:
            self.load_box.setCurrentIndex(0)  # (none)
            return
        try:
            factors, title = d.selection()
        except (ValueError, KeyError) as exc:  # nothing ticked: say so, change nothing
            QtWidgets.QMessageBox.information(self, "Show Loads", str(exc))
            return
        kinds = d.kinds() or {"joint", "frame", "area", "panel"}
        self.set_load_kinds(kinds)
        self._set_load_box(factors, title)

    def _set_load_box(self, factors: dict, title: str):
        """The toolbar's Loads box shows the choice: one pattern as itself, else its title."""
        box = self.load_box
        box.blockSignals(True)
        i = box.findData(self.LOAD_SELECTION)
        if i >= 0:
            box.removeItem(i)
        single = len(factors) == 1 and abs(next(iter(factors.values())) - 1.0) < 1e-12 and not title.startswith(("Case ", "Combination "))
        if single:
            box.setCurrentText(next(iter(factors)))
            self.state.load_factors, self.state.load_title = None, ""
        else:
            box.addItem(title, self.LOAD_SELECTION)
            box.setCurrentIndex(box.count() - 1)
            self.state.load_factors, self.state.load_title = dict(factors), title
        box.blockSignals(False)
        self._display_changed()
        # (the state already holds the new choice, so set_display saw nothing new: the
        # windows are told here - the first OK shows the loads, with their current factors)
        self.state.display_changed.emit()

    # ------------------------------------------------------- load display
    def _load_kind_toggled(self, key: str, on: bool):
        kinds = set(self.state.load_kinds)
        if on:
            kinds.add(key)
            if key == "applied":  # loads as they reach the members: no panels / floor loads
                kinds.discard("panel")
                kinds.discard("area")
            elif key in ("panel", "area"):
                kinds.discard("applied")
        else:
            kinds.discard(key)
        self.set_load_kinds(kinds)

    def set_load_kinds(self, kinds):
        self.state.load_kinds = set(kinds)
        for k, a in self.load_kind_actions.items():
            a.blockSignals(True)
            a.setChecked(k in self.state.load_kinds)
            a.blockSignals(False)
        self.state.display_changed.emit()

    # ---------------------------------------------------- right-click forms
    # ------------------------------------------------------------ load panels
    PANEL_COMMANDS = (("draw", "Draw Panel", "Draw a new load panel (corners), then set its loads"),
                      ("shape", "Edit Panel Shape", "Pick a panel, then draw its new outline"),
                      ("load", "Edit Panel Load", "Pick panels, then change their loads"),
                      ("move", "Move Panel", "Pick panels, then move them (base point, destination)"),
                      ("copy", "Copy Panel", "Pick panels, then copy them"),
                      ("delete", "Delete Panel", "Pick panels, then delete them"))

    def show_panel_commands(self):
        """Load > Load Panel: a small window with the panel commands.  Panels can be picked
        only in these commands (elsewhere the floors / members under them are picked)."""
        dlg = getattr(self, "_panel_commands", None)
        if dlg is None:
            dlg = QtWidgets.QDialog(self)
            dlg.setWindowTitle("Load Panel")
            dlg.setWindowFlag(QtCore.Qt.Tool, True)
            dlg.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
            lay = QtWidgets.QVBoxLayout(dlg)
            lay.setSpacing(4)
            dlg.buttons = {}
            for key, label, tip in self.PANEL_COMMANDS:
                b = QtWidgets.QPushButton(label)
                b.setToolTip(tip)
                b.setStyleSheet("text-align: left; padding: 4px 10px;")
                b.clicked.connect(lambda _=False, k=key: (dlg.accept(), self.panel_command(k)))
                lay.addWidget(b)
                dlg.buttons[key] = b
            dlg.rejected.connect(self._recheck_tool_action)
            self._panel_commands = dlg
        self._recheck_tool_action()
        dlg.adjustSize()
        if not dlg.isVisible():
            g = self.geometry()
            dlg.move(g.x() + 240, g.y() + 140)
        dlg.show()
        dlg.raise_()

    def _recheck_tool_action(self):
        """The Load Panel button is a command, not a tool: the current tool stays checked."""
        a = self.tool_actions.get(self.state.tool.name) or self.tool_actions.get("select")
        if a is not None and self.state.tool.name in self.tool_actions:
            a.setChecked(True)
        elif self.tool_actions.get("panel_load") is not None:
            self.tool_actions["panel_load"].setChecked(False)

    def panel_command(self, key: str):
        """One of the Load Panel commands.  Draw: the panel tool (its loads are asked when
        the outline is closed).  The others pick panels first (only panels can be picked)."""
        m = self.doc.model
        if key == "draw":
            self.state.set_tool("panel_load")
            return
        st = self.state
        free = lambda names: [n for n in names if n in m.panel_loads]  # noqa: E731

        def delete(names, _v=None):
            names = free(names)
            self.doc.edit(lambda mm: [mm.panel_loads.pop(n, None) for n in names])
            return f"{len(names)} load panel(s) deleted"

        def edit_load(names, _v=None):
            for n in free(names):
                self.edit_panel_load(n)
            return f"{len(names)} load panel(s) edited"

        def move_or_copy(tool):
            def ok(names):
                names = [n for n in free(names) if not m.panel_loads[n].area]
                if not names:
                    raise ModelError("AREA_PANEL", "Area loads follow their floor / wall: move the floor / wall")
                st.set_tool("select")
                st.clear_selection()
                for n in names:
                    st.toggle("panel", n, True)
                st.set_tool(tool)
            return ok

        def shape(names):
            names = [n for n in free(names) if not self.doc.model.panel_loads[n].area]
            if not names:
                raise ModelError("AREA_PANEL", "An area load has the shape of its floor / wall: edit the floor / wall")
            st.clear_selection()  # (Load Panel with panels selected would edit their loads)
            st.set_tool("panel_load")
            st.tool.reshape_of = names[0]
            st.toggle("panel", names[0], True)  # its present outline stays highlighted
            st.status.emit(f"Edit Panel Shape {names[0]}: click the new corners, close the outline")
            st.update_hint()

        specs = {"shape": ("Edit Panel Shape", None, shape),
                 "load": ("Edit Panel Load", edit_load, None),
                 "move": ("Move Panel", None, move_or_copy("move")),
                 "copy": ("Copy Panel", None, move_or_copy("copy")),
                 "delete": ("Delete Panel", delete, None)}
        title, apply, ok = specs[key]
        from .tools import AssignFormTool, AssignSpec
        notes = {"shape": "Click the load panel to reshape (only load panels can be picked now), then OK: "
                          "draw its new outline.",
                 "load": "Click the load panels (only load panels can be picked now); Apply / OK opens their loads.",
                 "move": "Click the load panels to move, then OK: base point, destination.",
                 "copy": "Click the load panels to copy, then OK: base point, destination.",
                 "delete": "Click the load panels to delete; Apply / OK deletes them (Undo brings them back)."}
        spec = AssignSpec("panel." + key, title, ("panel",), apply, fields=lambda _o: [], note=notes[key],
                          on_ok=ok)
        if getattr(self, "_pending_assign", None) is not None:
            self.cancel_pending_assign()
        st.start_tool(lambda: AssignFormTool(self.doc, st.settings, spec))

    def add_panel_load(self, points):
        """A load panel polygon was drawn: ask for its loads, then add it (Edit Panel Shape:
        the new outline of that panel, its loads kept)."""
        from .panel_dialog import PanelLoadDialog
        from ..model.objects import PanelLoad
        m = self.doc.model
        target = getattr(self.state.tool, "reshape_of", None)
        if target and target in m.panel_loads:
            pts = [tuple(float(v) for v in p) for p in points]

            def reshape(model):
                pl = model.panel_loads[target]
                pl.points = pts
                if pl.distribution == "one_way":
                    from .panel_dialog import edge_direction
                    pl.span_dir = pl.span_dir or edge_direction(pts, 0)
            self.doc.edit(reshape)
            self.state.set_tool("select")
            self.state.status.emit(f"Load panel {target}: new outline")
            return
        if not m.load_patterns:
            QtWidgets.QMessageBox.information(self, "Load panel", "Define a load pattern first (Define menu).")
            return
        story = self.state.tool.story if self.state.tool.plane.kind == "plan" else None
        draft = PanelLoad(m._next_name("PL", m.panel_loads) if hasattr(m, "_next_name") else "PL1",
                          [tuple(p) for p in points], story=story)
        if draft.span_dir is None:
            from .panel_dialog import edge_direction
            draft.span_dir = edge_direction(draft.points, 0)
        d = PanelLoadDialog(m, draft, self)
        if not d.exec():
            return
        panel = d.value()
        stories = self.state.tool.story_names_to_draw() if story else []
        all_st = self.state.settings.all_stories and len(stories) > 1

        def mutate(model):
            if all_st:
                z0 = model.stories[story].elevation
                for st in stories:
                    dz = model.stories[st].elevation - z0
                    pts = [(x, y, z + dz) for x, y, z in panel.points]
                    model.add_panel_load(pts, panel.distribution, panel.span_dir, story=st, loads=list(panel.loads))
            else:
                model.add_panel_load(panel.points, panel.distribution, panel.span_dir, panel.name, story,
                                     list(panel.loads)).receivers = panel.receivers
        self.doc.edit(mutate)
        self.state.update_hint()

    def _edit_selected_panels(self, names):
        self.state.set_tool("select")
        for n in names:
            self.edit_panel_load(n)

    def edit_panel_load(self, name: str):
        from .panel_dialog import PanelLoadDialog
        m = self.doc.model
        panel = m.panel_loads.get(name)
        if panel is None:
            return
        d = PanelLoadDialog(m, panel, self)
        if d.exec():
            new = d.value()
            self.doc.edit(lambda model: model.panel_loads.__setitem__(name, new))

    def show_object_info(self, kind: str, name: str):
        """Right click on an object: its Information form (ETABS / SAP2000).  While an
        Assign command waits for its objects, the right click opens the command's form."""
        if getattr(self, "_pending_assign", None) is not None:
            self.run_pending_assign()
            return
        if kind == "panel":
            self.edit_panel_load(name)
            return
        if kind == "strip":
            from .strip_dialog import StripDialog
            if name in self.doc.model.design_strips:
                StripDialog(self.doc, name, self).exec()
            return
        from .object_info import open_object_info
        self._info_dialogs = [d for d in getattr(self, "_info_dialogs", []) if d.isVisible()]
        self._info_dialogs.append(open_object_info(self.doc, kind, name, self))

    def show_background_menu(self, vp, x: int, y: int):
        """Right click on the background of a model window: on a grid line (plan) the grid
        line's own menu, else the window's menu."""
        if getattr(self, "_pending_assign", None) is not None:
            self.run_pending_assign()
            return
        hit = vp.grid_line_under(x, y) if hasattr(vp, "grid_line_under") and not self.state.grid_mode else None
        if hit is not None:
            from .grid_tools import grid_line_menu
            grid_line_menu(self, vp, hit, x, y)
            return
        menu = QtWidgets.QMenu(self)
        ma = self.menu_actions
        ref_acts = {}
        under = vp.reference_under(x, y) if hasattr(vp, "reference_under") else None
        if under is not None:  # a line of a drawing: its reference's commands, then the window's
            ref_acts = vp.add_reference_menu(menu, under[0], under[1])
            menu.addSeparator()
        rebar_acts = {}
        if self.state.frames or self.state.areas or self.state.points:
            # the selection first (the window was right-clicked beside it)
            menu.addAction(self.tool_actions["reshape"])
            rebar_acts = self.rebar_set_actions(menu)
            menu.addSeparator()
        for cid in ("view.show_selected", "view.invert_visibility", "view.hide_selected",
                    "view.restore_visibility", "view.show_all", "-", "draw.snap_options", "options.colors_display"):
            if cid == "-":
                menu.addSeparator()
            elif cid in ma:
                menu.addAction(ma[cid])
        self._background_menu = menu  # (tests look at it)
        h = vp.vtk_widget.height()
        chosen = menu.exec(vp.vtk_widget.mapToGlobal(QtCore.QPoint(int(x), int(h - y))))
        if chosen in rebar_acts:
            try:
                rebar_acts[chosen]()
            except Exception as exc:
                self.state.report(exc)
        elif chosen in ref_acts:
            try:
                ref_acts[chosen]()
            except Exception as exc:
                self.state.report(exc)

    def _tree_selected(self, attr: str, name: str):
        if attr == "frames":
            self.state.set_selection([name])
            self.results.set_frame(name)
        elif attr == "areas":
            self.state.set_selection(areas=[name])
        elif attr == "points":
            self.state.set_selection(points=[name])
        elif attr == "panel_loads":
            self.state.toggle("panel", name, False)
        if attr in ("frames", "areas", "points", "panel_loads"):
            self.locate_object(attr, name)

    def _tree_object_action(self, action: str, attr: str, name: str):
        """Right-click on an object in the Model Explorer."""
        kind = {"points": "point", "frames": "frame", "areas": "area", "panel_loads": "panel"}.get(attr)
        if kind is None or name not in getattr(self.doc.model, attr, {}):
            return
        if action == "select":
            self._tree_selected(attr, name)
        elif action == "info":
            self.show_object_info(kind, name)
        elif action == "assign_section":
            self.assign_section_from_tree(attr, name)
        elif action == "section":
            self.edit_member_section(attr, name)
        elif action == "only":
            self.show_only_in_active_window(attr, name)

    def assign_section_from_tree(self, attr: str, name: str):
        """Model Explorer > right click > Assign section: the object is selected and the
        Assign Section command opens in Properties of Object (choose or define a section,
        pick more objects if wanted, Enter / right-click assigns)."""
        m = self.doc.model
        if attr == "frames":
            self.state.set_selection([name])
            tool = "frame_section"
        else:
            a = m.areas.get(name)
            if a is None:
                return
            self.state.set_selection(areas=[name])
            sec = m.shell_sections.get(a.section) if a.section else None
            tool = "wall_section" if a.type == "Wall" else (
                "deck_section" if sec is not None and sec.type == "Deck" else "slab_section")
        self.load_command(tool)

    def edit_member_section(self, attr: str, name: str):
        """Open the section form of a frame / shell (the section it uses)."""
        m = self.doc.model
        obj = getattr(m, attr).get(name)
        sec = getattr(obj, "section", None)
        if attr == "frames" and sec in m.frame_sections:
            from .section_manager import FrameSectionsDialog
            manager = FrameSectionsDialog(self.doc, self)
            manager.select_names([sec])
            manager.modify()  # straight into the Edit Section form of that section
        elif attr == "areas" and sec in m.shell_sections:
            d = dialogs.DefineDialog(self.doc, "shell_sections", "Slab / Wall Sections",
                                     dialogs.shell_section_factory, parent=self)
            items = d.list.findItems(sec, QtCore.Qt.MatchExactly)
            if items:
                d.list.setCurrentItem(items[0])
            d.exec()
        else:
            self.statusBar().showMessage(f"{name} has no section to edit", 8000)

    def show_only_in_active_window(self, attr: str, name: str):
        """Hide everything but this object in the active model window (View > Show All restores)."""
        from . import locate
        kind = {"points": "point", "frames": "frame", "areas": "area"}.get(attr)
        vp = self.viewport
        if kind is None or vp is None:
            return
        X = locate.object_xyz(self.doc.model, attr, name)
        story = locate.object_story(self.doc.model, attr, name)
        if X is not None and vp.config.kind == "plan" and story and vp.config.story != story and not vp.shows_points(X):
            vp.set_story(story)  # a plan window on another story would show nothing
        vp.show_only(kind, name)
        self.statusBar().showMessage(f"Showing only {name} in this window  (View > Show All Objects restores)", 10000)

    def locate_object(self, attr: str, name: str, zoom: bool = False):
        """Show where an object is: plan windows go to its story, it flashes in
        every window that shows it, the status bar says story / grid / size;
        ``zoom`` (double-click in the Model Explorer) also zooms onto it."""
        from . import locate
        m = self.doc.model
        X = locate.object_xyz(m, attr, name)
        if X is None:
            return
        story = locate.object_story(m, attr, name)
        shown = 0
        for vp in self.views.visible_viewports():
            if vp.config.kind == "plan" and story and vp.config.story != story and not vp.shows_points(X):
                vp.set_story(story)
            if vp.shows_points(X):
                vp.flash(X, closed=attr in ("areas", "panel_loads"))
                if zoom:
                    vp.zoom_to(X)
                shown += 1
        text = locate.location_text(m, attr, name)
        if not shown:
            text += "   (not in the open windows - open a 3-D view or its elevation)"
        self.statusBar().showMessage(text, 15000)

    def show_frames(self, names, what: str = ""):
        """Select ``names`` (a rebar set's beams / columns) and show them: plan windows go to
        their story, elevation windows to the elevation that holds them (a grid line when one
        is there), 3-D windows keep their view; they flash where shown."""
        import numpy as np
        m = self.doc.model
        names = [n for n in names if n in m.frames]
        if not names:
            return 0
        self.state.set_selection(names)
        pts = []
        for n in names:
            f = m.frames[n]
            for p in (f.point_i, f.point_j):
                if p in m.points:
                    pt = m.points[p]
                    pts.append((pt.x, pt.y, pt.z))
        X = np.array(pts, float)
        stories = [m.frames[n].story for n in names if m.frames[n].story]
        story = None
        if stories:  # (the highest story of a column stack: its plan shows the top column)
            story = max(set(stories), key=lambda s_: m.stories[s_].elevation if s_ in m.stories else 0.0)
        shown = 0
        for vp in self.views.visible_viewports():
            if vp.go_to_objects(X, story):
                vp.flash(X)
                shown += 1
        self.statusBar().showMessage(
            f"{what + ': ' if what else ''}{len(names)} member(s) selected"
            + ("" if shown else "   (not in the open windows - open a 3-D view or its elevation)"), 15000)
        return shown

    def _locate_issue(self, attr: str, name: str, zoom: bool = True):
        """From the problems list: select the object (so it can be fixed right
        away) and show where it is."""
        m = self.doc.model
        if attr in ("frames", "areas", "points") and name in getattr(m, attr):
            self.state.set_selection([name] if attr == "frames" else [],
                                     areas=[name] if attr == "areas" else [],
                                     points=[name] if attr == "points" else [])
        elif attr == "design_strips" and name in m.design_strips:
            self.state.set_selection()
            self.state.add_strips([name], add=False)
            if hasattr(self, "_show_strips"):
                self._show_strips()
        self.locate_object(attr, name, zoom=zoom)

    def go_to_find_hit(self, hit):
        """A result of the Find box: select + show the object, or mark a location."""
        if hit is None:
            return
        if hit.attr != "xyz":
            self._locate_issue(hit.attr, hit.name, True)
            return
        import numpy as np
        from . import locate
        m = self.doc.model
        X = np.array([hit.xyz], float)
        st = m.story_at(float(X[0, 2]), max(m.options.merge_tolerance, 1e-3) * 10,
                        xy=(float(X[0, 0]), float(X[0, 1])))
        shown = 0
        for vp in self.views.visible_viewports():
            if vp.config.kind == "plan" and st and vp.config.story != st.name and not vp.shows_points(X):
                vp.set_story(st.name)
            if vp.shows_points(X):
                vp.flash(X)
                vp.zoom_to(np.vstack([X - 2.0, X + 2.0]))
                shown += 1
        u = m.units.shown("length")
        x, y, z = hit.xyz
        text = (f"Location x = {x:g}, y = {y:g}, z = {z:g} {u}  ·  grid {locate.grid_ref(m, X[0])}"
                + (f"  ·  {st.name}" if st else "") + ("" if shown else "   (not in the open windows)"))
        self.statusBar().showMessage(text, 15000)

    def _tree_set_clicked(self, sets: dict):
        frames = [n for n in sets.get("frames", []) if n in self.doc.model.frames]
        areas = [n for n in sets.get("areas", []) if n in self.doc.model.areas]
        points = [n for n in sets.get("points", []) if n in self.doc.model.points]
        self.state.set_selection(frames, areas=areas, points=points)
        n = len(frames) + len(areas) + len(points)
        self.statusBar().showMessage(f"{n} object(s) selected - Esc clears", 8000)

    def _tree_story_clicked(self, story: str):
        vps = [v for v in self.views.visible_viewports() if v.config.kind == "plan"]
        act = self.views.active
        vp = act if act is not None and act.config.kind == "plan" else (vps[0] if vps else None)
        if vp is None:
            vp = act or self.views.viewports[0]
            vp.set_view("plan", story=story)
        else:
            vp.set_story(story)
        self.statusBar().showMessage(f"Plan view: {story}", 5000)

    def _spring_row_marked(self, kind: str, name: str, joint: str):
        """A row of the spring tables: its object is selected and shown (the view stays as large as it is)."""
        attr = {"Point": "points", "Line": "frames", "Area": "areas"}.get(kind)
        if attr is None:  # (a link to the ground: its joint)
            attr, name = "points", joint
        if name in getattr(self.doc.model, attr):
            self._locate_issue(attr, name, zoom=False)

    def _selection_changed(self):
        st = self.state
        if len(st.frames) == 1 and not st.areas and not st.points:
            self.results.set_frame(next(iter(st.frames)))
        if len(st.frames) + len(st.areas) + len(st.points) == 1:
            for attr in ("points", "frames", "areas"):
                for n in getattr(st, attr):
                    self.results.mark_object(attr, n)
        # one joint picked with the deformed shape on: what the picture shows there (P-F)
        if len(st.points) == 1 and not st.frames and not st.areas:
            point = next(iter(st.points))
            text = self.joint_trace_text(point)
            if text:
                st.status.emit(f"Displacement: {text}")

    def _status(self, text: str):
        """A passing message; the guidance of the command comes back after it."""
        self.statusBar().showMessage(text, 5000)

    def _build_hint_bar(self):
        """Bottom left: what to do next in the current command (every tool)."""
        self.hint_label = QtWidgets.QLabel("")
        self.hint_label.setObjectName("commandHint")
        self._style_hint_label()
        self.hint_label.setTextInteractionFlags(QtCore.Qt.NoTextInteraction)
        self.statusBar().addWidget(self.hint_label, 1)
        self.state.hint_changed.connect(self._set_hint)
        self.state.update_hint()
        # Esc / Enter reach the command even when the keyboard focus is on a panel
        # (Model tree, the section list of Properties of Object ...), not the model window
        QtWidgets.QApplication.instance().installEventFilter(self)

    def _own_popup(self, w: QtWidgets.QWidget):
        """Menus, drop-down lists, tooltips and forms opened from a model window belong to
        this window.  Qt gives them the nearest native widget as owner - the model windows'
        area, which is native for the VTK drawings and not a top-level window ("must be a
        top level window"), so they were left without an owner: on Windows such a form can
        open behind the program, which then looks hung (a modal form waits unseen)."""
        if w is self:
            return
        h = w.windowHandle()
        mine = self.windowHandle()
        if h is None or mine is None or h.transientParent() is not None:
            return
        p = w.parentWidget()
        if p is None or p.window() is not self:
            return
        try:
            h.setTransientParent(mine)
        except RuntimeError:
            pass

    _TEXT_INPUTS = (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QTextEdit,
                    QtWidgets.QPlainTextEdit)

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt name)
        """Esc / Enter pressed outside the model windows (focus on a panel of this window):
        the active model window handles them, as if it had the focus.  Text fields, open
        drop-down lists, menus and dialogs keep their own Esc / Enter."""
        try:
            if ev.type() == QtCore.QEvent.Show and isinstance(obj, QtWidgets.QWidget) and obj.isWindow():
                self._own_popup(obj)
                return False
            if ev.type() != QtCore.QEvent.KeyPress or ev.key() not in (
                    QtCore.Qt.Key_Escape, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                return False
            if not isinstance(obj, QtWidgets.QWidget) or obj.window() is not self:
                return False
            app = QtWidgets.QApplication.instance()
            if app.activePopupWidget() is not None or app.activeModalWidget() is not None:
                return False
            if getattr(self, "_pending_assign", None) is not None and not isinstance(obj, self._TEXT_INPUTS):
                if ev.key() == QtCore.Qt.Key_Escape:
                    self.cancel_pending_assign()  # (and the window's own Esc: clears the selection)
                else:
                    QtCore.QTimer.singleShot(0, self.run_pending_assign)  # after the key: a form opens
                    return True
            if isinstance(obj, self._TEXT_INPUTS) or isinstance(obj.parent(), QtWidgets.QAbstractSpinBox):
                return False
            if isinstance(obj, QtWidgets.QComboBox) and obj.isEditable():
                return False
            if isinstance(obj, QtWidgets.QAbstractItemView) and obj.state() == QtWidgets.QAbstractItemView.EditingState:
                return False
            vp = self.views.active if hasattr(self, "views") else None
            if vp is None or obj is vp.vtk_widget or vp.vtk_widget.isAncestorOf(obj):
                return False  # the model window has the focus: its own key handler
            if any(obj is v.vtk_widget for v in self.views.viewports):
                return False
            if ev.key() == QtCore.Qt.Key_Escape:
                vp.escape()
            else:
                if not getattr(self.state.tool, "picks", None):
                    return False  # Enter on a panel means the panel's Enter, except in pick commands
                vp.enter()
            return True
        except Exception:
            return False

    def _error(self, text: str):
        self.logger.log("ERROR " + text)
        # (the box names the command - an Assign refused was headed "Cannot draw" - and leaves the
        # error's code to the log)
        tool = self.state.tool
        title = "Cannot draw" if getattr(tool, "name", "select") != "select" and not getattr(tool, "picks", None) \
            else getattr(tool, "title", "") if getattr(tool, "picks", None) else "Not done"
        import re
        QtWidgets.QMessageBox.warning(self, title or "Not done", re.sub(r"^[A-Z][A-Z0-9_]+: ", "", text))

    def _tool_changed(self, key: str):
        if key not in ("select", "select_line"):
            self.cancel_pending_assign()  # another command: the waiting Assign is dropped
        a = self.tool_actions.get(key)
        if a and not a.isChecked():
            a.setChecked(True)
        if key == "panel_load" and self.state.panels and not getattr(self.state.tool, "reshape_of", None):
            # Load Panel with panels selected first: edit them (the command's form)
            names = sorted(self.state.panels)
            QtCore.QTimer.singleShot(0, lambda: self._edit_selected_panels(names))
        if key not in ("select", "select_line"):
            self.dock_properties_of_object.raise_()

    def _active_changed(self, vp):
        self.state.update_hint()  # the window title already names the view
        self._sync_display_actions()
        self.sync_reference_actions()
        self._sync_result_toolbar(vp)
        if hasattr(vp, "sync_cut_action") and hasattr(self, "act_cutbox"):
            self.act_cutbox.blockSignals(True)
            self.act_cutbox.setChecked(vp.cut_on())
            self.act_cutbox.blockSignals(False)

    def _available_cases(self) -> set:
        res = self.doc.results
        if res is None:
            return set()
        return set(res.cases) | set(self.doc.model.load_combinations)

    def _reconcile_window_cases(self):
        """Every window's result display names a case of the current results: a case that
        is gone (another project, a new analysis without it) is cleared in that window - it
        shows no result and says so - instead of being asked for and drawn from nothing."""
        if self.doc.results is None:  # no results at all (unlocked, a new model): nothing to choose from
            for vp in getattr(getattr(self, "views", None), "viewports", []) or []:
                vp._gone_case = None
            return
        avail = self._available_cases()
        for vp in getattr(getattr(self, "views", None), "viewports", []) or []:
            rd = getattr(vp, "result_display", None)
            if not rd:
                continue
            case = rd.get("display_case")
            if case and case not in avail:
                rd["display_case"] = None
                rd["display_mode"] = None
                rd["deformed"] = False
                rd["display_diagram"] = None
                rd["display_frame_color"] = None
                rd["show_reactions"] = False
                vp._gone_case = case
                if getattr(vp, "_active", False):
                    self.state.set_display(display_case=None, display_mode=None, deformed=False, display_diagram=None,
                                           display_frame_color=None, show_reactions=False)
                try:
                    vp.refresh()
                except Exception:
                    pass
                self.statusBar().showMessage(f"A window showed case {case!r}, which has no results now: "
                                             "choose a case of the current results", 8000)

    def _sync_result_toolbar(self, vp):
        """Another window became active: the Results / Loads toolbar shows what that
        window displays (and the next Display command changes that window only)."""
        rd = getattr(vp, "result_display", None)
        if not rd or not hasattr(self, "case_box"):
            return
        if rd.get("display_case") and self.doc.results is not None \
                and rd["display_case"] not in self._available_cases():
            self._reconcile_window_cases()  # (a case that is gone is not shown as another one)
        for k, v in rd.items():  # the active window's values, without redrawing anything
            setattr(self.state, k, set(v) if k == "load_kinds" else v)
        from . import scene
        scene.choose_hinge_view(rd.get("display_case"), rd.get("display_hinges"), rd.get("display_step"))
        widgets = (self.case_box, self.mode_box, self.diagram_box, self.frame_color_box, self.load_box,
                   self.act_deformed, self.act_reactions, *self.load_kind_actions.values())
        for w in widgets:
            w.blockSignals(True)
        try:
            self.case_box.setCurrentText(rd.get("display_case") or "")
            if not rd.get("display_case") and self.case_box.count():
                self.case_box.setCurrentIndex(-1)
            self._sync_mode_range()
            self.mode_box.setValue(int(rd.get("display_mode") or 0))
            self.diagram_box.setCurrentText(rd.get("display_diagram") or "None")
            self.frame_color_box.setCurrentText(rd.get("display_frame_color") or "None")
            i = self.load_box.findData(self.LOAD_SELECTION)
            if i >= 0:
                self.load_box.removeItem(i)
            if rd.get("load_factors"):  # this window shows several patterns / a case / a combination
                self.load_box.addItem(rd.get("load_title") or "(selection)", self.LOAD_SELECTION)
                self.load_box.setCurrentIndex(self.load_box.count() - 1)
            else:
                self.load_box.setCurrentText(rd.get("load_pattern") or "(none)")
            self.act_deformed.setChecked(bool(rd.get("deformed")))
            self.act_reactions.setChecked(bool(rd.get("show_reactions")))
            kinds = rd.get("load_kinds") or set()
            for k, a in self.load_kind_actions.items():
                a.setChecked(k in kinds)
        finally:
            for w in widgets:
                w.blockSignals(False)
        if hasattr(self, "act_mesh"):
            self.act_mesh.blockSignals(True)
            self.act_mesh.setChecked(bool(getattr(vp.display_options, "analysis_mesh", False)))
            self.act_mesh.blockSignals(False)

    def _grid_dims_at(self, field_: str, where: str):
        """View > Grid > Grid Dimensions Place: the X / Y spacings written there in every window
        (and the dimensions shown, if they were not)."""
        self.views.set_option_all(field_, where)
        if not getattr(self.viewport.display_options, "grid_dimensions", False):
            self.views.set_option_all("grid_dimensions", True)
        self._sync_display_actions()

    def _build_rebar_toolbar(self, bar):
        """(2026-12-11) The rebar of concrete beams and columns on the top toolbar: a button for
        each - a click opens Add/Edit ... Rebar, its arrow the rest (copy, remove, lock, unlock) -
        Rebar Labels on / off and Show Rebar in 3D."""
        tb = self.rebar_toolbar = bar("Rebar", "rebar")
        self.rebar_buttons = {}
        for key, main, tip, more in (
                ("beam", "design.concrete.add_beam", "Beam Rebar: Add / Edit (arrow: more)",
                 (("design.concrete.copy_beam", "copy"), ("design.concrete.remove_rebar", "delete"),
                  ("design.concrete.sets_lock_sel", "lock"), ("design.concrete.sets_unlock_sel", "unlock"))),
                ("column", "design.concrete.add_column", "Column Rebar: Add / Edit (arrow: more)",
                 (("design.concrete.copy_column", "copy"), ("design.concrete.remove_rebar", "delete"),
                  ("design.concrete.sets_lock_sel", "lock"), ("design.concrete.sets_unlock_sel", "unlock")))):
            a = self._menu_tool(main, f"rebar_{key}", tip)
            if a is None:
                continue
            btn = QtWidgets.QToolButton(tb)
            btn.setDefaultAction(a)
            btn.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
            btn.setIconSize(tb.iconSize())
            menu = QtWidgets.QMenu(btn)
            for cid, ic in more:
                m_a = self.menu_actions.get(cid)
                if m_a is None or m_a.property("planned"):
                    continue
                act = menu.addAction(icon(ic), m_a.text().replace("&", ""))
                act.triggered.connect(m_a.trigger)
            btn.setMenu(menu)
            btn.setObjectName(f"rebar_{key}")
            tb.addWidget(btn)
            self.rebar_buttons[key] = btn
        self.act_rebar_labels = QtGui.QAction(icon("rebar_labels"), "Rebar Labels", self)
        self.act_rebar_labels.setCheckable(True)
        self.act_rebar_labels.setToolTip("Rebar Labels on / off")
        self.act_rebar_labels.toggled.connect(  # (as Design > ... > Show Rebar Labels: one path)
            lambda on: self.toggle_rebar_set_labels()
            if bool(on) != any(v.display_options.rebar_sets for v in self.views.viewports) else None)
        tb.addAction(self.act_rebar_labels)
        a = self._menu_tool("design.concrete.rebar_3d", "rebar_3d", "Show Rebar in 3D")
        if a is not None:
            tb.addAction(a)

    def _sync_display_actions(self):
        """View-menu check marks follow the display options of the active window."""
        if not hasattr(self, "act_grid"):
            return
        o = self.viewport.display_options
        for a, v in ((self.act_grid, o.grid_lines), (self.act_bubbles, o.grid_bubbles),
                     (self.act_grid_dims, getattr(o, "grid_dimensions", False)),
                     (self.act_grid_vertical, o.grid_vertical), (self.act_story_plane, o.story_plane),
                     (self.act_extrude, o.extrude), (self.act_labels, o.frame_labels),
                     (self.act_reference, o.reference_lines),
                     *((a, getattr(o, k)) for k, a in self.reference_dir_actions.items()),
                     *((a3, k == o.grid_3d) for k, a3 in self.grid3d_actions.items()),
                     *((ad, getattr(o, fk[0], None) == fk[1]) for fk, ad in self.grid_dim_actions.items())):
            a.blockSignals(True)
            a.setChecked(bool(v))
            a.blockSignals(False)
        if hasattr(self, "act_rebar_labels"):  # (on in any window: shown pressed)
            on = any(v.display_options.rebar_sets for v in self.views.viewports)
            # the menu entry too (Design > Concrete Frame Design > Show Rebar Labels): its tick
            # says what the toolbar button says (it had none - 13 Dec 2026)
            for a in (self.act_rebar_labels, getattr(self, "menu_actions", {}).get("design.concrete.sets_show")):
                if a is None:
                    continue
                if not a.isCheckable():
                    a.setCheckable(True)
                a.blockSignals(True)
                a.setChecked(on)
                a.blockSignals(False)

    # ------------------------------------------------------- grid system
    # ------------------------------------------------------------ theme
    def _apply_theme_globals(self, settings: "theme.ColorSettings"):
        theme.apply(settings)
        theme.apply_qt(QtWidgets.QApplication.instance(), settings)
        icons.set_ink(settings.ui()["ink"])
        self._style_hint_label(settings.theme)

    def _set_hint(self, text: str):
        p = getattr(self, "_pending_assign", None)
        if p is not None and not text.startswith(p[2] + ":"):
            text = (f"{p[2]}: select the {self._KIND_WORDS.get(p[0], p[0])}, then press Enter or "
                    f"right-click  -  Esc cancels")
        self.hint_label.setText(text)
        empty = not (text or "").strip()
        if self.hint_label.property("empty") != empty:
            self.hint_label.setProperty("empty", empty)
            self.hint_label.style().unpolish(self.hint_label)
            self.hint_label.style().polish(self.hint_label)

    def _style_hint_label(self, which: Optional[str] = None):
        """The command guide in the status bar ("Next: pick the base point ..."): plain
        text, dark on the light theme and light on the dark one - no coloured background."""
        lab = getattr(self, "hint_label", None)
        if lab is None:
            return
        which = which or getattr(getattr(self, "color_settings", None), "theme", "light")
        fg = "#e8ecf1" if which == "dark" else "#1d2633"  # plain text: no coloured chip behind it
        lab.setStyleSheet(f"QLabel#commandHint {{ padding: 1px 6px; font-weight: normal; color: {fg};"
                          " background: transparent; border: none; }")

    def _style_grid_switch(self):
        u = self.color_settings.ui()
        self.grid_switch.setStyleSheet(
            f"QTabBar {{ background: {u['window']}; }}"
            f"QTabBar::tab {{ padding: 4px 14px; margin-right: 2px; border: 1px solid {u['mid']};"
            f" border-radius: 4px; background: {u['tab']}; color: {u['tab_text']}; font-weight: 600; }}"
            f"QTabBar::tab:selected {{ background: {u['accent']}; color: {u['accent_text']};"
            f" border-color: {u['accent']}; }}")
        self._style_snap_bar()
        bar = getattr(self, "persona_bar", None)
        if bar is not None:  # no light frame around the switch in dark mode
            bar.setStyleSheet(f"QToolBar#grid_system {{ background: {u['window']}; border: none; }}")

    def apply_color_settings(self, settings: "theme.ColorSettings"):
        """Make ``settings`` active everywhere: scene colours, widget chrome, icons."""
        self.color_settings = settings
        self._apply_theme_globals(settings)
        for a in self.findChildren(QtGui.QAction):
            name = a.property("icon_name")
            if name:
                a.setIcon(icon(name))
        self._style_grid_switch()
        for t, a in self.theme_actions.items():
            a.setChecked(t == settings.theme)
        for b, a in self.color_by_actions.items():
            a.setChecked(b == settings.color_by)
        if hasattr(self, "act_tension_side"):
            self.act_tension_side.blockSignals(True)
            self.act_tension_side.setChecked(settings.option("moment_tension_side"))
            self.act_tension_side.blockSignals(False)
        if hasattr(self, "act_plan_below"):
            self.act_plan_below.blockSignals(True)
            self.act_plan_below.setChecked(settings.option("plan_positive_below"))
            self.act_plan_below.blockSignals(False)
        for vp in self.views.viewports:
            vp.apply_theme()
        self.views.set_active(self.views.active)
        if self.qsettings is not None:
            self.qsettings.setValue("graphics/colors", settings.to_json())

    def set_theme(self, name: str):
        s = self.color_settings.copy()
        s.theme = name
        self.apply_color_settings(s)
        self._status(f"{theme.THEME_LABELS[name]} mode")

    def toggle_theme(self):
        self.set_theme("light" if self.color_settings.theme == "dark" else "dark")

    def set_color_by(self, by: str):
        s = self.color_settings.copy()
        s.color_by = by
        self.apply_color_settings(s)

    def edit_colors(self):
        self.colors_dialog().exec()

    def colors_dialog(self) -> GraphicsColorsDialog:
        """Options > Graphics Colors, wired to apply its changes (Apply / OK)."""
        dlg = GraphicsColorsDialog(self.color_settings, self.doc.model, self)

        def applied(settings):
            changes = {k: v for k, v in dlg.object_colors.items() if self._object_color(k) != v}
            if changes:
                self.doc.edit(dlg.apply_object_colors)
            self.apply_color_settings(settings)

        dlg.applied.connect(applied)
        return dlg

    def set_moment_tension_side(self, on: bool):
        """Options > Moment Diagrams on Tension Side (saved with the graphics settings)."""
        s = self.color_settings.copy()
        s.set_option("moment_tension_side", on)
        self.apply_color_settings(s)

    def set_plan_positive_below(self, on: bool):
        """Options > Plan Diagrams: Positive Below / Right (saved with the graphics settings)."""
        s = self.color_settings.copy()
        s.set_option("plan_positive_below", on)
        self.apply_color_settings(s)

    def restore_graphics_defaults(self, confirm: bool = True):
        """Options > Restore Graphics Defaults: colours of both themes, transparencies and
        sizes back to the defaults (the theme, colour-by mode and model colours stay)."""
        if confirm and QtWidgets.QMessageBox.question(
                self, "Restore Graphics Defaults",
                "Put all colours (light and dark mode), transparencies and sizes back to the defaults?"
        ) != QtWidgets.QMessageBox.Yes:
            return
        settings = self.color_settings.copy()
        settings.reset_all()
        self.apply_color_settings(settings)
        self.statusBar().showMessage("Graphics colours and sizes restored to the defaults", 5000)

    def _object_color(self, key):
        kind, name = key
        m = self.doc.model
        table = m.frame_sections if kind == "frame" else m.shell_sections if kind == "shell" else m.materials
        return getattr(table.get(name), "color", None)

    def set_grid_mode(self, mode: str):
        if dialogs.apply_grid_mode(self.doc, mode):
            label = dialogs.GRID_MODE_LABELS[mode].replace("  ", " ")
            self.logger.log(f"Grid system: {label}")
            self.statusBar().showMessage(f"Grid system: {label}", 5000)
        self._sync_grid_mode()

    def _sync_grid_mode(self):
        mode = self.doc.model.grid_mode
        if hasattr(self, "grid_switch"):
            self.grid_switch.set_mode(mode)
        for k, a in getattr(self, "grid_mode_actions", {}).items():
            a.blockSignals(True)
            a.setChecked(k == mode)
            a.blockSignals(False)

    def arrange_windows(self):
        if WindowsDialog(self.views, self).exec():
            self._layout_changed(self.views.layout_name)

    def new_model_window(self):
        if self.views.add_window() is None:
            self.statusBar().showMessage("Nine model windows are open (the most); close one first", 8000)
        self._layout_changed(self.views.layout_name)

    def _layout_changed(self, name: str):
        """Tick the quick layout in use; none after the windows were dragged into an
        arrangement of the user's own."""
        for k, a in getattr(self, "layout_actions", {}).items():
            a.blockSignals(True)
            a.setChecked(k == name)
            a.blockSignals(False)

    def toggle_labels(self, checked: bool):
        self.views.set_option_all("frame_labels", checked)

    def toggle_extrude(self, checked: bool):
        self.views.set_option_all("extrude", checked)

    def toggle_axes(self, checked: bool):
        for vp in self.views.viewports:
            vp.orientation.SetEnabled(bool(checked))
            vp.render()

    def toggle_deformed(self, checked: bool):
        self._display_changed()

    def toggle_mesh(self, checked: bool):
        """Display > Show Analysis Mesh: the active window's display option (shown after
        an analysis; the same switch as in Set Display Options)."""
        vp = self.viewport
        o = vp.display_options
        o.analysis_mesh = bool(checked)
        vp.set_display_options(o)
        if checked and self.doc.results is None:
            self.state.status.emit("The analysis mesh shows after the analysis has run")

    def closeEvent(self, event):
        if not self.maybe_save_changes("Exit"):
            event.ignore()
            return
        self.views.save()
        self._abandon_import()
        rec = getattr(self, "recovery", None)
        if rec is not None:  # (closed knowingly - saved or discarded: nothing to recover)
            rec.clear()
            self._recovery_timer.stop()
        from ..model import point_ops
        if point_ops.CONFLICT_RESOLVER == self._ask_merge_choices:
            point_ops.CONFLICT_RESOLVER = None  # never ask through a closed window
        # the drawings' OpenGL contexts go now, while their windows exist (gl_widget).  VTK's messages stay on (25 Dec 2026): they were
        # put off here for the whole program, with another main window (a slab design model's) still open
        self.views.finalize()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)  # (it saw every event of the program)
        super().closeEvent(event)

    def _ask_merge_choices(self, items):
        from .merge_dialog import ask_merge_choices
        return ask_merge_choices(items, self)

    # ------------------------------------------------------------- define
    # the settings of the tools and forms that hold the name of a definition: a renamed one is
    # still the one in use
    _SETTING_NAMES = {"load_patterns": ("load_pattern",), "diaphragms": ("diaphragm",),
                      "shell_sections": ("shell_section", "slab_section", "deck_section", "wall_section")}

    def _define(self, attr: str, title: str, factory, only=None):
        d = dialogs.DefineDialog(self.doc, attr, title, factory, parent=self, only=only)
        if d.exec() and d.renamed:
            s = self.state.settings
            for old, new in d.renamed:
                for key in self._SETTING_NAMES.get(attr, ()):
                    if getattr(s, key, None) == old:
                        setattr(s, key, new)

    def edit_grid_stories(self):
        from .grid_manager import GridSystemsManager
        GridSystemsManager(self.doc, self).exec()

    def _sel(self):
        return self.state.selected()

    def _has_selection(self) -> bool:
        if self._have("any"):
            return True
        return self._wait_for("any", 2)

    def edit_divide(self):
        """Edit > Edit Frames > Divide Frames: equal pieces, a maximum length, given
        distances, or where something meets the frame (joints, crossing frames, grid
        lines, reference lines, story levels, shell edges)."""
        if not self.state.frames:
            return self._need("frame")
        from . import frame_divide as FD
        from .divide_dialog import DivideFramesDialog
        from .tools import divide_frames_at
        m = self.doc.model
        L = "coordinates"
        d = DivideFramesDialog(10 * m.options.merge_tolerance, self, model=m)
        if not d.exec():
            return
        kind, v = d.choice()
        frames = [f for f in self.state.frames if f in m.frames]
        if kind == "equal":
            st = FD.equal(m, frames, v["n"])
        elif kind == "length":
            st = FD.max_length(m, frames, v["lmax"])
        elif kind == "dist":
            try:
                vals = FD.parse_numbers(v["values"])
            except ValueError:
                return QtWidgets.QMessageBox.warning(self, "Divide Frames", "Distances: numbers separated by commas, "
                                                     "or n@d for n equal steps of d.")
            if not v["rel"]:
                from .forms import display_units
                du = display_units()
                if du is not None:
                    k = du.factor(L)
                    vals = [x / k for x in vals]
            st = FD.distances(m, frames, vals, "J" if v["end"] == "End J" else "I", relative=v["rel"])
        else:
            tol = v["tol"]
            parts = []
            if v["joints"]:
                parts.append(FD.at_joints(m, frames, tol))
            if v["frames"]:
                others = frames if v["frames_scope"].startswith("Selected") else None
                parts.append(FD.at_crossing_frames(m, frames, others, tol, cut_others=v["cut_others"]))
            if v["grids"]:
                if v["grid_which"] not in ("shown", "all") and not v["grid_which"]:
                    return QtWidgets.QMessageBox.information(self, "Divide Frames", "No grid line was chosen.")
                parts.append(FD.at_grid_lines(m, frames, tol, grids=v["grid_which"]))
            if v["ref"]:
                axes = {"X and Y": "XY", "X, Y and Z": "XYZ"}.get(v["ref_axes"], v["ref_axes"])
                parts.append(FD.at_reference_lines(m, frames, axes, tol))
            if v["stories"]:
                parts.append(FD.at_stories(m, frames))
            if v["edges"]:
                parts.append(FD.at_shell_edges(m, frames, tol))
            st = FD.merge(*parts)
        st = {f: ss for f, ss in st.items() if ss}
        if not st:
            return QtWidgets.QMessageBox.information(self, "Divide Frames", "Nothing to divide: no point was found "
                                                     "inside the selected frames.")
        created = self._try("Divide Frames", lambda: divide_frames_at(self.doc, st))
        if created is None:
            return
        self.state.set_selection(created)
        self._info(f"Divide Frames: {len(st)} frame(s) divided into {len(created)} piece(s)")

    def edit_point(self):
        pts = list(self.state.points)
        if len(pts) != 1:
            QtWidgets.QMessageBox.information(self, "Edit point", "Select exactly one point.")
            return
        p = self.doc.model.points[pts[0]]
        d = dialogs.VectorDialog(f"Point {p.name}", ("X", "Y", "Z"), defaults=(p.x, p.y, p.z), parent=self)
        if d.exec():
            from .tools import set_point_coordinates
            set_point_coordinates(self.doc, p.name, *d.values())

    # ------------------------------------------------------------- select
    def select_by_story(self):
        d = dialogs.ChoiceDialog("Select by story", "Story", [s.name for s in self.doc.model.stories_bottom_up()][::-1], self)
        if d.exec():
            st = d.value()
            m = self.doc.model
            self.state.set_selection([f.name for f in m.frames.values() if f.story == st],
                                        [a.name for a in m.areas.values() if a.story == st],
                                        [p.name for p in m.points.values() if p.story == st])

    def select_by_section(self):
        d = dialogs.ChoiceDialog("Select by section", "Frame section", list(self.doc.model.frame_sections), self)
        if d.exec():
            sec = d.value()
            self.state.set_selection([f.name for f in self.doc.model.frames.values() if f.section == sec])

    # ------------------------------------------------------------- assign
    _KIND_WORDS = {"point": "joints", "frame": "frames", "area": "floors / walls (shells)",
                   "any": "objects", "point_area": "joints or floors"}

    def _have(self, kind: str) -> bool:
        st = self.state
        return bool({"point": st.points, "frame": st.frames, "area": st.areas,
                     "point_area": st.points or st.areas,
                     "any": any(self._sel()) or st.panels or st.strips}.get(kind, any(self._sel())))

    def _need(self, kind: str) -> bool:
        """A command needs objects of ``kind``.  Selected already: go on.  Nothing selected:
        the command waits - select the objects, then press Enter or right-click to run it
        (both orders work for every command that works on a selection)."""
        if self._have(kind):
            return True
        return self._wait_for(kind, 2)

    def _wait_for(self, kind: str, depth: int) -> bool:
        import sys
        fr = sys._getframe(depth)
        name = fr.f_code.co_name
        meth = getattr(self, name, None)
        if meth is None or not callable(meth) or getattr(self, "_running_pending", False):
            QtWidgets.QMessageBox.information(self, "Nothing selected",
                                              f"Select one or more {self._KIND_WORDS.get(kind, kind)} first.")
            return False
        code = fr.f_code
        args = [fr.f_locals[a] for a in code.co_varnames[1:code.co_argcount] if a in fr.f_locals]
        label = name
        for pre in ("assign_", "edit_", "select_", "display_"):
            label = label[len(pre):] if label.startswith(pre) else label
        label = label.replace("_", " ").strip().title() or name
        self.begin_pick_for(kind, lambda: meth(*args), label)
        return False

    def begin_pick_for(self, kind: str, run, label: str):
        """Wait for a selection of ``kind`` objects; Enter / right-click runs ``run``."""
        self._pending_assign = (kind, run, label)
        if self.state.tool.name not in ("select", "select_line"):
            a = self.tool_actions.get("select")
            if a is not None:
                a.trigger()
        self._show_pending_hint()

    def _show_pending_hint(self):
        p = getattr(self, "_pending_assign", None)
        if p is not None:
            self._set_hint(f"{p[2]}: select the {self._KIND_WORDS.get(p[0], p[0])}, then press Enter "
                           f"or right-click  -  Esc cancels")

    def cancel_pending_assign(self):
        if getattr(self, "_pending_assign", None) is not None:
            self._pending_assign = None
            self.state.update_hint()

    def _pending_right_click(self, hit=None) -> bool:
        """A model window was right-clicked.  While a command waits for its objects the click
        runs the command (an object under the cursor joins the selection if it fits) - not
        the object's own right-click menu, which is for when no command waits."""
        p = getattr(self, "_pending_assign", None)
        if p is None:
            return False
        if hit and not self._have(p[0]):
            kind, name = hit[0], hit[1]
            if p[0] in (kind, "any") or (p[0] == "point_area" and kind in ("point", "area")):
                self.state.toggle(kind, name, True)
        self.run_pending_assign()
        return True

    def run_pending_assign(self) -> bool:
        """Enter / right-click while an Assign command waits: its form for the selection."""
        p = getattr(self, "_pending_assign", None)
        if p is None:
            return False
        kind, run, label = p
        if not self._have(kind):
            self.statusBar().showMessage(f"{label}: no {self._KIND_WORDS.get(kind, kind)} selected yet", 5000)
            self._show_pending_hint()
            return True
        self._pending_assign = None
        self.state.update_hint()
        self._running_pending = True
        try:
            run()
        finally:
            self._running_pending = False
        return True

    def assign_restraints(self):
        """Assign > Joint > Restraints, in the box at the lower left (pictures, inclined
        supports); pick joints, Apply / OK."""
        from .object_info import RestraintPicker

        def widget(p):
            w = RestraintPicker(p.restraints, p.local_axes)
            if getattr(self.state.tool, "differ", False):
                w.set_varies()
                self.state.tool.to_choose = lambda: w.varies

            def values():
                if w.varies:
                    raise ValueError("the picked joints have different supports - choose a support type")
                return w.restraints(), w.local_axes()
            return w, values

        def apply(names, v):
            val, la = v
            self.doc.edit(lambda m: [(setattr(m.points[p], "restraints", val), setattr(m.points[p], "local_axes", la))
                                     for p in names])
        self.assign_form("point.restraints", "Restraints", ("point",), apply, widget=widget,
                         state=lambda p: (tuple(p.restraints), p.local_axes if any(p.local_axes or ()) else None))

    def assign_diaphragm(self, picks=("point", "area")):
        """Assign > Joint / Slab > Diaphragms, in the box: joints and / or floors."""
        m = self.doc.model

        def fields(o):
            cur = getattr(o, "diaphragm", None) or "(none)"
            return [("d", "Diaphragm", cur, {"choices": ["(none)"] + list(self.doc.model.diaphragms)})]

        def apply(names, v):
            val = None if v["d"] == "(none)" else v["d"]
            if tuple(picks) == ("area",):
                names = self._of_kind(names, "Slab")
            self.doc.edit(lambda mm: [setattr(mm.points[n] if n in mm.points else mm.areas[n], "diaphragm", val)
                                      for n in names if n in mm.points or n in mm.areas])
        # (Slab > Diaphragms: the floors of the picked shells - a wall given a diaphragm would tie
        # its top joints to it)
        self.assign_form("diaphragm." + "_".join(picks), "Diaphragms", tuple(picks), apply, fields=fields,
                         of="Slab" if tuple(picks) == ("area",) else "",
                         note=None if m.diaphragms else "No diaphragm defined yet: Define > Diaphragms.")

    def assign_frame_section(self):
        """Assign > Frame > Section Property: a command (choose here, pick, Enter / right-click)."""
        self.load_command("frame_section")

    def assign_shell_section(self):
        if not self._need("area"):
            return
        d = dialogs.ChoiceDialog("Assign shell section", "Section", list(self.doc.model.shell_sections), self)
        if d.exec():
            sec, names = d.value(), list(self.state.areas)
            self.doc.edit(lambda m: [setattr(m.areas[n], "section", sec) for n in names])

    def assign_releases(self):
        if not self._need("frame"):
            return
        d = dialogs.ChoiceDialog("Frame releases", "Ends", ["Fixed (no releases)", "Pinned both ends (M2, M3)",
                                                              "Pinned at start", "Pinned at end"], self)
        if d.exec():
            choice, names = d.box.currentIndex(), list(self.state.frames)
            pin = (False, False, False, False, True, True)
            free = (False,) * 6

            def mutate(m):
                for n in names:
                    f = m.frames[n]
                    f.releases_i = pin if choice in (1, 2) else free
                    f.releases_j = pin if choice in (1, 3) else free

            self.doc.edit(mutate)

    def _assign_load(self, kind: str):
        if not self._need(kind):
            return
        if not self.doc.model.load_patterns:
            QtWidgets.QMessageBox.information(self, "No load pattern", "Define a load pattern first (Define > Load Patterns).")
            return
        d = dialogs.LoadDialog(self.doc.model, kind, self)
        if d.exec():
            try:
                d.apply(self.doc, frames=list(self.state.frames), areas=list(self.state.areas), points=list(self.state.points))
            except (ModelError, ValueError) as exc:
                QtWidgets.QMessageBox.warning(self, "Load", str(exc))

    # --------------------------------------------------------------- files
    def settings_store(self) -> QtCore.QSettings:
        """The program settings (a scratch file when the window was made without any)."""
        if self.qsettings is None:
            import tempfile
            # (one per process: a window made without settings never reads another run's choices)
            path = os.path.join(tempfile.gettempdir(), f"structstudio-session-{os.getpid()}.ini")
            try:  # process ids are reused: a file left by an earlier run would bring its choices back
                os.remove(path)
            except OSError:
                pass
            self.qsettings = QtCore.QSettings(path, QtCore.QSettings.IniFormat)
        return self.qsettings

    @property
    def recent(self):
        from .start_page import RecentModels
        if getattr(self, "_recent", None) is None:
            self._recent = RecentModels(self.settings_store())
        return self._recent

    def _remember(self, path: str, model=None):
        try:
            self.recent.add(path, model if model is not None else self.doc.model,
                            analysed=self.doc.results is not None)
        except Exception as exc:  # the list is a convenience: never stop an open / save for it
            self.logger.log(f"Recent models: {exc}")

    def show_start_page(self):
        """File > Start Page: New Model / Browse / Import and the recent models."""
        from .start_page import StartDialog
        d = StartDialog(self.settings_store(), self, self.recent)
        ok = d.exec()
        a = getattr(self, "act_start_page", None)
        if a is not None:  # its "Show this window at startup" box and Options > Show Start Page agree
            a.blockSignals(True)
            a.setChecked(StartDialog.show_at_startup(self.settings_store()))
            a.blockSignals(False)
        if not ok or not d.choice:
            return None
        kind = d.choice[0]
        if kind == "new":
            self.new_model()
        elif kind == "open":
            self.open_model()
        elif kind == "import":
            self.import_csi()
        elif kind == "recent":
            self._open(d.choice[1])
        return d.choice

    def set_glue_grids(self, on: bool):
        self.doc.glue_grids = bool(on)
        self.settings_store().setValue("grid/move_objects", bool(on))
        self.statusBar().showMessage("Moved grid lines carry the joints on them" if on
                                     else "Moved grid lines leave the objects where they are", 4000)

    def set_stories_carry(self, on: bool):
        self.doc.stories_carry = bool(on)
        self.settings_store().setValue("stories/move_objects", bool(on))
        self.statusBar().showMessage("New story heights move the objects with their stories" if on
                                     else "New story heights change only the levels", 4000)

    def _grid_tool(self, key: str):
        if not self.state.grid_mode:
            self.state.set_grid_mode(True)
        self.state.set_tool(key)

    def _grid_mode_changed(self, on: bool):
        """Grid Mode on / off: its toolbar in place of the draw palette."""
        self.act_grid_mode.blockSignals(True)
        self.act_grid_mode.setChecked(on)
        self.act_grid_mode.blockSignals(False)
        bar = getattr(self, "grid_bar", None)
        if bar is None:
            bar = self.grid_bar = QtWidgets.QToolBar("Grid Mode")
            bar.setObjectName("grid_mode")
            bar.setOrientation(QtCore.Qt.Vertical)
            bar.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
            title = QtWidgets.QLabel(" GRID MODE ")
            title.setStyleSheet("color: white; background: #d35400; font-weight: bold; padding: 3px;")
            bar.addWidget(title)
            for k in ("grid_select", "grid_line", "grid_offset", "grid_move", "grid_copy"):
                bar.addAction(self.tool_actions[k])
            bar.addSeparator()
            from .grid_tools import show_all_grid_lines
            bar.addAction(self._make("Show Hidden", lambda: self._info(
                f"{show_all_grid_lines(self.doc)} hidden grid line(s) shown"),
                tip="Show all hidden grid lines"))
            bar.addAction(self._make("Table...", self.edit_grid_stories,
                                     tip="Edit Stories and Grid Systems: the same grid lines in the table"))
            bar.addSeparator()
            bar.addAction(self._make("Done", lambda: self.state.set_grid_mode(False),
                                     tip="Leave Grid Mode (Esc with nothing selected)"))
            self.addToolBar(QtCore.Qt.LeftToolBarArea, bar)
        if on:
            self._draw_bar_was = self.draw_toolbar.isVisible()
            self.draw_toolbar.setVisible(False)
            bar.setVisible(True)
            plans = [v for v in self.views.visible_viewports() if v.config.kind == "plan"]
            if not plans:
                self._info("Grid Mode works in plan windows: switch a window to a plan")
        else:
            bar.setVisible(False)
            self.draw_toolbar.setVisible(getattr(self, "_draw_bar_was", True))

    def grid_line_properties(self, hit):
        from .grid_tools import grid_line_properties
        return grid_line_properties(self, hit)

    def set_start_page_at_startup(self, on: bool):
        from .start_page import KEY_SHOW
        self.settings_store().setValue(KEY_SHOW, bool(on))

    def _fill_recent_menu(self, menu: QtWidgets.QMenu):
        menu.clear()
        entries = self.recent.entries()[:10]
        for k, e in enumerate(entries, 1):
            a = menu.addAction(f"&{k % 10}  {e.get('name') or os.path.basename(e['path'])}")
            a.setToolTip(e["path"])
            a.setStatusTip(e["path"])
            a.setEnabled(os.path.exists(e["path"]))
            a.triggered.connect(lambda _=False, p=e["path"]: self._open(p))
        if not entries:
            a = menu.addAction("(no recent models)")
            a.setEnabled(False)
        menu.addSeparator()
        menu.addAction("Start Page...", self.show_start_page)

    def _report_command_notes(self):
        """What the last command said (Document.note) and the duplicate members it
        made: information in the log and the status bar, warnings in a message that
        does not stop the work."""
        notes, dups = list(self.doc.notes), list(self.doc.duplicates)
        self.doc.notes, self.doc.duplicates = [], []
        warn = []
        for level, text in notes:
            self.logger.log(("WARNING " if level == "warning" else "") + text)
            if level == "warning":
                warn.append(text)
            else:
                self.statusBar().showMessage(text, 8000)
        if warn:
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Structural Studio", "\n\n".join(warn),
                                        QtWidgets.QMessageBox.Ok, self)
            box.setModal(False)
            box.show()
            self._note_box = box
        if dups:
            self.warn_duplicates(dups)

    def warn_duplicates(self, issues):
        """Members / shells the last command put on top of others: say so and offer
        Undo (the members could differ in section or loads, so none is deleted
        silently - Check Model lists them again later)."""
        rev = self.doc.revision
        for it in issues:
            self.logger.log(f"WARNING {it.code}: {it.message}")
        lines = [it.message for it in issues[:6]] + ([f"... and {len(issues) - 6} more"] if len(issues) > 6 else [])
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        twice = all(it.code in ("DUPLICATE_FRAME", "OVERLAPPING_FRAMES", "DUPLICATE_AREA") for it in issues)
        box.setWindowTitle("Duplicate members" if twice else "Check what was drawn")
        box.setText("The last command put members on top of existing ones:" if twice else
                    "The last command made something that is probably not what was meant:")
        box.setInformativeText("\n".join(lines) + "\n\nUndo removes what the command made. "
                               "Keep leaves both (Analyze > Check Model lists them).")
        undo = box.addButton("Undo", QtWidgets.QMessageBox.AcceptRole)
        select = box.addButton("Select Them", QtWidgets.QMessageBox.ActionRole)
        box.addButton("Keep", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(undo)

        def done(btn):
            if btn is undo and self.doc.revision == rev and self.doc.can_undo:
                self.doc.undo()
            elif btn is select:
                fr = sorted({n for it in issues for n in it.frames})
                ar = sorted({n for it in issues for n in it.areas})
                self.state.set_selection(fr, ar)
        box.buttonClicked.connect(done)
        box.setModal(False)
        box.show()
        self._duplicate_box = box
        return box

    def maybe_save_changes(self, action: str = "Continue") -> bool:
        """Before the model is replaced or closed (New, Open, Import, Close, Exit):
        unsaved changes are saved, discarded or the command is cancelled.  True when
        the command may go on (function audit FA04)."""
        if action != "Exit" and self._import_running():
            # (the import was started for the model as it was: nothing else takes its place
            # meanwhile - CW01, 2026-12-12)
            QtWidgets.QMessageBox.information(self, action, "An import is running. Wait for it to finish.")
            return False
        if not self.doc.dirty:
            return True
        name = os.path.basename(self.doc.path) if self.doc.path else (self.doc.model.info.name or "Untitled")
        B = QtWidgets.QMessageBox
        ans = B.question(self, action, f"Save the changes to {name} before you go on?\n\n"
                         "Discard throws the changes away; Cancel keeps working on this model.",
                         B.Save | B.Discard | B.Cancel, B.Save)
        if ans == B.Discard:
            return True
        if ans != B.Save:
            return False
        try:
            if self.doc.path:
                self.save_model()
            else:
                self.save_model_as()
        except Exception as exc:  # disk full, no permission ...: the model stays as it is
            B.warning(self, "Save", f"The model was not saved:\n{exc}")
            return False
        return not self.doc.dirty

    def new_model(self):
        if not self.maybe_save_changes("New Model"):
            return
        from .new_model import NewModelWizard
        d = NewModelWizard(self, self.settings_store())
        self._new_model_dialog = d
        if d.exec():
            try:
                model = d.model()
            except (ValueError, ModelError) as exc:
                QtWidgets.QMessageBox.warning(self, "New model", str(exc))
                return
            self.doc.set_new(model)  # (unsaved: Close / New / Open ask before it is thrown away)
            self.views.reset_views()  # (a new model: the windows show it as they start)
            self._sync_display_actions()
            for vp in self.views.viewports:
                vp.apply_camera()
            self.logger.log(f"New model: {len(model.grid_lines)} grid lines, {len(model.stories)} stories")

    def open_model(self):
        from ..io.importers import FILE_FILTER
        if not self.maybe_save_changes("Open"):
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open model", "", "Structural Studio (*.ssj.json *.json);;Backups (*.ssj.json.bak);;" + FILE_FILTER)
        if path:
            self._open(path, asked=True)

    def _open(self, path: str, asked: bool = False):
        """Open a Structural Studio model; ETABS / SAP2000 / SAFE files go through Import.
        The program's own backup (``.ssj.json.bak``) opens as a new, unsaved copy."""
        if not asked and not self.maybe_save_changes("Open"):
            return None
        if _is_backup(path):
            return self._open_copy(path, _beside_backup(path), "backup")
        if not path.lower().endswith(".json"):
            return self.import_csi(path, asked=True)
        try:
            self.doc.open(path, gather_springs=True)
        except Exception as exc:  # bad or foreign JSON: tell the user, keep the current model
            QtWidgets.QMessageBox.critical(self, "Open failed", f"{os.path.basename(path)}:\n{exc}")
            return None
        for vp in self.views.viewports:
            vp.apply_camera()
        self._sync_grid_mode()
        self.logger.log(f"Opened {path}")
        self._remember(path)
        return path

    def _open_copy(self, path: str, suggested: str, what: str, *, recovery_entry=None):
        """The model of a backup or a recovery point, as a new unsaved model: the file it is
        read from - and the project it belongs to - are not written (CW03 / P-B)."""
        try:
            self.doc.open(path, as_copy=True, suggested=suggested, recovery_entry=recovery_entry, gather_springs=True)
        except Exception as exc:  # (damaged: said; the model here and every file stay as they are)
            QtWidgets.QMessageBox.critical(self, "Open failed", f"This {what} cannot be read:\n"
                                           f"{os.path.basename(path)}\n{exc}\n\nNo file was changed.")
            return None
        for vp in self.views.viewports:
            vp.apply_camera()
        self._sync_grid_mode()
        self.logger.log(f"Opened the {what} {path} as a copy, not saved yet (File > Save As)")
        self.statusBar().showMessage(f"Opened as a copy - not saved yet", 8000)
        return path

    def import_e2k(self):  # kept for scripts / older shortcuts
        self.import_csi()

    def import_csi(self, path: Optional[str] = None, asked: bool = False):
        """File > Import: any ETABS / SAP2000 / SAFE model or table export."""
        from ..io.importers import FILE_FILTER, detect, program_of
        if not asked and not self.maybe_save_changes("Import"):
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import ETABS / SAP2000 / SAFE model", "", FILE_FILTER)
        if not path:
            return
        if detect(path) == "native":
            prog = program_of(path) or "CSI program"
            ok = QtWidgets.QMessageBox.question(
                self, "Import native file",
                f"{os.path.basename(path)} is a native {prog} file.\n\nThe {prog} installed on this computer will "
                "open a copy of it and write it as text (your file is not changed). This can take a minute.\n\n"
                "Continue?")
            if ok != QtWidgets.QMessageBox.Yes:
                return
        encoding = self._ask_encoding(path)
        if encoding is False:
            return
        self._import_async(path, encoding)

    def _ask_encoding(self, path: str):
        """A text file that does not say its encoding: the code page is chosen by eye, from
        the names of the file as each code page reads them (I02).  None: nothing to choose;
        False: cancelled."""
        from ..io.importers import encoding_choices
        try:
            got = encoding_choices(path)
        except Exception:
            return None
        if not got or not got[1]:
            return None
        from .encoding_dialog import EncodingDialog
        d = EncodingDialog(os.path.basename(path), got[0], got[1], self)
        self._encoding_dialog = d
        return d.encoding() if d.exec() else False

    def _import_async(self, path: str, encoding: Optional[str] = None):
        worker = ImportWorker(path, encoding)
        dlg = QtWidgets.QProgressDialog(f"Importing {os.path.basename(path)} ...", None, 0, 0, self)
        dlg.setWindowTitle("Import")
        dlg.setWindowModality(QtCore.Qt.WindowModal)
        dlg.setMinimumDuration(300)
        self._import_worker = worker
        # the import belongs to the document as it is now: what it reads replaces THIS model,
        # not one that was opened or changed while the file was being read (CW01, 2026-12-12)
        job = {"running": True, "key": self._doc_key(), "path": path}
        self._import_job = job
        self.statusBar().showMessage(f"Importing {os.path.basename(path)} ...")

        def done(res):
            retire(dlg)
            job["running"] = False
            self.statusBar().clearMessage()
            if self._import_job is not job or self._doc_key() != job["key"]:
                self.logger.log(f"Import of {path} finished after the model changed: not opened")
                QtWidgets.QMessageBox.information(
                    self, "Import", f"{os.path.basename(path)} was read, but the model changed meanwhile.\n"
                    "It was not opened. Import it again.")
                return
            self.doc.set_imported(res.model, res.report, gather_springs=True)
            self._after_import(path, res)

        def failed(msg):
            retire(dlg)
            job["running"] = False
            self.statusBar().clearMessage()
            QtWidgets.QMessageBox.critical(self, "Import failed", msg)

        worker.finished_ok.connect(done)
        worker.failed.connect(failed)
        worker.start()
        return worker

    # ------------------------------------------------------------ recovery (P-B)
    def _start_recovery(self):
        """This window's recovery point: written now and then while there is unsaved work."""
        from .recovery import RecoveryPoint
        self.recovery = RecoveryPoint(self.doc)
        self._recovery_last = time.monotonic()
        t = QtCore.QTimer(self)
        t.setInterval(30_000)
        t.timeout.connect(self._recovery_tick)
        t.start()
        self._recovery_timer = t

    def _recovery_minutes(self) -> float:
        from .recovery import MINUTES
        try:
            v = self.qsettings.value("recovery/minutes", MINUTES) if self.qsettings is not None else MINUTES
            return max(0.0, float(v))
        except (TypeError, ValueError):
            return MINUTES

    def _recovery_tick(self, force: bool = False) -> bool:
        """Write the recovery point when it is time (``force``: now).  True when written."""
        rec = getattr(self, "recovery", None)
        if rec is None:
            return False
        if not self.doc.dirty:
            if rec._file:  # (the work is in its file: no point is left behind)
                rec.clear()
            self._recovery_last = time.monotonic()
            return False
        minutes = self._recovery_minutes()
        if not force and (minutes <= 0 or time.monotonic() - self._recovery_last < minutes * 60):
            return False
        if not rec.due():
            return False
        self._recovery_last = time.monotonic()
        if rec.write():
            return True
        if rec.error != getattr(self, "_recovery_said", None):  # (said once per reason, never a form)
            self._recovery_said = rec.error
            self.logger.log(f"Recovery point not written: {rec.error}")
            self.statusBar().showMessage(f"Recovery point not written: {rec.error}", 10000)
        return False

    def offer_recovery(self) -> int:
        """At start: the work a program that did not close left behind is shown (when, which
        project, what is in it) and can be opened as a copy.  Returns how many there are."""
        from . import recovery
        try:
            entries = recovery.found()
        except OSError:
            return 0
        if not entries:
            return 0
        from .recovery_ui import RecoveryDialog
        d = RecoveryDialog(entries, self)
        self._recovery_dialog = d
        if d.exec() and d.chosen is not None:
            self.open_recovered(d.chosen)
        return len(entries)

    def open_recovered(self, entry: dict):
        """Open a recovery point as an unsaved copy; the project file and its backup are not
        touched.  The point is removed once this window has written one of its own."""
        from . import recovery
        if entry.get("damaged"):
            QtWidgets.QMessageBox.warning(self, "Recover", f"This recovery point cannot be read: {entry['damaged']}.")
            return None
        if not self.maybe_save_changes("Recover"):
            return None
        got = self._open_copy(entry["path"], recovery.suggested_name(entry), "recovery point",
                              recovery_entry=entry)
        if got is not None and self._recovery_tick(force=True):
            recovery.discard(entry)
        return got

    def _doc_key(self):
        """The document as it is now: which project, and which state of it."""
        d = self.doc
        return (getattr(d, "project_serial", 0), getattr(d, "_state", None), d.revision, id(d.model))

    def _abandon_import(self) -> None:
        """The window closes while a file is still being read: what the reader gives belongs
        to no document any more, and its thread is kept until it ends (a thread destroyed
        while it runs stops the program)."""
        job, w = getattr(self, "_import_job", None), getattr(self, "_import_worker", None)
        if not (job and job.get("running")) or w is None:
            return
        job["running"] = False
        self._import_job = None
        for sig in (w.finished_ok, w.failed):
            try:
                sig.disconnect()
            except (RuntimeError, TypeError):
                pass
        if not w.wait(200):
            _ABANDONED.append(w)
            w.finished.connect(lambda w=w: _ABANDONED.remove(w) if w in _ABANDONED else None)
            app = QtWidgets.QApplication.instance()
            if app is not None:  # (the program ends first: the reader is stopped, not left running)
                app.aboutToQuit.connect(lambda w=w: (w.terminate(), w.wait(2000)) if w.isRunning() else None)

    def _import_running(self) -> bool:
        job = getattr(self, "_import_job", None)
        return bool(job and job.get("running"))

    def _after_import(self, path, res):
        self.logger.log(f"Imported {path}")
        self._remember(path, res.model)
        self.logger.log(res.report)
        for vp in self.views.viewports:
            vp.apply_camera()
        self._sync_grid_mode()
        losses = list(getattr(res, "losses", None) or getattr(res.model, "import_issues", None) or [])
        if res.warnings or res.skipped or losses:
            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Information)
            box.setWindowTitle("Import report")
            box.setTextFormat(QtCore.Qt.PlainText)
            src = f"{res.program} {res.version}".strip() or "CSI"
            omitted = (f"{len(losses)} item(s) not imported" if losses else
                       f"{sum(res.skipped.values())} item(s) not supported yet")
            box.setText(f"Imported {os.path.basename(path)} ({src}).\n{len(res.warnings)} warning(s), "
                        f"{omitted} - see details.")
            if losses:
                counts = getattr(res, "counts", None)

                def review():
                    self._import_review = ImportLossReview(self, path, losses, counts)
                    self._import_review.open()

                box.addButton("Review omissions...", QtWidgets.QMessageBox.ActionRole).clicked.connect(review)
                box.setStandardButtons(QtWidgets.QMessageBox.Ok)
                box.setDefaultButton(QtWidgets.QMessageBox.Ok)
            box.setDetailedText(res.report)
            box.open()
            self._import_box = box

    def save_model(self):
        if not self.doc.path:
            return self.save_model_as()
        B = QtWidgets.QMessageBox
        try:
            self.doc.save()
        except ModelError as exc:
            if exc.code != "FILE_CHANGED":  # (a value no file can hold ...: said; the model stays, unsaved)
                B.warning(self, "Save", exc.message)
                return False
            # someone else saved the file since it was opened here: their work or ours - asked
            box = B(B.Warning, "Save", f"{exc.message}.", B.NoButton, self)
            box.setInformativeText("Overwrite: their changes are lost.  Save As: this model goes to another file "
                                   "and theirs stays.  Cancel: nothing is saved (open the file again to see theirs).")
            over = box.addButton("Overwrite", B.DestructiveRole)
            other = box.addButton("Save As...", B.AcceptRole)
            box.addButton(B.Cancel)
            box.setDefaultButton(other)
            box.exec()
            hit = box.clickedButton()
            if hit is over:
                return self._save_to(self.doc.path, force=True)
            if hit is other:
                return self.save_model_as()
            return False
        except OSError as exc:
            if B.warning(self, "Save", f"The model could not be saved to\n{self.doc.path}\n\n{exc.strerror or exc}"
                         "\n\nThe model is still here, unsaved.  Save it to another place?",
                         B.Yes | B.No, B.Yes) == B.Yes:
                return self.save_model_as()
            return False
        self.logger.log(f"Saved {self.doc.path}")
        self._remember(self.doc.path)
        return True

    def _save_to(self, path: str, force: bool = False) -> bool:
        self.doc.save(path, force=force)
        self.logger.log(f"Saved {path}")
        self._remember(path)
        return True

    def save_model_as(self):
        """Save As: a file chosen; a place that cannot be written (a folder that is not there,
        no permission) is said and another one asked for - the model stays as it is."""
        B = QtWidgets.QMessageBox
        start = self.doc.path or getattr(self.doc, "suggested_path", None) or "model.ssj.json"
        while True:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save model", start, "Structural Studio (*.ssj.json)")
            if not path:
                return False
            try:
                # (a file chosen in the form is overwritten knowingly: the form asked)
                return self._save_to(path, force=True)
            except ModelError as exc:
                B.warning(self, "Save As", exc.message)
                return False
            except OSError as exc:
                if B.warning(self, "Save As", f"The model could not be saved to\n{path}\n\n{exc.strerror or exc}"
                             "\n\nChoose another place?  (The model is still here, unsaved.)",
                             B.Retry | B.Cancel, B.Retry) != B.Retry:
                    return False
                start = path

    def export_results(self):
        if self.doc.results is None:
            QtWidgets.QMessageBox.information(self, "No results", "Run the analysis first.")
            return
        # Native save dialogs run a nested event loop. A completed import,
        # analysis, unit change or edit can supersede this export meanwhile.
        source, results = self._doc_key(), self.doc.results
        from .forms import ask
        n_sh = len(self.doc.results.am.shells)
        v = ask(self, "Export Results (JSON)",
                [("combos", "Include load combinations", True),
                 ("shells", f"Include shell forces ({n_sh} shell elements)" if n_sh else "Include shell forces (none)",
                  bool(n_sh) and n_sh <= 20000)],
                note="Every analysis case: joint displacements and reactions, base reaction (FX ... MZ, max / min), "
                     "frame forces, modal tables. Values in the model units; envelopes have a ...Min column. "
                     "Shell forces are the rows of the Shell forces table (large for big models).")
        if not v:
            return
        from . import file_guard
        start = file_guard.suggest(self.doc.path)
        if self.doc.path:
            start = os.path.join(os.path.dirname(self.doc.path), start)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export results", start, "JSON (*.json)")
        if path and file_guard.refuse(self, path, "Export Results"):
            return  # (the open project or its backup: not written, whatever the form asked)
        if path:
            if source != self._doc_key() or results is not self.doc.results:
                QtWidgets.QMessageBox.warning(self, "Export Results",
                                              "The model or results changed. Review them before exporting again.")
                return
            try:
                from ..provenance import atomic_export, provenance
                data = results.to_dict(combinations=v["combos"], shells=v["shells"])
                data = {"provenance": provenance(self.doc.model, results, path=self.doc.path,
                                                 status=self.doc.results_status()[0]), **data}
                with atomic_export(path) as temp:
                    with open(temp, "w", encoding="utf-8") as fh:
                        json.dump(data, fh, indent=1, allow_nan=False)
            except (OSError, ValueError) as exc:
                QtWidgets.QMessageBox.warning(self, "Export Results", f"The results could not be written to\n{path}"
                                              f"\n\n{exc}")
                return
            self.logger.log(f"Exported {path}")
            self.statusBar().showMessage(f"Results exported: {path}", 5000)

    def screenshot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save screenshot", "view.png", "PNG (*.png)")
        from . import capture, file_guard
        if not path or file_guard.refuse(self, path, "Screenshot", sidecar=True):
            return
        try:
            from ..provenance import atomic_export
            with atomic_export(path, csv_metadata=True) as temp:
                self.views.active.screenshot(temp)
                capture.picture_sidecar(self, temp, "Viewport screenshot")
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Screenshot", f"The picture could not be saved.\n{exc}")

    # ------------------------------------------------------------ analysis
    def model_check_issues(self):
        """Analyze > Check Model: structural errors (validate) and geometry problems
        (members drawn twice, overlaps, zero length / area, joints not merged ...)."""
        from .. import diagnostics as dg
        from ..api import _located
        from ..model.checks import geometry_issues
        m = self.doc.model
        issues = []
        for e in m.validate():
            attr = name = None
            if e.path and "." in e.path:
                a, n = e.path.split(".", 1)
                if a in ("points", "frames", "areas") and n in getattr(m, a):
                    attr, name = a, n
            issues.append(dg.Issue("error", f"{e.code}: {e.message}", attr, name))
        seen = {(i.attr, i.name, i.message.split(":")[0]) for i in issues}
        for g in geometry_issues(m):
            if g.code in ("ZERO_LENGTH_FRAME", "ZERO_AREA", "REPEATED_CORNER") and \
                    any(i.name in (g.frames + g.areas) for i in issues):
                continue  # validate already says it
            attr, names = (("frames", g.frames) if g.frames else ("areas", g.areas) if g.areas
                           else ("points", g.points))
            issues.append(dg.Issue(g.severity, f"{g.code}: {g.message}", attr, names[0] if names else None,
                                   hint="double-click selects it" if names else ""))
        del seen
        # (22 Dec 2026, Codex P2-8) hinge values no document gives, still as they start
        from ..engine.nonlinear.hinge_place import start_value_issues
        for _pn, msg, frames in start_value_issues(m):
            issues.append(dg.Issue("warning", f"HINGE_START_VALUES: {msg}", "frames", frames[0],
                                   hint="Set them in Define > Frame Hinges"))
        # (22 Dec 2026, owner) hinges that take each member's own values and cannot have them - before the run
        from ..engine.nonlinear.hinge_place import conflict_issues, left_elastic, material_issues, member_value_issues
        for fr, _h, msg in material_issues(m):  # (25 Dec 2026, Codex P1-01)
            issues.append(dg.Issue("warning", f"HINGE_MATERIAL: {msg}", "frames", fr, hint="Assign > Frame > Hinges"))
        for fr, msg, code in conflict_issues(m):  # (24 Dec 2026, Codex P0-01: a hinge the solver has no place for)
            issues.append(dg.Issue("error", f"{code}: {msg}", "frames", fr, hint="Assign > Frame > Hinges"))
        for fr, msg in member_value_issues(m):
            issues.append(dg.Issue("error", f"HINGE_VALUES: {msg}", "frames", fr,
                                   hint="Assign > Frame > Hinges, or Define > Frame Hinges"))
        bare = left_elastic(m)
        if bare:
            issues.append(dg.Issue("warning", f"NO_HINGE: {len(bare)} member(s) stay elastic in the push: "
                                              f"{', '.join(bare[:8])}{' ...' if len(bare) > 8 else ''}", "frames", bare[0],
                                   hint="Assign > Frame > Auto Hinges says why each has none"))
        return _located(m, issues)

    def validate_model(self, quiet_if_clean: bool = False):
        issues = self.model_check_issues()
        for i in issues:
            self.logger.log(f"{i.severity.upper()} {i.message}")
        errors = sum(i.severity == "error" for i in issues)
        warnings = sum(i.severity == "warning" for i in issues)
        if issues:
            self._set_issues(issues)
            self.show_analysis_issues(title=f"Check model: {errors} error(s), {warnings} warning(s), "
                                            f"{len(issues) - errors - warnings} note(s)")
        else:
            self._set_issues([])  # (an earlier list no longer stands)
            dlg = getattr(self, "_issues_dlg", None)
            if dlg is not None:  # its window goes too (nothing left to locate or export)
                retire(dlg)
                self._issues_dlg = None
            self.logger.log("Check Model: no problems found")
            self.statusBar().showMessage("Check Model: no problems found", 5000)
        return issues

    def _accept_import_issues(self) -> bool:
        """What the import left out is shown before the first analysis: the user goes on
        without it (the list is cleared - one undo step) or stops and corrects the file."""
        lost = list(getattr(self.doc.model, "import_issues", None) or [])
        if not lost:
            return True
        B = QtWidgets.QMessageBox
        box = B(B.Warning, "Import", f"{len(lost)} item(s) of the imported file are not in the model.",
                B.NoButton, self)
        box.setInformativeText("\n".join(lost[:6]) + (f"\n... and {len(lost) - 6} more" if len(lost) > 6 else "")
                               + "\n\nThe results will be without them.")
        box.setDetailedText("\n".join(lost))
        go = box.addButton("Analyse Without Them", B.AcceptRole)
        box.addButton(B.Cancel)
        box.setDefaultButton(B.Cancel)
        box.exec()
        if box.clickedButton() is not go:
            return False
        self.doc.edit(lambda m: m.accept_import_issues())
        self.logger.log(f"Import: {len(lost)} item(s) not in the model accepted: " + "; ".join(lost[:20]))
        return True

    def run_analysis(self):
        if self._worker is not None and self._worker.isRunning():
            return
        if not self._accept_import_issues():
            return
        issues = self.model_check_issues()
        if any(i.severity == "error" for i in issues):
            self.validate_model()
            return
        warnings = [i for i in issues if i.severity == "warning"]
        if warnings:
            B = QtWidgets.QMessageBox
            text = "\n".join(f"- {i.message}" for i in warnings[:8]) + \
                (f"\n... and {len(warnings) - 8} more" if len(warnings) > 8 else "")
            ans = B.question(self, "Check Model", f"Check Model found {len(warnings)} warning(s):\n\n{text}\n\n"
                             "Run the analysis anyway?  (No shows the list.)", B.Yes | B.No, B.No)
            if ans != B.Yes:
                self._set_issues(issues)
                self.show_analysis_issues(title=f"Check model: {len(warnings)} warning(s)")
                return
        self.statusBar().showMessage("Running analysis...")
        self.logger.log("Running analysis...")
        from .analysis_ui import AnalysisProgressDialog
        retire(getattr(self, "_progress_dlg", None))
        dlg = self._progress_dlg = AnalysisProgressDialog(self)
        dlg.show_issues.connect(self.show_analysis_issues)
        self._set_issues([])
        self.doc.busy = True  # no edits while the analysis runs (the dialog is modal too)
        self._sync_results_state()
        self._worker = AnalysisWorker(self.doc.model)
        self._worker.progress.connect(self._analysis_progress)
        self._worker.finished_ok.connect(self._analysis_done)
        self._worker.failed.connect(self._analysis_failed)
        self._worker.cancelled.connect(self._analysis_cancelled)
        dlg.cancel_requested.connect(self._worker.cancel)
        dlg.show()
        self._worker.start()

    def _analysis_cancelled(self):
        self._sync_fine_mesh()
        self.doc.busy = False
        self.logger.log("Analysis cancelled")
        self.statusBar().showMessage("Analysis cancelled - the model is unchanged", 8000)
        dlg = getattr(self, "_progress_dlg", None)
        if dlg is not None:
            dlg.finish(False, "Analysis cancelled", 0, cancelled=True)

    FINE_MESH_TEXT = (
        "<b>Check Mesh and Use fine mesh</b><br><br>"
        "<b>Default (box not ticked):</b> floors and walls are meshed once with the automatic element size "
        "<b>h</b>, from the geometry of each slab / wall: at least 8 elements across it and 6 between "
        "neighbouring columns, 0.1 to 1.0 m, rounded down to 1, 0.5, 0.25 ... m - quick.<br><br>"
        "<b>Check Mesh</b> (Analyze menu / toolbar) looks for the mesh at which the results stop "
        "changing (h-convergence): it solves the linear static load cases on meshes of size 4h, 2h and h, "
        "and estimates from how the largest slab / wall deflection changes how far the result at h still "
        "is from the converged value.  While the estimate is above the allowed error (2 % by default, "
        "Analyze &gt; Analysis Model Defaults) the size is halved - h/2, then h/4 (each step about four "
        "times the elements), at most 12,000 shell elements.  The size found is kept with the model.<br><br>"
        "<b>Use fine mesh</b> (can be ticked after Check Mesh): every analysis then uses that size.  "
        "It is never coarser than the default h.  The check is run on the geometry of that moment: after "
        "changing slabs, walls, frames or supports run Check Mesh again (the analysis warns).<br><br>"
        "Slab results near columns and point loads converge slowly, so the fine mesh matters most for "
        "punching, deflections and slab reinforcement.")

    def explain_fine_mesh(self, *_):
        o = self.doc.model.options
        from ..api import mesh_signature
        if o.fine_mesh_factor:
            cur = o.fine_mesh_report or f"element size h x {o.fine_mesh_factor:g}"
            if o.fine_mesh_signature and o.fine_mesh_signature != mesh_signature(self.doc.model):
                cur += "<br><b style='color:#b26a00'>The model has changed since this check - run Check Mesh " \
                       "again.</b>"
            if o.fine_mesh_status == "not_reached":
                cur += "<br><b style='color:#b26a00'>The allowed error was not reached.</b>"
        elif o.fine_mesh_status in ("failed", "not_applicable") and o.fine_mesh_report:
            cur = o.fine_mesh_report + " (Use fine mesh is off.)"
        else:
            cur = "Not checked yet: run Check Mesh first (Use fine mesh is off until then)."
        QtWidgets.QMessageBox.information(self, "Fine mesh", self.FINE_MESH_TEXT + "<br><br><b>This model:</b> " + cur)

    def set_fine_mesh(self, on: bool):
        """An analysis setting, not a change of the structure: kept with the model, no unlock."""
        o = self.doc.model.options
        on = bool(on) and bool(o.fine_mesh_factor)
        if bool(o.use_fine_mesh) != on:
            o.use_fine_mesh = on
            self.doc.changed_outside()  # (unsaved, also after an edit and its undo)
            self.statusBar().showMessage(
                f"Use fine mesh: the next analysis uses element size h x {o.fine_mesh_factor:g}" if on
                else "Fine mesh off: the automatic mesh h is used", 6000)
        self._sync_fine_mesh()

    def _sync_fine_mesh(self):
        o = self.doc.model.options
        have = bool(o.fine_mesh_factor)
        tip = ("Analyse with the fine mesh found by Check Mesh (" + (o.fine_mesh_report or "") + ")" if have
               else "Run Check Mesh first - it finds the fine mesh this option uses")
        a = getattr(self, "act_use_fine", None)
        if a is not None:  # Analyze > Use Fine Mesh (0.25 m): the size found, in the model's units
            from .mesh_dialog import fine_mesh_size_text
            size = fine_mesh_size_text(self.doc.model)
            a.setText(f"Use Fine Mesh ({size})" if size else "Use Fine Mesh")
        dlg = getattr(self, "_mesh_dialog", None)
        if dlg is not None:
            try:
                dlg.refresh()
            except RuntimeError:
                self._mesh_dialog = None
        for w in (getattr(self, "fine_mesh_box", None), getattr(self, "act_use_fine", None)):
            if w is None:
                continue
            w.blockSignals(True)
            w.setEnabled(have)
            w.setChecked(have and bool(o.use_fine_mesh))
            w.setToolTip(tip)
            w.blockSignals(False)

    def check_mesh(self, *_):
        """Analyze > Check Mesh: find the fine mesh once (in the background, with progress)."""
        if self._worker is not None and self._worker.isRunning():
            return
        errors = self.doc.model.validate()
        if errors:
            self.validate_model()
            return
        from .analysis_ui import AnalysisProgressDialog
        retire(getattr(self, "_progress_dlg", None))
        dlg = self._progress_dlg = AnalysisProgressDialog(self)
        dlg.setWindowTitle("Check Mesh")
        self.doc.busy = True
        self._worker = AnalysisWorker(self.doc.model, mode="check_mesh")
        self._worker.progress.connect(self._analysis_progress)
        self._worker.finished_ok.connect(self._mesh_checked)
        self._worker.failed.connect(self._analysis_failed)
        self._worker.cancelled.connect(self._analysis_cancelled)
        dlg.cancel_requested.connect(self._worker.cancel)
        dlg.show()
        self._worker.start()

    def _mesh_checked(self, info):
        self.doc.busy = False
        o = self.doc.model.options
        status = info.get("status") or ("converged" if info.get("converged") else "not_reached")
        found = status in ("converged", "not_reached") and info.get("factor")
        if found:
            o.fine_mesh_factor = float(info["factor"])
            o.fine_mesh_signature = info.get("signature", "")
            o.fine_mesh_size_min = info.get("size_min")
            o.fine_mesh_size_max = info.get("size_max")
        else:  # (no fine mesh found: one found before is not kept as if this check had passed)
            o.fine_mesh_factor = None
            o.fine_mesh_signature = ""
            o.fine_mesh_size_min = o.fine_mesh_size_max = None
            o.use_fine_mesh = False
        o.fine_mesh_report = info["text"]
        o.fine_mesh_status = status
        self.doc.changed_outside()
        self.logger.log(("Check Mesh: " if found else "") + info["text"])
        self._sync_fine_mesh()
        dlg = getattr(self, "_progress_dlg", None)
        if dlg is not None:
            if status == "converged":
                dlg.finish(True, info["text"] + " - tick Use fine mesh to analyse with it")
                dlg.setWindowTitle("Check Mesh - Finished")
            elif status == "not_reached":
                dlg.finish(False, info["text"] + ". The finest mesh tried is kept: Use fine mesh analyses with it, "
                                                 "or set a smaller mesh size.")
                dlg.percent.setText("Not reached")
                dlg.setWindowTitle("Check Mesh - Allowed error not reached")
            else:
                dlg.finish(False, info["text"])
                dlg.percent.setText("Not applicable" if status == "not_applicable" else "Failed")
                dlg.setWindowTitle("Check Mesh - Not applicable" if status == "not_applicable"
                                   else "Check Mesh - Failed")
        self.statusBar().showMessage("Check Mesh finished: " + info["text"], 12000)

    def _ask_unlock(self) -> bool:
        """ETABS: the analysed model is locked; changing it deletes the results."""
        r = QtWidgets.QMessageBox.question(
            self, "Model is locked",
            "The model is locked because it has analysis results.\n\n"
            "Unlock it to make this change? The analysis results will be deleted.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        return r == QtWidgets.QMessageBox.Yes

    def toggle_lock(self, *_):
        """Analyze > Lock / Unlock Model."""
        if self.doc.locked:
            if self._ask_unlock():
                self.doc.unlock()
        else:
            self.doc.lock()
        self._sync_lock()

    def _sync_results_state(self):
        lbl = getattr(self, "results_label", None)
        if lbl is None:
            return
        code, text = self.doc.results_status(self.case_box.currentText() or None)
        lbl.setText(text)
        lbl.setProperty("state", code)
        lbl.setStyleSheet("color: #c0392b; font-weight: 600" if code in ("changed", "partial", "stopped") else "")
        said = ""
        if code.startswith("stopped"):
            from .partial_note import long_words, partial_cases
            said = "\n".join(long_words(c, self.doc.model) for c in partial_cases(self.doc.results)[:12]) + \
                "\nMore: Display > Nonlinear Case Summary"
        lbl.setToolTip({"changed": "The model changed after the analysis: its results were dropped. Run the "
                                   "analysis again.",
                        "partial": "Some load cases of the model have no results.",
                        "stopped": said, "stopped_other": said,
                        "current": "The results are of the model as it is now.",
                        "none": "The model has not been analysed.", "running": ""}.get(code, ""))

    def _sync_lock(self):
        self._sync_results_state()
        act = getattr(self, "act_lock", None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(self.doc.locked)
            act.setIcon(icon("lock" if self.doc.locked else "unlock"))
            act.setProperty("icon_name", "lock" if self.doc.locked else "unlock")
            act.setText("Unlock Model" if self.doc.locked else "Lock Model")
            act.blockSignals(False)
        lbl = getattr(self, "lock_label", None)
        if lbl is not None:
            lbl.setVisible(self.doc.locked)

    def _analysis_progress(self, pct: float, message: str):
        dlg = getattr(self, "_progress_dlg", None)
        if dlg is not None:
            dlg.set_progress(pct, message)
        self.statusBar().showMessage(f"Analysis {pct:.0f} % - {message}")

    def _lost_at(self, history: dict) -> str:
        """Where a push lost its strength, as shown: its displacement (or rotation), else its step."""
        gone = history["no_strength"]
        if (history.get("asked") or {}).get("control") != "displacement" or gone.get("control") is None:
            return f"step {gone['step']}"
        if not str(history.get("control_dof") or "UX").upper().startswith("U"):
            return f"{gone['control']:.4g} rad"
        from ..display_units import DisplayUnits
        du = DisplayUnits.of(self.doc.model)
        return f"{gone['control'] * du.si_factor('displacement'):.4g} {du.label('displacement')}"

    def _analysis_done(self, results):
        self.doc.busy = False
        self.doc.set_results(results)  # ... and locks the model (ETABS)
        s = results.am.summary()
        self.logger.log(f"Analysis complete: {s['nodes']} nodes, {s['frame_elements']} frame elements, "
                        f"{s['shell_elements']} shell elements, {len(results.cases)} cases")
        issues = list(getattr(results, "issues", []))
        self._set_issues(issues)
        for i in issues:
            self.logger.log(i.text())
        problems = [i for i in issues if i.severity in ("error", "warning")]
        # (23 Dec 2026, Codex P1-02) a nonlinear case that came to its end before its target is not a finished one
        stopped = [n for n, c in results.cases.items() if isinstance(c.history, dict) and c.history.get("failed")]
        from .partial_note import long_words, short_words
        for n in stopped:
            self.logger.log(f"Case {long_words(results.completion(n), self.doc.model)} (Display > Nonlinear Case Summary)")
        # (24 Dec 2026, Codex B6) nor is one that came to it with nothing left to carry the load
        collapsed = [(n, self._lost_at(c.history)) for n, c in results.cases.items()
                     if n not in stopped and isinstance(c.history, dict) and c.history.get("no_strength")]
        dlg = getattr(self, "_progress_dlg", None)
        if dlg is not None:
            for i in problems:
                dlg.add_log(i.text())
            dlg.finish(True, f"Analysis {'ended' if stopped else 'complete'}: {s['nodes']} nodes, {s['shell_elements']} shells, "
                             f"{len(results.cases)} cases", len(problems), stopped=stopped, collapsed=collapsed)
        self.statusBar().showMessage(
            (f"Stopped early: {', '.join(short_words(results.completion(n)) for n in stopped[:4])}" if stopped else
             f"Collapsed on the way: {', '.join(n for n, _at in collapsed[:4])}" if collapsed else "Analysis complete") + (f" - {len(problems)} warning(s): see Analyze > Last Analysis Problems"
                                   if problems else " - press Tables (Ctrl+T) for the result tables"), 10000)
        if problems:
            self.show_analysis_issues()
        if self.case_box.count() and not self.case_box.currentText():
            self.case_box.setCurrentIndex(0)

    def _analysis_failed(self, message: str, issues=None):
        self.doc.busy = False
        self._sync_fine_mesh()  # (an open Floor Auto Mesh dialog: its Find button back)
        self.logger.log(f"Analysis failed: {message}")
        issues = list(issues or [])
        self._set_issues(issues)
        for i in issues:
            self.logger.log(i.text())
        self.statusBar().showMessage("Analysis failed - see the problems list", 8000)
        dlg = getattr(self, "_progress_dlg", None)
        if dlg is not None:
            for i in issues:
                dlg.add_log(i.text())
            dlg.finish(False, "Analysis failed: " + (issues[0].message if issues else message), len(issues))
        if issues:
            self.show_analysis_issues(title="Analysis failed")
        else:
            QtWidgets.QMessageBox.critical(self, "Analysis failed", message)

    def _set_issues(self, issues):
        """The problems of a check / analysis, kept with the project they belong to."""
        self._last_issues = list(issues)
        try:  # the model the list was made from (a list shown later for an edited model says so)
            self._issues_made_from = self.doc.model.to_json()
        except Exception:
            self._issues_made_from = None
        self._issues_serial = getattr(self.doc, "project_serial", 0)

    def _current_issues(self):
        """The last problems if they are this project's (another file opened since: none)."""
        serial = getattr(self.doc, "project_serial", 0)
        if getattr(self, "_issues_serial", serial) != serial:
            self._last_issues = []
            dlg = getattr(self, "_issues_dlg", None)
            if dlg is not None:
                retire(dlg)
                self._issues_dlg = None
        return getattr(self, "_last_issues", [])

    def show_analysis_issues(self, title: str = "Analysis problems"):
        """The problems of the last analysis; double-click locates the object."""
        from .analysis_ui import IssuesDialog
        issues = self._current_issues()
        if not issues:
            self.statusBar().showMessage("No problems from the last analysis", 5000)
            return
        retire(getattr(self, "_issues_dlg", None))
        self._issues_dlg = IssuesDialog(issues, self._locate_issue, self, title,
                                        model_path=self.doc.path, model_name=self.doc.model.info.name)
        self._issues_dlg.on_refresh = self.validate_model
        self._issues_model = getattr(self, "_issues_made_from", None)  # (what the list was made from)
        try:
            now = self.doc.model.to_json()
        except Exception:
            now = None
        if self._issues_model is None or now != self._issues_model:
            self._issues_dlg.mark_stale()  # (opened again after an edit: out of date from the start)
        self._issues_dlg.show()
