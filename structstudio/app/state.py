"""State shared by all model windows: active tool, selection, snapping and
results display options (ETABS keeps these per session, not per window)."""
from __future__ import annotations

import copy
from typing import List, Optional, Set, Tuple

from PySide6 import QtCore

from ..model import ModelError
from .document import Document
from .tools import TOOLS, DrawSettings, SelectTool, Tool, delete_objects, select_by_type
from . import modify as _modify  # noqa: F401  (registers Move / Copy / Rotate / Mirror / Trim ... tools)
from . import reshape as _reshape  # noqa: F401  (registers Reshape)
from . import grid_tools as _grid_tools  # noqa: F401  (registers Draw / Offset Grid Line)
from . import strip_tools as _strip_tools  # noqa: F401  (registers Draw Design Strips)


class ViewState(QtCore.QObject):
    selection_changed = QtCore.Signal()
    display_changed = QtCore.Signal()
    tool_changed = QtCore.Signal(str)
    nav_changed = QtCore.Signal(str)  # "" | "rotate" | "pan" | "zoom_window"
    status = QtCore.Signal(str)
    error = QtCore.Signal(str)
    cursor_moved = QtCore.Signal(str)
    snap_options_changed = QtCore.Signal()
    # (source model window, tool Preview | None): the drawing preview, shared by the windows
    preview_shown = QtCore.Signal(object, object)
    hint_changed = QtCore.Signal(str)  # what to do next (status bar, bottom left)
    grid_mode_changed = QtCore.Signal(bool)  # Edit > Edit Grids on Screen on / off
    grid_selection_changed = QtCore.Signal()

    def __init__(self, doc: Document, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.settings = DrawSettings()
        self.tool: Tool = SelectTool(doc, self.settings)
        # snapping (ETABS Snap Options / CAD object snaps), shared by every window
        from .snap import SnapOptions
        self.snap = SnapOptions()
        self.snap_override: Optional[str] = None  # one-shot snap (Shift / Ctrl + right-click menu)
        # display
        self.show_labels = False
        self.extruded = False  # line view by default; extrusion is a display option
        self.nav_mode: Optional[str] = None  # toolbar navigation mode for left drag
        self.display_case: Optional[str] = None
        self.display_mode: Optional[int] = None
        self.display_diagram: Optional[str] = None
        # (23 Dec 2026, Codex P1-02) the hinges' colours ("state" / "performance") and a pushover's step (0-based; None: the
        # last) belong to what a window shows, as its case does: changing them alone redraws it, and it alone
        self.display_hinges: str = "performance"
        self.display_step: Optional[int] = None
        self.display_pick: Optional[tuple] = None  # (frame, hinge) picked in Hinge Results: marked
        self.deformed = False
        self.display_frame_color: Optional[str] = None  # colour members by P..M3 / Stress ratio
        self.show_mesh = False  # Display > Show Analysis Mesh
        self.show_reactions = False
        self.load_pattern: Optional[str] = None
        # Load > Show Loads: several patterns, a load case or a combination - {pattern: factor}
        # (None: the one pattern of load_pattern); load_title names it ("Live + SDL", "COMB1")
        self.load_factors: Optional[dict] = None
        self.load_title: str = ""
        # which loads the Loads display shows: joint / frame / area / panel, or "applied"
        # (panel loads as the line loads they put on the members)
        self.load_kinds: Set[str] = {"joint", "frame", "area", "panel"}
        self.panels: Set[str] = set()  # selected load panels
        self.strips: Set[str] = set()  # selected design strips
        self.clipboard = None  # Edit > Copy (commands.Clipboard); Ctrl+V pastes it at the cursor
        self.paste_conflict = None  # Paste: "existing" | "rename" for definitions that clash (asked)
        # selection (shared by every window)
        self.frames: Set[str] = set()
        self.areas: Set[str] = set()
        self.points: Set[str] = set()
        self._previous: Tuple[Set[str], Set[str], Set[str]] = (set(), set(), set())
        # Grid Mode: the plan windows edit the grid lines only (the model faded, not picked)
        self.grid_mode = False
        self.grid_sel: Set[Tuple[str, str]] = set()  # selected grid lines (system, name)
        self._session_units = doc.model.units  # the units the session's values are in
        doc.on_change(self._on_doc_change)
        doc.keep_with(self._keep)
        self.selection_changed.connect(self.update_hint)

    # ----------------------------------------------------------- snapping
    # the three classic toggles stay available as properties (toolbar / tests)
    @property
    def snap_grid(self) -> bool:
        return self.snap.grid

    @snap_grid.setter
    def snap_grid(self, on: bool):
        self.snap.grid = bool(on)
        self.snap_options_changed.emit()

    @property
    def snap_points(self) -> bool:
        return self.snap.joints

    @snap_points.setter
    def snap_points(self, on: bool):
        self.snap.joints = bool(on)
        self.snap_options_changed.emit()

    @property
    def snap_midpoints(self) -> bool:
        return self.snap.ends_midpoints

    @snap_midpoints.setter
    def snap_midpoints(self, on: bool):
        self.snap.ends_midpoints = bool(on)
        self.snap_options_changed.emit()

    def set_snap_options(self, options):
        self.snap = options
        self.snap_options_changed.emit()

    # ----------------------------------------------------------- document
    def _keep(self):
        """What is picked, for when a file that was to take this model's place cannot (Document._taking_over)."""
        was = {k: copy.copy(getattr(self, k)) for k in ("frames", "areas", "points", "panels", "strips", "grid_sel", "_previous")}

        def back():
            self.__dict__.update(was)
            self.selection_changed.emit()
            self.grid_selection_changed.emit()
        return back

    def _on_doc_change(self, what: str):
        if what == "replaced":
            # New / Open / Import: a half-drawn object, picks or a previous selection of
            # the old document must not reach the new one (function audit FA03)
            self.tool.doc = self.doc
            self.tool.cancel()
            self.frames, self.areas, self.points, self.panels = set(), set(), set(), set()
            self.strips = set()
            self._previous = (set(), set(), set())
            self._follow_units()  # (a model in other units: its snap steps, offsets, load values)
            self.selection_changed.emit()
            self.update_hint()
            return
        if what in ("units", "model"):
            # the first listener: convert before any window redraws or re-plans the tool
            self._follow_units()
        if what == "replaced" or what == "model":
            keys = {((g.system or "G1"), g.name) for g in self.doc.model.grid_lines}
            if self.grid_sel - keys:
                self.grid_sel &= keys
                self.grid_selection_changed.emit()
        if what == "model":
            m = self.doc.model
            self.frames &= set(m.frames)
            self.areas &= set(m.areas)
            self.points &= set(m.points)
            self.panels &= set(getattr(m, "panel_loads", {}))
            self.strips &= set(getattr(m, "design_strips", {}))
            # the tool may hold a stale model reference after undo/open
            self.tool.doc = self.doc
        if what == "design":
            gone = self.strips - set(getattr(self.doc.model, "design_strips", {}))
            if gone:
                self.strips -= gone
                self.selection_changed.emit()

    # -------------------------------------------------------------- tools
    NAV_PROMPTS = {
        "rotate": "Rotate 3D View: drag with the left button (Esc to stop)",
        "pan": "Pan: drag with the left button (Esc to stop)",
        "zoom_window": "Zoom Window: drag a rectangle around the region to enlarge",
    }

    def set_nav_mode(self, mode: Optional[str]):
        """Left-drag navigation mode from the toolbar (ETABS Rotate 3D View / Pan /
        Zoom Window); ``None`` returns the left button to the current tool."""
        self.nav_mode = mode or None
        self.nav_changed.emit(self.nav_mode or "")
        self.status.emit(self.NAV_PROMPTS.get(self.nav_mode, self.tool.prompt))

    # ---------------------------------------------------------- grid mode
    def set_grid_mode(self, on: bool):
        """Edit Grids on Screen: the grid tools (select, draw, offset, move, copy) in the
        plan windows; the model is shown faded and is not picked or changed."""
        on = bool(on)
        if on == self.grid_mode:
            return
        from .grid_tools import GRID_MODE_TOOLS  # noqa: F401
        self.grid_mode = on
        self.grid_sel = set()
        if on:
            self.clear_selection()
        self.set_tool("grid_select" if on else "select")
        self.grid_mode_changed.emit(on)
        self.grid_selection_changed.emit()
        self.status.emit("Grid Mode: edit the grid lines in a plan window - Esc or Done to leave" if on
                         else "Grid Mode ended")

    def set_grid_selection(self, keys):
        self.grid_sel = set(keys)
        self.grid_selection_changed.emit()
        self.update_hint()

    def toggle_grid(self, key, add: bool = False):
        if add and key in self.grid_sel:
            self.grid_sel.discard(key)
        elif add:
            self.grid_sel.add(key)
        else:
            self.grid_sel = {key}
        self.grid_selection_changed.emit()
        self.update_hint()

    def delete_grid_selection(self) -> int:
        from .grid_tools import _sys
        keys = set(self.grid_sel)
        if not keys:
            return 0

        def mutate(model):
            model.grid_lines = [g for g in model.grid_lines if (_sys(g), g.name) not in keys
                                or g.direction not in ("X", "Y", "R", "T", "General")]
        self.doc.edit(mutate)
        self.set_grid_selection(())
        self.status.emit(f"Deleted {len(keys)} grid line(s)")
        return len(keys)

    def set_tool(self, name: str):
        if getattr(self.doc, "reference_lock", None):
            from .ref_tools import LOCKED_TOOLS
            if name not in LOCKED_TOOLS:  # (Adjust Reference open: the model is locked)
                if name not in ("select", "select_line"):
                    self.status.emit("The model is locked while Adjust Reference is open - close it to edit the model")
                name = "ref_adjust"
        if self.grid_mode:
            from .grid_tools import GRID_MODE_TOOLS
            if name not in GRID_MODE_TOOLS:  # a model command: Grid Mode ends first
                self.grid_mode = False
                self.grid_sel = set()
                self.grid_mode_changed.emit(False)
                self.grid_selection_changed.emit()
        cls = TOOLS.get(name, SelectTool)
        self.start_tool(lambda: cls(self.doc, self.settings), getattr(cls, "name", name))

    def start_tool(self, make, name: Optional[str] = None):
        """Make the current tool ``make()`` (a tool built elsewhere, e.g. an Assign form
        command of the main window)."""
        if self.nav_mode:
            self.set_nav_mode(None)
        old = self.tool
        if not callable(make):
            tool = make
            make = lambda: tool  # noqa: E731
        new = make()
        self._swap_tool_settings(old.name, name or new.name)
        self.tool = new
        hook = getattr(old, "deactivate", None)
        if callable(hook) and old is not new:
            hook()  # (e.g. the template placement goes back to its form when cancelled)
        self.tool.set_plane(old.plane)
        picks = getattr(self.tool, "picks", ())
        if picks:  # load commands: the selection of their kind is what they act on
            self.keep_only(*picks)
        self.tool.activate(self)
        self.tool_changed.emit(self.tool.name)
        self.update_hint()

    def _swap_tool_settings(self, old: str, new: str):
        """Offsets, drawing control and the like belong to one tool: the values set in the
        Draw Joints form stay with Draw Joints, a beam starts from its own (0 / None) and
        finds its own values again when the beam tool comes back."""
        from .tools import TOOL_LOCAL_SETTINGS, DrawSettings
        store = self.__dict__.setdefault("_tool_settings", {})
        if old == new:
            return
        store[old] = {k: getattr(self.settings, k) for k in TOOL_LOCAL_SETTINGS}
        defaults = DrawSettings()
        mine = store.get(new, {})
        for k in TOOL_LOCAL_SETTINGS:
            setattr(self.settings, k, mine.get(k, getattr(defaults, k)))

    def _follow_units(self):
        u = self.doc.model.units
        if u != self._session_units:
            old, self._session_units = self._session_units, u
            self.convert_units(old, u)

    def convert_units(self, old, new):
        """The model's units changed (Display Units, undo of it, a model in other units):
        every length / force kept by the session follows, so nothing changes size -
        the form of the active tool, the values each other tool keeps for itself, the
        snap steps and the points of a command in progress (function audit FA01 /
        FA02)."""
        def r(q):
            return old.factor(q) / new.factor(q)
        k = r("length")

        def scale(values: dict):
            for key in ("offset_x", "offset_y", "offset_z", "fixed_length", "offset_distance", "arc_radius",
                        "strip_width_left", "strip_width_right"):
                if key in values and isinstance(values[key], (int, float)):
                    values[key] = values[key] * k
        s = self.settings
        cur = {key: getattr(s, key) for key in ("offset_x", "offset_y", "offset_z", "fixed_length",
                                                 "offset_distance", "arc_radius", "strip_width_left",
                                                 "strip_width_right") if hasattr(s, key)}
        scale(cur)
        for key, v in cur.items():
            setattr(s, key, v)
        for key in ("load_fx", "load_fy", "load_fz"):
            setattr(s, key, getattr(s, key) * r("force"))
        for key in ("load_mx", "load_my", "load_mz"):
            setattr(s, key, getattr(s, key) * r("moment"))
        tool_name = getattr(self.tool, "name", "")
        q = ("force_per_area" if tool_name == "area_load" else "force" if s.frame_load_kind == "Point"
             else "force_per_length")
        s.load_value *= r(q)
        s.load_value_b *= r(q)
        for values in self.__dict__.get("_tool_settings", {}).values():
            scale(values)  # the other tools' own offsets / fixed length
        snap = getattr(self, "snap", None)
        if snap is not None:
            snap.fine_spacing *= k
            snap.length_steps = [v * k for v in snap.length_steps]
        clip = getattr(self, "clipboard", None)
        if clip is not None and hasattr(clip, "in_units") and getattr(clip, "units", None) is not None:
            self.clipboard = clip.in_units(new)
        t = self.tool
        if hasattr(t, "base") and hasattr(t, "_base"):  # Paste in progress: its base point
            t.base = t._base(self.clipboard)
            t.points = [tuple(t.base)] if t.base is not None else []
        elif getattr(t, "points", None):
            t.points = [tuple(c * k for c in p) for p in t.points]
        if getattr(t, "_raw_last", None) is not None:
            t._raw_last = tuple(c * k for c in t._raw_last)
        pl = getattr(t, "plane", None)
        if pl is not None and getattr(pl, "kind", "3d") != "3d":
            import dataclasses as _dc
            try:
                t.plane = _dc.replace(pl, value=pl.value * k)
            except TypeError:
                pass
        self.update_hint()

    def update_hint(self, *_):
        try:
            text = self.tool.hint(self)
        except Exception:  # guidance must never break the app
            text = self.tool.prompt
        self.hint_changed.emit(text)

    def keep_only(self, *kinds: str):
        """Drop every selected object that is not of ``kinds`` (point | frame | area)."""
        keep = {{"point": "points", "frame": "frames", "area": "areas", "panel": "panels", "strip": "strips"}[k]
                for k in kinds}
        changed = False
        for attr in ("points", "frames", "areas", "panels", "strips"):
            if attr not in keep and getattr(self, attr):
                setattr(self, attr, set())
                changed = True
        if changed:
            self.selection_changed.emit()

    def apply_load_tool(self, again: bool = False) -> int:
        """Enter / right-click / Apply with a load command: apply the form to the
        picked objects (one undo step), then clear the picks.  ``again`` (the Apply
        button of an Assign form): with nothing picked, the objects of the last Apply
        get the form again - changed a tick, Apply once more."""
        tool = self.tool
        if not getattr(tool, "picks", None):
            return 0
        names = tool.picked(self)
        if not names and again:
            names = self.last_applied_set()
        if not names:
            self.status.emit(f"{tool.title}: pick {tool.plural()} first (click or drag a window)")
            return 0
        try:
            msg = tool.apply_many(names)
        except Exception as exc:
            self.report(exc)
            return 0
        tool.editing = False
        if getattr(tool, "spec", None) is not None:
            tool.last_set = list(names)
        self.clear_selection()
        self.status.emit(f"{msg} - pick more, or Apply again to the same {tool.plural(len(names))}, or Esc"
                         if getattr(tool, "spec", None) is not None else f"{msg} - pick more, or Esc")
        self.update_hint()
        return len(names)

    def last_applied_set(self) -> list:
        """The objects the Assign form was last applied to (those still in the model)."""
        tool = self.tool
        m = self.doc.model
        tables = (m.points, m.frames, m.areas, getattr(m, "panel_loads", {}))
        return [n for n in getattr(tool, "last_set", None) or [] if any(n in t for t in tables)]

    def finish_load_tool(self) -> int:
        """Enter / OK with a pick command: apply it to the picked objects and end the
        command (Apply in the box applies and stays for the next set)."""
        spec = getattr(self.tool, "spec", None)
        if spec is not None and spec.on_ok is not None:
            names = self.tool.picked(self)
            if not names:
                self.status.emit(f"{self.tool.title}: pick {self.tool.plural()} first")
                return 0
            try:
                spec.on_ok(list(names))
            except Exception as exc:
                self.report(exc)
                return 0
            return len(names)
        n = self.apply_load_tool()
        if n:
            self.set_tool("select")
        return n

    def cancel_tool(self):
        if self.grid_mode and not self.nav_mode:
            if self.tool.points or (self.tool.name == "grid_move" or self.tool.name == "grid_copy") \
                    and getattr(self.tool, "_adding", False) and self.grid_sel:
                self.tool.cancel()
            elif self.tool.name != "grid_select":
                self.set_tool("grid_select")
            elif self.grid_sel:
                self.set_grid_selection(())
            else:
                self.set_grid_mode(False)
            self.update_hint()
            return
        if self.nav_mode:
            self.set_nav_mode(None)
        elif self.tool.name == "paste":
            self.set_tool("select")  # Esc before the click: nothing is pasted (the preview goes)
        elif self.tool.points:
            self.tool.cancel()  # first Esc ends the current chain
        elif getattr(self.tool, "picks", None) and self.count:
            self.clear_selection()  # load command: first Esc drops the picks
            self.tool.editing = False
        elif self.tool.name != "select":
            self.set_tool("select")
        elif self.count:
            self.clear_selection()  # select tool: Esc drops the selection

    # ---------------------------------------------------------- selection
    @property
    def selection(self) -> Set[str]:  # frames (backwards compatible name)
        return self.frames

    @property
    def count(self) -> int:
        return len(self.frames) + len(self.areas) + len(self.points) + len(self.panels) + len(self.strips)

    def set_selection(self, frames=(), areas=(), points=(), add: bool = False):
        before = (set(self.frames), set(self.areas), set(self.points), set(self.panels), set(self.strips))
        if self.count:
            self._previous = before[:3]
        if add:
            self.frames |= set(frames)
            self.areas |= set(areas)
            self.points |= set(points)
        else:
            self.frames, self.areas, self.points = set(frames), set(areas), set(points)
            self.panels = set()
            self.strips = set()
        if (self.frames, self.areas, self.points, self.panels, self.strips) != before:  # no signal for the same selection
            self.selection_changed.emit()

    def add_strips(self, names, add: bool = True):
        """Design strips into the selection (a window selection / Select by name)."""
        names = set(names) & set(getattr(self.doc.model, "design_strips", {}))
        new = (self.strips | names) if add else names
        if new != self.strips:
            self.strips = new
            self.selection_changed.emit()

    def toggle(self, kind: str, name: str, add: bool):
        target = {"frame": self.frames, "area": self.areas, "point": self.points, "panel": self.panels,
                  "strip": self.strips}[kind]
        if not add:
            if kind in ("panel", "strip"):
                self.set_selection()
                setattr(self, kind + "s", {name})
                self.selection_changed.emit()
                return
            self.set_selection(**{kind + "s": [name]})
            return
        if name in target:
            target.discard(name)
        else:
            target.add(name)
        self.selection_changed.emit()

    def deselect(self, frames=(), areas=(), points=()):
        """Select > Deselect: remove objects from the selection."""
        self.set_selection(self.frames - set(frames), self.areas - set(areas), self.points - set(points))

    def clear_selection(self):
        self.set_selection()

    def select_all(self, visible=None):
        m = self.doc.model
        vis = visible or (lambda o: True)
        self.set_selection([f.name for f in m.frames.values() if vis(f)],
                           [a.name for a in m.areas.values() if vis(a)],
                           list(m.points) if visible is None else
                           [p for f in m.frames.values() if vis(f) for p in (f.point_i, f.point_j)])

    def invert_selection(self):
        m = self.doc.model
        self.set_selection(set(m.frames) - self.frames, set(m.areas) - self.areas, set(m.points) - self.points)

    def previous_selection(self):
        f, a, p = self._previous
        m = self.doc.model
        self.set_selection(f & set(m.frames), a & set(m.areas), p & set(m.points))

    def select_type(self, kind: str, add: bool = False):
        f, a, p = select_by_type(self.doc.model, kind)
        self.set_selection(f, a, p, add=add)

    def delete_selected(self) -> int:
        if self.grid_mode:  # Grid Mode: Delete removes the selected grid lines
            return self.delete_grid_selection()
        if not self.count:
            self.status.emit("Nothing selected - select the objects to delete")
            return 0
        # objects the active window hides (made invisible, cut away ...): deleted only when asked
        hidden_of = getattr(self, "hidden_of_active", None)
        if hidden_of is not None:
            try:
                hf, ha, hp = hidden_of()
            except Exception:
                hf = ha = hp = set()
            hid = (self.frames & hf, self.areas & ha, self.points & hp)
            n_hid = sum(len(x) for x in hid)
            if n_hid:
                from PySide6 import QtWidgets
                B = QtWidgets.QMessageBox
                kinds = ", ".join(f"{len(x)} {w}" for x, w in zip(hid, ("frame(s)", "area(s)", "joint(s)")) if x)
                b = B.question(self.parent() if isinstance(self.parent(), QtWidgets.QWidget) else None, "Delete",
                               f"{n_hid} of the {self.count} selected object(s) are hidden in this window "
                               f"({kinds}: made invisible, outside the view limits or of a type not shown).\n\n"
                               "Yes: delete them too.\nNo: delete only the objects shown.",
                               B.Yes | B.No | B.Cancel, B.No)
                if b == B.Cancel:
                    return 0
                if b == B.No:
                    self.frames -= hid[0]
                    self.areas -= hid[1]
                    self.points -= hid[2]
                    if not self.count:
                        self.status.emit("Nothing deleted: every selected object is hidden")
                        self.selection_changed.emit()
                        return 0
        # one undo step; design strips alone: the analysis results stay
        from .tools import deleted_joint_users
        alone = not (self.frames or self.areas or self.panels or self.strips)
        users = deleted_joint_users(self.doc.model, self.frames, self.areas, self.points, alone)
        with_users = True
        if users["line_springs"] or users["links"]:
            from PySide6 import QtWidgets
            what = [f"line spring(s) {', '.join(users['line_springs'][:6])}" if users["line_springs"] else "",
                    f"link(s) {', '.join(users['links'][:6])}" if users["links"] else ""]
            b = QtWidgets.QMessageBox.question(
                self.parent() if isinstance(self.parent(), QtWidgets.QWidget) else None, "Delete",
                f"Selected joints are the ends of {' and '.join(w for w in what if w)}.\n\n"
                "Yes: delete them with the joints.\nNo: keep those joints (and what ends on them).",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Yes)
            if b == QtWidgets.QMessageBox.Cancel:
                return 0
            with_users = b == QtWidgets.QMessageBox.Yes
        n = delete_objects(self.doc, self.frames, self.areas, self.points, panels=self.panels, strips=self.strips,
                           with_users=with_users)
        self.frames, self.areas, self.points, self.panels = set(), set(), set(), set()
        self.strips = set()
        j = getattr(delete_objects, "last_joints", 0)
        stay = getattr(delete_objects, "stayed", {})
        self.status.emit(f"Deleted {n} object(s)" + (f" and {j} joint(s)" if j else "")
                         + (f" - {stay['supports']} support / loaded joint(s) stay (select them alone to delete them)"
                            if stay.get("supports") else "")
                         + (f" - {stay['members']} joint(s) stay: members, shells or springs end on them"
                            if alone and stay.get("members") else ""))
        self.selection_changed.emit()
        return n

    def selected(self) -> Tuple[List[str], List[str], List[str]]:
        return list(self.frames), list(self.areas), list(self.points)

    # ------------------------------------------------------------ display
    # what a model window shows of the results / loads: each window keeps its own
    # copy (Display commands change the active window only); the values here are
    # those of the active window, the toolbar's
    WINDOW_DISPLAY = ("display_case", "display_mode", "display_diagram", "display_frame_color", "deformed",
                      "show_reactions", "load_pattern", "load_kinds", "load_factors", "load_title",
                      "display_hinges", "display_step", "display_pick")

    def window_display(self) -> dict:
        """The current (active window's) result / load display, as a dict."""
        def copy(k, v):
            if k == "load_kinds":
                return set(v)
            if k == "load_factors":
                return dict(v) if v else None
            return v
        return {k: copy(k, getattr(self, k)) for k in self.WINDOW_DISPLAY}

    def set_display(self, **kw):
        if all(hasattr(self, k) and getattr(self, k) == v for k, v in kw.items()):
            return  # the same display again: nothing to redraw
        for k, v in kw.items():
            setattr(self, k, v)
        self.display_changed.emit()

    def report(self, exc: Exception):
        if isinstance(exc, ModelError):
            self.error.emit(f"{exc.code}: {exc.message}")
        else:
            self.error.emit(str(exc))
