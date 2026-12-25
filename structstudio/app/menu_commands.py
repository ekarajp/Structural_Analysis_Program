"""Handlers of the ETABS-style menu commands (mixed into :class:`MainWindow`).

The menu layout lives in :mod:`.menus`; the model operations in
:mod:`.commands`.  This module only asks for input (small forms) and calls
those operations on the current selection.
"""
from __future__ import annotations

import math
import os
from typing import Callable, Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from .. import __version__
from ..model import ModelError
from . import commands as C
from . import dialogs
from .dialog_release import retire
from .forms import TabbedFormDialog, ask
from .menus import OBJECT_TYPES, iter_commands

CARDINAL_POINTS = ["1 Bottom left", "2 Bottom center", "3 Bottom right", "4 Middle left", "5 Middle center",
                   "6 Middle right", "7 Top left", "8 Top center", "9 Top right", "10 Centroid",
                   "11 Shear center"]
DOF_LABELS = ("UX", "UY", "UZ", "RX", "RY", "RZ")


def _natural_key(name: str):
    import re as _re
    return [int(t) if t.isdigit() else t.lower() for t in _re.split(r"(\d+)", name)]


NO_CHECK = "no strength check has been run (concrete frame design is not available yet)"


class MenuCommandsMixin:
    """ETABS menu commands.  ``menu_commands()`` maps command ids to handlers."""

    clipboard: Optional[C.Clipboard] = None
    assign_clipboard: Optional[C.AssignClipboard] = None

    # ------------------------------------------------------------ registry
    def menu_commands(self) -> Dict[str, Callable]:
        m: Dict[str, Callable] = {
            # File
            "file.close": self.close_model,
            "file.import_tables": self.import_csi,
            "file.export_results": self.export_results,
            "file.capture_window": lambda: self.capture_picture("window"),
            "file.capture_region": lambda: self.capture_picture("region"),
            "file.capture_main": self.capture_main,
            "file.project_info": self.project_info,
            "file.exit": self.close,
            # Edit
            "edit.cut": self.edit_cut,
            "edit.copy": self.edit_copy,
            "edit.paste": self.edit_paste,
            "edit.grid_stories": self.edit_grid_stories,
            "edit.grid_at_joints": self.edit_grid_at_joints,
            "edit.replicate": self.edit_replicate_tabs,
            "edit.merge_joints": self.edit_merge_joints,
            "edit.join_frames": self.edit_join_frames,
            "edit.reverse_frames": self.edit_reverse_frames,
            "edit.divide_shells": self.edit_divide_shells,
            "edit.merge_shells": self.edit_merge_shells,
            "edit.expand_shells": self.edit_expand_shells,
            "edit.divide_wall_openings": self.edit_divide_for_openings,
            "edit.split_edge": self.edit_split_edge,
            "edit.remove_shell_joints": self.edit_remove_shell_joints,
            "edit.reverse_wall": self.edit_reverse_wall,
            "edit.change_labels": self.edit_change_labels,
            "edit.strips_auto": self.edit_auto_strips,
            "edit.strip_widths": self.edit_auto_strip_widths,
            "edit.relabel": self.edit_relabel,
            # View
            "view.plan": self.view_set_plan,
            "view.elevation": self.view_set_elevation,
            "view.show_selected": lambda: self.viewport.show_selected_only(),
            "view.invert_visibility": lambda: self.viewport.invert_visibility(),
            "view.hide_selected": lambda: self.viewport.make_selected_invisible(),
            "view.restore_visibility": lambda: self.viewport.restore_previous_visibility(),
            "view.show_all": lambda: self.viewport.show_all_objects(),
            "view.refresh_view": self.view_refresh_all,
            # Define
            "define.materials": lambda: self._define("materials", "Materials", dialogs.material_factory),
            "define.rebar": self.define_rebar_sizes,
            "define.frame_sections": self.define_frame_sections,
            "define.slab_sections": self.define_shell_sections,
            "define.deck_sections": self.define_deck_sections,
            "define.hinges": self.define_hinges,
            "define.point_springs": lambda: self.define_springs("point"),
            "define.line_springs": lambda: self.define_springs("frame"),
            "define.area_springs": lambda: self.define_springs("area"),
            "define.link_properties": lambda: self.define_springs("link"),
            "define.soil": lambda: self.define_springs("soil"),
            "define.wall_sections": self.define_shell_sections,
            "define.diaphragms": self.define_diaphragms,
            "define.groups": self.define_groups,
            "define.mass_source": self.define_mass_source,
            "define.modal": self.define_modal_cases,
            "define.load_patterns": lambda: self._define("load_patterns", "Load Patterns",
                                                         dialogs.load_pattern_factory),
            "define.load_cases": lambda: self._define("load_cases", "Load Cases", dialogs.static_case_factory),
            "define.th_functions": self.define_th_functions,
            "define.combos": lambda: self._define("load_combinations", "Load Combinations", dialogs.combo_factory),
            # Draw
            "draw.snap_options": self.draw_snap_options,
            "draw.snap_only": self.toggle_snap_only,
            # Select
            "select.invert": lambda: self.viewport.invert_selection(),
            "select.previous": self.state.previous_selection,
            "select.clear": self.state.clear_selection,
            # Assign - panels
            "assign.panel_loads": self.assign_panel_loads,
            # Assign - joint
            "assign.restraints": self.assign_restraints,
            "assign.point_springs": self.assign_point_springs,
            "assign.point_diaphragm": lambda: self.assign_diaphragm(("point",)),
            "assign.point_mass": self.assign_point_mass,
            # Assign - frame
            "assign.frame_section": self.assign_frame_section,
            "assign.frame_modifiers": self.assign_frame_modifiers,
            "assign.releases": self.assign_releases_full,
            "assign.end_offsets": self.assign_end_offsets,
            "assign.insertion_point": self.assign_insertion_point,
            "assign.frame_axes": lambda: self._assign_angle("frame"),
            "assign.output_stations": self.assign_output_stations,
            "assign.tc_limits": self.assign_tc_limits,
            "assign.hinge_overwrites": self.assign_hinge_overwrites,
            "assign.frame_mass": lambda: self._assign_number("frame", "mass_per_length", "Frame Additional Mass",
                                                             "Mass per unit length"),
            "assign.frame_pier": lambda: self._assign_label("frame", "pier"),
            "assign.frame_spandrel": lambda: self._assign_label("frame", "spandrel"),
            "assign.frame_mesh": self.assign_frame_mesh,
            "assign.frame_floor_mesh": self.assign_frame_floor_mesh,
            # Assign - shell
            # commands in Properties of Object, like Assign Frame Section (pick, Enter)
            "assign.slab_section": lambda: self.load_command("slab_section"),
            "assign.wall_section": lambda: self.load_command("wall_section"),
            "assign.deck_section": lambda: self.load_command("deck_section"),
            "assign.deck_layout": self.assign_deck_layout,
            "assign.hinges": self.assign_hinges,
            "assign.wall_hinge": self.assign_wall_hinge,
            "detail.wall_rebar": self.add_wall_rebar,
            "define.wall_hinges": self.define_wall_hinges,
            "assign.auto_hinges": self.assign_auto_hinges,
            "display.pushover": self.display_pushover,
            "display.hinges": self.display_hinge_results,
            "display.nl_summary": self.display_nl_summary,
            "assign.openings": self.assign_openings,
            "assign.slab_openings": lambda: self.assign_openings("Slab"),
            "assign.wall_openings": lambda: self.assign_openings("Wall"),
            "assign.shell_modifiers": self.assign_shell_modifiers,
            "assign.slab_modifiers": lambda: self.assign_shell_modifiers("Slab"),
            "assign.wall_modifiers": lambda: self.assign_shell_modifiers("Wall"),
            "assign.area_diaphragm": lambda: self.assign_diaphragm(("area",)),
            "assign.shell_axes": lambda: self._assign_angle("area"),
            "assign.slab_axes": lambda: self._assign_angle("area", "Slab"),
            "assign.wall_axes": lambda: self._assign_angle("area", "Wall"),
            "assign.line_springs": self.assign_line_springs,
            "assign.area_springs": lambda: self.assign_area_springs("Slab"),
            "assign.wall_springs": lambda: self.assign_area_springs("Wall"),
            "assign.shell_mass": lambda: self._assign_number("area", "mass_per_area", "Shell Additional Mass",
                                                             "Mass per unit area"),
            "assign.slab_mass": lambda: self._assign_number("area", "mass_per_area", "Slab Additional Mass",
                                                            "Mass per unit area", "Slab"),
            "assign.wall_mass": lambda: self._assign_number("area", "mass_per_area", "Wall Additional Mass",
                                                            "Mass per unit area", "Wall"),
            "assign.shell_pier": lambda: self._assign_label("area", "pier", "Wall"),
            "assign.shell_spandrel": lambda: self._assign_label("area", "spandrel", "Wall"),
            "assign.floor_mesh": lambda: self.assign_area_mesh("Floor"),
            "assign.wall_mesh": lambda: self.assign_area_mesh("Wall"),
            # Assign - loads
            # the ETABS ids run the Load-menu commands (one command per load kind)
            "assign.joint_force": lambda: self.load_command("joint_load"),
            "assign.frame_point_load": lambda: self.load_command("frame_load", frame_load_kind="Point"),
            "assign.frame_dist_load": lambda: self.load_command("frame_load", frame_load_kind="Uniform"),
            "assign.shell_uniform": lambda: self.load_command("area_load"),
            # Load menu
            "load.delete": self.delete_loads_on_selection,
            "load.report": self.load_report,
            "assign.group": self.assign_group,
            "assign.clear_display": self.clear_assign_display,
            "assign.copy": self.copy_assigns,
            "assign.paste": self.paste_assigns,
            # Analyze
            "analyze.check": self.validate_model,
            "analyze.dof": self.analyze_dof,
            "analyze.model_defaults": self.analyze_model_defaults,
            "analyze.hinge_model": self.analyze_hinge_model,
            "analyze.floor_mesh": lambda: self.analyze_mesh("floor"),
            "analyze.wall_mesh": lambda: self.analyze_mesh("wall"),
            "analyze.log": self.show_log,
            "analyze.equilibrium": self.show_equilibrium,
            # Display
            "display.undeformed": self.display_undeformed,
            "load.show": self.show_loads_dialog,
            "display.loads.point": lambda: self.display_loads("point"),
            "display.loads.frame": lambda: self.display_loads("frame"),
            "display.loads.area": lambda: self.display_loads("area"),
            "display.deformed": self.display_deformed,
            "display.mode": self.display_mode_shape,
            "display.reactions": self.display_reactions,
            "display.frame_forces": lambda: self.display_forces("frame"),
            "display.shell_forces": lambda: self.display_forces("shell"),
            "display.tables": self.show_tables,
            # Design
            "design.slab.drift_check": self.slab_column_drift_check,
            "design.deck.check": self.design_deck_check,
            "design.concrete.interaction": self.concrete_interaction,
            "design.slab.model": self.slab_design_model,
            "design.concrete.beam_schedule": self.beam_reinforcement_schedule,
            "design.concrete.column_schedule": self.column_reinforcement_schedule,
            "design.concrete.assign_beam": lambda: self.assign_reinforcement("Beam"),
            "design.concrete.prefs": self.concrete_frame_prefs,
            "define.project_settings": self.project_settings,
            "design.concrete.add_beam": self.add_beam_rebar,
            "design.concrete.rebar_3d": self.rebar_3d,
            "design.concrete.copy_beam": self.copy_beam_rebar,
            "design.concrete.copy_column": self.copy_column_rebar,
            "design.concrete.add_column": self.add_column_rebar,
            "design.concrete.remove_rebar": self.remove_rebar,
            "design.concrete.assign_column": lambda: self.assign_reinforcement("Column"),
            "design.concrete.beam_lines": self.show_beam_lines,
            "design.concrete.sets_table": self.rebar_sets_table,
            "design.concrete.sets_show": self.toggle_rebar_set_labels,
            "design.concrete.tags_lock": lambda: self.lock_all_tags(True),
            "design.concrete.tags_unlock": lambda: self.lock_all_tags(False),
            "design.concrete.sets_lock_sel": lambda: self.lock_all_tags(True, selected=True),
            "design.concrete.sets_renumber": self.renumber_rebar_sets,
            "design.concrete.auto_tag": self.auto_tag_rebar_sets,
            "design.concrete.sets_unlock_sel": lambda: self.lock_all_tags(False, selected=True),
            "edit.template_2d": lambda: self.add_from_template(True),
            "edit.template_3d": lambda: self.add_from_template(False),
            # Options
            "options.units": self.options_units,
            "options.tolerances": self.options_tolerances,
            "options.number_format": self.options_number_format,
            "options.autosave": self.options_autosave,
            "options.arrange": self.arrange_windows,
            "options.colors_display": lambda: self.edit_colors_tab(0),
            "options.colors_output": lambda: self.edit_colors_tab(1),
            "options.sizes": lambda: self.edit_colors_tab(2),
            "options.graphics_defaults": self.restore_graphics_defaults,
            "options.reset_toolbars": self.reset_toolbars,
            "options.shortcuts": self.show_shortcuts,
            # Help
            "help.help": lambda: self.show_help(),
            "help.docs": lambda: self.show_help("Program manual"),
            "help.about": self.show_about,
            "help.features": self.show_feature_status,
            "help.check": self.show_installation_check,
            "help.support": self.save_support_bundle,
        }
        for mode in ("add", "remove"):
            for t in OBJECT_TYPES:
                m[f"select.{mode}.type.{t}"] = lambda mode=mode, t=t: self._select(mode, *self._by_type(t))
            m[f"select.{mode}.material"] = lambda mode=mode: self.select_by_property(mode, "material")
            m[f"select.{mode}.frame_section"] = lambda mode=mode: self.select_by_property(mode, "frame_section")
            m[f"select.{mode}.slab_section"] = lambda mode=mode: self.select_by_property(mode, "slab_section")
            m[f"select.{mode}.wall_section"] = lambda mode=mode: self.select_by_property(mode, "wall_section")
            for kind in ("point", "line", "area"):
                m[f"select.{mode}.{kind}_spring"] = lambda mode=mode, k=kind: self.select_by_property(mode, f"{k}_spring")
            m[f"select.{mode}.pier"] = lambda mode=mode: self.select_by_pier(mode, False)
            m[f"select.{mode}.spandrel"] = lambda mode=mode: self.select_by_pier(mode, True)
            for kind in ("point", "frame", "area"):
                m[f"select.{mode}.label.{kind}"] = lambda mode=mode, k=kind: self.select_by_label(mode, k)
                m[f"select.{mode}.name.{kind}"] = lambda mode=mode, k=kind: self.select_by_label(mode, k, True)
            m[f"select.{mode}.groups"] = lambda mode=mode: self.select_by_group(mode)
            m[f"select.{mode}.stories"] = lambda mode=mode: self.select_by_stories(mode)
            m[f"select.{mode}.all"] = (lambda: self.viewport.select_all()) if mode == "add" else \
                self.state.clear_selection
        return m

    def menu_fillers(self) -> Dict[str, Callable[[QtWidgets.QMenu], None]]:
        """Command ids that open a sub-menu of existing (checkable) actions."""
        def grid_mode(menu):
            for a in self.grid_mode_actions.values():
                menu.addAction(a)

        def grid(menu):
            for a in (self.act_grid, self.act_bubbles, self.act_grid_dims, self.act_grid_vertical,
                      self.act_story_plane):
                menu.addAction(a)
            menu.addMenu(self.grid_dims_menu)
            menu.addMenu(self.grid3d_menu)
            menu.addMenu(self.reference_menu)

        def snaps(menu):
            self._fill_snap_menu(menu)

        def windows(menu):
            menu.addAction(self.act_new_window)
            menu.addSeparator()
            for a in self.layout_actions.values():
                menu.addAction(a)

        def panels(menu):
            for a in self.panel_actions.values():
                menu.addAction(a)

        def themes(menu):
            for a in self.theme_actions.values():
                menu.addAction(a)

        def color_by(menu):
            for a in self.color_by_actions.values():
                menu.addAction(a)

        def palette(menu):
            group = QtGui.QActionGroup(self)
            self.palette_mode_actions = {}
            for key, label in (("compact", "Compact (grouped drop-downs)"),
                               ("full", "Full (every tool as a button)")):
                a = self._make(label, lambda _=False, k=key: self.set_palette_mode(k), checkable=True,
                               checked=(getattr(self, "palette_mode", "compact") == key))
                group.addAction(a)
                menu.addAction(a)
                self.palette_mode_actions[key] = a

        def load_kinds(menu):
            def fill():  # the actions are made with the display toolbar, after the menu bar
                if not menu.actions():
                    for a in getattr(self, "load_kind_actions", {}).values():
                        menu.addAction(a)
            fill()
            menu.aboutToShow.connect(fill)

        def move_window(menu):
            def fill():
                menu.clear()
                self.views.fill_move_menu(menu)
            fill()
            menu.aboutToShow.connect(fill)

        def toolbars(menu):
            self.fill_toolbars_menu(menu)
            menu.aboutToShow.connect(lambda: self.fill_toolbars_menu(menu))

        def recent(menu):
            self._fill_recent_menu(menu)
            menu.aboutToShow.connect(lambda: self._fill_recent_menu(menu))

        return {"file.recent_menu": recent, "options.palette_menu": palette, "edit.grid_mode_menu": grid_mode, "view.grid_menu": grid, "draw.snap_menu": snaps,
                "load.show_menu": load_kinds,
                "options.windows_menu": windows, "options.move_window_menu": move_window, "options.toolbars_menu": toolbars, "options.panels_menu": panels, "options.theme_menu": themes, "options.color_by_menu": color_by}

    # -------------------------------------------------------------- utils
    def _info(self, text: str):
        self.statusBar().showMessage(text, 6000)
        if hasattr(self, "logger"):
            try:
                self.logger.log(text)
            except Exception:
                pass

    def _with(self, **kw):
        o = self.viewport.display_options
        for k, v in kw.items():
            setattr(o, k, v)
        return o

    def _select(self, mode: str, frames=(), areas=(), points=()):
        """Select / Deselect by type, property, label, group, story: the whole model (as
        named); the status bar says how many of the objects taken this window hides."""
        if mode == "add":
            self.state.set_selection(frames, areas, points, add=True)
            try:
                hf, ha, hp = self.viewport.hidden_objects()
            except Exception:
                return
            n = len(set(frames) & hf) + len(set(areas) & ha) + len(set(points) & hp)
            if n:
                self.statusBar().showMessage(
                    f"Selected {len(set(frames)) + len(set(areas)) + len(set(points))} object(s), {n} of them hidden "
                    "in this window (made invisible, outside the view limits or of a type not shown)", 8000)
        else:
            self.state.deselect(frames, areas, points)

    def _by_type(self, t: str):
        from .tools import select_by_type
        return select_by_type(self.doc.model, t)

    def _need_any(self) -> bool:
        if self._have("any"):
            return True
        return self._wait_for("any", 2)

    def _try(self, title: str, fn):
        try:
            return fn()
        except (ModelError, ValueError, KeyError) as exc:
            if getattr(exc, "code", None) in ("MODEL_LOCKED", "ANALYSIS_RUNNING"):  # (the user has just been asked)
                self.statusBar().showMessage(getattr(exc, "message", str(exc)), 6000)
            else:
                QtWidgets.QMessageBox.warning(self, title, str(exc))
            return None

    def add_from_template(self, plane: bool):
        """Edit > Add to Model From Template > 2D Frames / 3D Structures."""
        from .template_dialog import TemplateDialog, start_placing
        d = TemplateDialog(self, plane)
        d.exec()
        if d.pick:
            start_placing(d)

    # --------------------------------------------------------------- Design
    def slab_column_drift_check(self):
        from .slab_drift_dialog import SlabColumnDriftDialog
        SlabColumnDriftDialog(self).exec()

    def slab_design_model(self):
        from .slab_model_dialog import SlabModelDialog
        SlabModelDialog(self).exec()

    # concrete frames: the reinforcement schedules (marks) and their assignment
    def beam_reinforcement_schedule(self, select=None):
        from .reinforcement_dialogs import BeamScheduleDialog
        BeamScheduleDialog(self.doc, self, select).exec()

    def column_reinforcement_schedule(self, select=None):
        from .reinforcement_dialogs import ColumnScheduleDialog
        ColumnScheduleDialog(self.doc, self, select).exec()

    def project_settings(self):
        """Define > Project Settings: units, standards, default materials, rebar detailing, seismic."""
        from .project_settings_dialog import ProjectSettingsDialog
        from . import dialogs
        ProjectSettingsDialog(self.doc, self, apply_units=self.change_units,
                              define_materials=lambda: self._define("materials", "Materials",
                                                                   dialogs.material_factory)).exec()
        btn = getattr(self, "units_button", None)
        if btn is not None:
            btn.refresh()

    def rebar_3d(self):
        """Design > Concrete Frame Design > Show Rebar in 3D: the selected members (none: every
        member with bars) with see-through concrete and their bars, in a window of its own."""
        from .rebar_3d_view import Rebar3DWindow
        sel = [n for n in self.state.frames if n in self.doc.model.frames]
        w = Rebar3DWindow(self.doc, sel or None, self)
        self._rebar_3d = w  # (kept while open)
        w.show()

    def project_units(self):
        """The project's default units (UnitSystem, display units) - None when not set."""
        from ..model.project_settings import project_units
        return project_units(self.doc.model)

    def save_project_units(self):
        """Units button > Make These the Project Default: the units now (and the display units)."""
        m = self.doc.model
        u, d = m.units, dict(m.display_units or {})

        def change(model):
            model.design.project.units, model.design.project.display_units = u.text, d
        try:
            self.doc.edit_design(change, "design")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Units", str(exc))
            return
        self.statusBar().showMessage(f"Project default units: {u.text}", 6000)

    def concrete_frame_prefs(self):
        """Design > Concrete Frame Design > View/Revise Preferences: Project Settings on Rebar."""
        from .concrete_prefs_dialog import ConcretePrefsDialog
        ConcretePrefsDialog(self.doc, self).exec()

    def add_beam_rebar(self):
        """Design > Concrete Frame Design > Add/Edit Beam Rebar: as Assign - the beams selected (or,
        nothing selected, picked then Enter / right-click), then the bars of their spans (one
        beam line, one after the other) in the window - a property of the beams, span by span."""
        if not self._need("frame") or not self._rebar_ready("Add/Edit Beam Rebar"):
            return
        self._convert_beam_sets()
        from .beam_rebar_dialog import BeamRebarDialog
        try:
            dlg = BeamRebarDialog(self.doc, list(self.state.frames), self)
        except ValueError as exc:
            QtWidgets.QMessageBox.information(self, "Add/Edit Beam Rebar", str(exc))
            return
        dlg.exec()

    def _rebar_ready(self, title: str) -> bool:
        """Bars need bar sizes and a rebar material to choose from: a model with neither (one
        made elsewhere, an old file) is told so - the window would give bars of no size."""
        m = self.doc.model
        lack = []
        if not m.rebar_sizes:
            lack.append("bar sizes (Define > Reinforcing Bar Sizes)")
        if not any((getattr(mt, "type", "") or "").startswith("Rebar") for mt in m.materials.values()):
            lack.append("a rebar material (Define > Material Properties)")
        if lack:
            QtWidgets.QMessageBox.information(self, title, "Define first: " + " and ".join(lack) + ".")
            return False
        return True

    def _convert_beam_sets(self):
        """Beam rebar sets still in the model (made before 2026-12-09, not from a file opened
        since): turned into the bars of the spans they are on - one undo step, told."""
        m = self.doc.model
        if not (m.design.beam_reinforcement or any(f.reinforcement for f in m.frames.values() if f.type != "Column")):
            return
        from ..model.beam_rebar import convert_beam_sets
        from .document import beam_sets_note
        res = {}

        def change(model):
            res.update(convert_beam_sets(model))
        self.doc.edit_design(change, "design")
        self.doc.note(beam_sets_note(res).replace(". The file changes when it is saved", " (undoable)"), "info")

    def copy_beam_rebar(self):
        """Design > Concrete Frame Design > Copy Beam Rebar: the bars of the selected beam's span
        given to the beams picked next (Enter / right-click) - those of the same section size,
        mirrored when their ends match that way; the others are told."""
        from ..model.beam_rebar import read_span, span_title, spans_of
        m = self.doc.model
        beams = [n for n in self.state.frames if n in m.frames and m.frames[n].type == "Beam"]
        spans, _lost = spans_of(m, beams) if beams else ([], [])
        if len(spans) != 1 or read_span(m, spans[0]) is None:
            QtWidgets.QMessageBox.information(
                self, "Copy Beam Rebar", "Select one span with bars to copy from")
            return
        src = spans[0]
        self.state.set_selection([])
        self.begin_pick_for("frame", lambda: self._copy_beam_rebar_to(src.frames[0]),
                            f"Copy the bars of {span_title(m, src)}")

    def _copy_beam_rebar_to(self, source_frame: str):
        from ..model.beam_rebar import copy_to_spans, span_title, spans_of
        m = self.doc.model
        src = spans_of(m, [source_frame])[0]
        targets = [n for n in self.state.frames if n in m.frames and m.frames[n].type == "Beam"]
        if not src or not targets:
            self.state.status.emit("Copy Beam Rebar: nothing picked")
            return
        spans, _lost = spans_of(m, targets)
        res = {}

        def change(model):
            res.update(copy_to_spans(model, src[0], spans))
            for t, _flip, _diff in res["done"]:
                for f in t.frames:
                    model.frames[f].reinforcement = None
        self.doc.edit_design(change, "design")
        done, skipped = res.get("done", []), res.get("skipped", [])
        parts = [f"{len(done)} span(s) copied from {span_title(m, src[0])}"]
        flipped = [span_title(m, t) for t, fl, _d in done if fl]
        if flipped:
            parts.append(f"mirrored: {', '.join(flipped[:6])}")
        diff = [f"{span_title(m, t)}: {'; '.join(d)}" for t, _fl, d in done if d]
        if diff:
            parts.append("check top bars (ends differ): " + " | ".join(diff[:6]))
        if skipped:
            parts.append("skipped: " + "; ".join(f"{span_title(m, t)} ({why})" for t, why in skipped[:6]))
        msg = "; ".join(parts)
        if diff or skipped:
            self.doc.note("Copy Beam Rebar: " + msg, "warning" if skipped else "info")
        self.state.status.emit(msg)

    def add_column_rebar(self):
        """Design > Concrete Frame Design > Add/Edit Column Rebar: as Assign - the columns selected
        (or picked then Enter / right-click), then their bars in the window - a property of each
        column, one above the other in one stack."""
        if not self._need("frame") or not self._rebar_ready("Add/Edit Column Rebar"):
            return
        self._convert_column_sets()
        from .column_rebar_dialog import ColumnRebarDialog
        try:
            dlg = ColumnRebarDialog(self.doc, list(self.state.frames), self)
        except ValueError as exc:
            QtWidgets.QMessageBox.information(self, "Add/Edit Column Rebar", str(exc))
            return
        dlg.exec()

    def add_rebar(self, kind: str):
        """Add/Edit Beam / Column Rebar (the right-click menu's)."""
        return self.add_beam_rebar() if kind == "Beam" else self.add_column_rebar()

    def _convert_column_sets(self):
        """Column rebar sets still in the model (made before 2026-12-09, not from a file opened
        since): each column's own bars - one undo step, told."""
        m = self.doc.model
        if not (m.design.column_reinforcement or any(f.reinforcement for f in m.frames.values() if f.type == "Column")):
            return
        from ..model.column_rebar import convert_column_sets
        from .document import column_sets_note
        res = {}

        def change(model):
            res.update(convert_column_sets(model))
        self.doc.edit_design(change, "design")
        self.doc.note(column_sets_note(res).replace(". The file changes when it is saved", " (undoable)"), "info")

    def copy_column_rebar(self):
        """Design > Concrete Frame Design > Copy Column Rebar: the bars of the selected column given
        to the columns picked next (Enter / right-click) - those of the same section size."""
        from ..model.column_rebar import own_bars
        m = self.doc.model
        cols = [n for n in self.state.frames if n in m.frames and m.frames[n].type == "Column"]
        if len(cols) != 1 or own_bars(m.frames[cols[0]]) is None:
            QtWidgets.QMessageBox.information(
                self, "Copy Column Rebar", "Select one column with bars to copy from")
            return
        src = cols[0]
        self.state.set_selection([])
        self.begin_pick_for("frame", lambda: self._copy_column_rebar_to(src), f"Copy the bars of column {src}")

    def _copy_column_rebar_to(self, source: str):
        from ..model.column_rebar import copy_to_columns
        targets = [n for n in self.state.frames if n in self.doc.model.frames]
        res = {}

        def change(model):
            res.update(copy_to_columns(model, source, targets))
        self.doc.edit_design(change, "design")
        done, skipped = res.get("done", []), res.get("skipped", [])
        msg = f"{len(done)} column(s) copied from {source}"
        if skipped:
            msg += "; skipped: " + "; ".join(f"{n} ({why})" for n, why in skipped[:6])
            self.doc.note("Copy Column Rebar: " + msg, "warning")
        self.state.status.emit(msg)

    def remove_rebar(self):
        """Design > Concrete Frame Design > Remove Rebar from Selection: the selected beams (their
        whole spans) and columns lose their rebar set - to be designed; a set left with no
        member goes.  Nothing selected: waits for them (Enter or right-click), as Assign does.
        (2026-12-22) Selected walls lose their bars too."""
        m = self.doc.model
        walls = [n for n in self.state.areas if n in m.areas and getattr(m.areas[n], "wall_rebar", None) is not None]
        if walls:
            C.assign(self.doc, "area", walls, wall_rebar=None)
            if not self.state.frames:
                self.state.status.emit(f"Rebar removed from {len(walls)} wall(s)")
                return
        if not self._need("frame"):
            return
        from .reinforcement_dialogs import assign_sets
        m = self.doc.model
        groups = {"Beam": [], "Column": []}
        beams, cols = [], []
        for n in self.state.frames:
            f = m.frames.get(n)
            if f is not None and f.type == "Beam" and getattr(f, "rebar", None) is not None:
                beams.append(n)
            elif f is not None and f.type == "Column" and getattr(f, "rebar", None) is not None:
                cols.append(n)
            elif f is not None and f.reinforcement:
                groups["Column" if f.type == "Column" else "Beam"].append(n)
        if not (groups["Beam"] or groups["Column"] or beams or cols):
            self.state.status.emit("Remove Rebar: no bars on the selection")
            return
        said = []
        if beams:  # (a beam's own bars: off its whole span)
            from ..model.beam_rebar import spans_of, write_span
            spans, _lost = spans_of(m, beams)

            def change(model):
                for sp in spans:
                    write_span(model, sp, None)
            try:
                self.doc.edit_design(change, "design")
                said.append(f"{len(spans)} span(s) of beams")
            except (ModelError, ValueError) as exc:
                QtWidgets.QMessageBox.warning(self, "Remove Beam Rebar", str(exc))
        if cols:  # (a column's own bars)
            def change_c(model):
                for n in cols:
                    model.frames[n].rebar = None
            try:
                self.doc.edit_design(change_c, "design")
                said.append(f"{len(cols)} column(s)")
            except (ModelError, ValueError) as exc:
                QtWidgets.QMessageBox.warning(self, "Remove Column Rebar", str(exc))
        for kind, names in groups.items():
            if names:
                r = self._try(f"Remove {kind} Rebar", lambda kind=kind, names=names: assign_sets(
                    self.doc, names, kind, None, "span" if kind == "Beam" else "column"))
                if r:
                    said.append(f"{r[0]} {kind.lower()}(s)")
        if said:
            self.state.status.emit(f"Rebar removed from {' and '.join(said)}" +
                                   (" (their whole spans)" if groups["Beam"] or beams else "") +
                                   ": to be designed; sets left with no member deleted")

    def new_rebar_set_for(self, kind: str, bars_from=None):
        """Add / Copy of the rebar sets window, after the members were picked: a new set on the
        picked concrete beams (their whole spans) or columns, then the window on it."""
        from .reinforcement_dialogs import NEW_SET, assign_sets
        names = self._concrete_members(self.state.frames)[kind]
        if not names:
            QtWidgets.QMessageBox.information(self, f"{kind} Rebar Set",
                                              f"No concrete {kind.lower()} was picked: nothing added")
            return
        n, made = self._try(f"{kind} Rebar Set", lambda: assign_sets(
            self.doc, names, kind, NEW_SET, "span" if kind == "Beam" else "column", bars_from=bars_from)) or (0, [])
        if made:
            (self.beam_reinforcement_schedule if kind == "Beam" else self.column_reinforcement_schedule)(made[0])

    def _concrete_members(self, names):
        """The concrete beams and columns among ``names``: ({"Beam": [...], "Column": [...]})."""
        from ..model.reinforcement import is_concrete_frame
        m = self.doc.model
        out = {"Beam": [], "Column": []}
        for n in names:
            f = m.frames.get(n)
            if f is not None and f.type in out and is_concrete_frame(m, n):
                out[f.type].append(n)
        return out

    def rebar_set_actions(self, menu, clicked=None):
        """The Rebar Set commands of a right-click menu for the selected concrete beams and
        columns (and the one clicked): a new set for them (beams: their whole spans), edit the
        clicked one's set, assign a set, lock / unlock their sets.  {action: callable}."""
        sel = list(self._sel()[0])
        if clicked and clicked not in sel:
            sel.append(clicked)
        groups = self._concrete_members(sel)
        if not (groups["Beam"] or groups["Column"]):
            return {}
        m = self.doc.model
        out = {}
        sub = menu.addMenu("Rebar")
        for kind, names in groups.items():
            if not names:
                continue
            what = f"{len(names)} {kind.lower()}{'s' if len(names) > 1 else ''}"

            out[sub.addAction(f"Add/Edit {kind} Rebar ({what})...")] = (lambda kind=kind, names=names: (self.state.set_selection(names),
                                                                             self.add_rebar(kind)))
            if kind == "Beam":
                out[sub.addAction("Copy Beam Rebar...")] = \
                    (lambda names=names: (self.state.set_selection(names), self.copy_beam_rebar()))
            else:
                out[sub.addAction("Copy Column Rebar...")] = \
                    (lambda names=names: (self.state.set_selection(names[:1]), self.copy_column_rebar()))
        if any(m.frames[n].reinforcement or getattr(m.frames[n], "rebar", None) is not None
               for names in groups.values() for n in names):
            sub.addSeparator()
            out[sub.addAction("Show in 3D...")] = \
                lambda names=groups["Beam"] + groups["Column"]: (self.state.set_selection(names), self.rebar_3d())

            def lock(on, names=groups["Beam"] + groups["Column"]):
                self.state.set_selection(names)
                self.lock_all_tags(on, selected=True)
            out[sub.addAction("Remove their rebar (to be designed)")] = \
                lambda names=groups["Beam"] + groups["Column"]: (self.state.set_selection(names), self.remove_rebar())
            out[sub.addAction("Lock their rebar (bars given)")] = lambda: lock(True)
            out[sub.addAction("Unlock Rebar (to be designed)")] = lambda: lock(False)
        return out

    def assign_reinforcement(self, kind: str):
        """Assign Beam / Column Reinforcement: a rebar set for the picked beams - with their
        whole beam lines, their whole spans, or alone - or columns (with their whole stacks or
        alone): a new set for each place (the usual bars or those of a set), a set of the
        schedule (a further place gets a copy: a set is one place), or none (designed)."""
        from .reinforcement_dialogs import (COLUMN_SPREAD_CHOICES, NEW_SET, NONE_MARK, SPREAD_CHOICES,
                                            assign_sets)
        if not self._need("frame"):  # (nothing selected: select the members, then Enter / right-click)
            return
        attr = "beam_reinforcement" if kind == "Beam" else "column_reinforcement"
        spreads = SPREAD_CHOICES if kind == "Beam" else COLUMN_SPREAD_CHOICES
        usual = "(the usual bars)"

        def fields(f):
            sets = sorted(getattr(self.doc.model.design, attr), key=_natural_key)
            choices = [NEW_SET] + sets + [NONE_MARK]
            cur = getattr(f, "reinforcement", None)
            out = [("mark", "Rebar set", cur if cur in sets else NEW_SET, {"choices": choices}),
                   ("spread", "Assign to", next(iter(spreads.values())), {"choices": list(spreads.values())}),
                   ("bars", "Bars of a new set", usual, {"choices": [usual] + sets})]
            return out

        def apply(names, v):
            mark = None if v["mark"] == NONE_MARK else v["mark"]
            spread = next((k for k, t in spreads.items() if t == v.get("spread")), next(iter(spreads)))
            bars = None if v.get("bars") in (None, usual) else v["bars"]
            n, made = assign_sets(self.doc, list(names), kind, mark, spread, bars)
            what = "beam" if kind == "Beam" else "column"
            if not n:
                return f"None of the picked frames is a concrete {what}: nothing changed"
            if mark is None:
                return f"{n} {what}(s): no rebar set (to be designed)"
            table = getattr(self.doc.model.design, attr)
            if mark == NEW_SET:
                first = table.get(made[0]) if made else None
                if first is not None and not first.locked:  # (incomplete: no grade / sizes yet)
                    return (f"{n} {what}(s): new rebar set{'s' if len(made) > 1 else ''} {', '.join(made)} - not "
                            f"complete (no rebar grade or bar sizes in the project): left unlocked")
                return (f"{n} {what}(s): new rebar set{'s' if len(made) > 1 else ''} {', '.join(made)} - bars "
                        f"given, locked; {NO_CHECK}")
            r = table.get(mark)
            how = "bars given by" if r is None or r.locked else "bars kept aside (unlocked, to be designed) in"
            extra = f"; a set is one place, so the other places got copies: {', '.join(made)}" if made else ""
            return f"{n} {what}(s): {how} rebar set {mark}{extra}; {NO_CHECK}"
        self.assign_form(f"frame.reinforcement.{kind}", f"Assign {kind} Rebar Set", ("frame",), apply,
                         fields=fields,
                         note=f"A rebar set is the bars of one place: a run of whole "
                              f"{'spans along a beam line' if kind == 'Beam' else 'columns in a column stack'}. "
                              "Locked: the bars given are the ones to check; unlocked or none: to be designed. "
                              f"({NO_CHECK[0].upper() + NO_CHECK[1:]}.) Bars like another "
                              "place's are copied (Bars of a new set), not shared; the tag (the name in the "
                              "drawings and reports) is given apart and shared by sets with the same details.")

    def renumber_rebar_sets(self):
        """Design > Concrete Frame Design > Renumber Rebar Sets: the sets named by the program
        get BS1, BS2 ... / CS1 ... in turn by place (story by story from the bottom, then y,
        then x); the names the user gave are kept."""
        d = self.doc.model.design
        if not (d.beam_reinforcement or d.column_reinforcement):
            self.state.status.emit("There are no rebar sets yet (Assign Beam / Column Rebar Set)")
            return
        from ..model.reinforcement import renumber_sets
        out = []

        def change(model):
            out[:] = renumber_sets(model)
        self.doc.edit_design(change, "design")
        self.state.status.emit(f"{len(out)} rebar set(s) renumbered by place (the names you gave kept)"
                               if out else "The rebar sets are in order already")

    def auto_tag_rebar_sets(self):
        """Design > Concrete Frame Design > Auto Tag Rebar Sets: the names in the drawings and
        reports - one tag for the sets with the same details, from the smallest section up;
        optionally a run per floor (2B1); locked tags kept."""
        from .forms import FormDialog
        d = self.doc.model.design
        if not (d.beam_reinforcement or d.column_reinforcement or self._beams_with_bars()):
            self.state.status.emit("No rebar yet")
            return
        kinds = {"Beams and columns": ("Beam", "Column"), "Beams": ("Beam",), "Columns": ("Column",)}
        f = FormDialog("Auto Tag Beams and Columns", [
            ("kinds", "Tag", "Beams and columns", {"choices": list(kinds)}),
            ("beam", "Beam tags start with", "B"),
            ("column", "Column tags start with", "C"),
            ("floor", "Beams: floor number in front (2B1, 2B2 ... 3B1)", False),
            ("first", "Beams: floor number of the base level", 1),
        ], self, note="Same section and bars: same tag. Locked tags are kept. A column has one tag for its "
                      "whole stack.")
        if not f.exec():
            return
        v = f.values()
        from ..model.reinforcement import TAG_RULE, clean_tag
        clean = {k: clean_tag(str(v.get(k) or "")) or dflt for k, dflt in (("beam", "B"), ("column", "C"))}
        changed_text = [(str(v.get(k) or ""), clean[k]) for k in ("beam", "column")
                        if str(v.get(k) or "") != clean[k]]
        if changed_text:  # (what a prefix becomes is told before anything changes - never cut silently)
            ok = QtWidgets.QMessageBox.question(
                self, "Auto Tag Beams and Columns",
                "A tag keeps " + TAG_RULE + ":\n" +
                "\n".join(f"  {a!r} -> {b!r} (tags {b}1, {b}2 ...)" for a, b in changed_text) + "\n\nTag so?")
            if ok != QtWidgets.QMessageBox.Yes:
                return
        first = v.get("first")
        first = 1 if first is None or first == "" else int(first)  # (0 is a floor number: kept)
        n = [0]

        def change(model):
            from ..model.beam_rebar import auto_tag_spans
            from ..model.reinforcement import auto_tags
            which = kinds[v["kinds"]]
            sets = tuple(k for k in which if (k == "Column" and model.design.column_reinforcement)
                         or (k == "Beam" and model.design.beam_reinforcement))
            n[0] = auto_tags(model, sets, {"Beam": clean["beam"], "Column": clean["column"]},
                             bool(v.get("floor")), first) if sets else 0
            from ..model.column_rebar import auto_tag_columns, own_bars
            col_tags = {own_bars(f).label for f in model.frames.values()
                        if f.type == "Column" and own_bars(f) is not None and own_bars(f).label}
            if "Column" in which:  # (the columns' own bars)
                n[0] += auto_tag_columns(model, clean["column"], bool(v.get("floor")), first)
                col_tags = {own_bars(f).label for f in model.frames.values()
                            if f.type == "Column" and own_bars(f) is not None and own_bars(f).label}
            if "Beam" in which:  # (the beams' own bars, span by span; not a column's tag)
                used = {r.label for r in model.design.column_reinforcement.values() if r.label} | col_tags
                n[0] += auto_tag_spans(model, clean["beam"], bool(v.get("floor")), first, used)
        self.doc.edit_design(change, "design")
        self.state.status.emit(f"{n[0]} rebar set(s) tagged" if n[0] else "The tags were already so")

    def lock_all_tags(self, locked: bool, selected: bool = False):
        """Lock the rebar sets (checked with their bars) or unlock them (designed anew; their
        bars kept): all of them, or (``selected``) those of the selected beams and columns.
        Design data: the analysis results are kept."""
        d = self.doc.model.design
        if not (d.beam_reinforcement or d.column_reinforcement or self._beams_with_bars()):
            self.state.status.emit("No rebar yet")
            return
        names = None
        beams = self._beams_with_bars()
        if selected:
            frames = self._sel()[0]
            names = {(self.doc.model.frames[n].type == "Column", self.doc.model.frames[n].reinforcement)
                     for n in frames if n in self.doc.model.frames and self.doc.model.frames[n].reinforcement}
            beams = [n for n in frames if n in beams]
            if not names and not beams:
                self.state.status.emit("Select members with rebar first")
                return
        n = [0]
        from ..model.beam_rebar import read_span, spans_of, write_span
        bars = beams
        beams = [b for b in bars if self.doc.model.frames[b].type == "Beam"]
        cols = [c for c in bars if self.doc.model.frames[c].type == "Column"]
        spans = spans_of(self.doc.model, beams)[0] if beams else []

        def change(model):
            for is_col, table in ((False, model.design.beam_reinforcement), (True, model.design.column_reinforcement)):
                for name, r in table.items():
                    if (names is None or (is_col, name) in names) and r.locked != locked:
                        r.locked = locked
                        n[0] += 1
            for c in cols:  # (the columns' own bars)
                r = model.frames[c].rebar
                if r is not None and r.locked != locked:
                    r.locked = locked
                    n[0] += 1
            for sp in spans:  # (the beams' own bars: span by span)
                r = read_span(model, sp)
                if r is not None and r.locked != locked:
                    r.locked = locked
                    write_span(model, sp, r)
                    n[0] += 1
        self.doc.edit_design(change, "design")
        word = "locked" if locked else "unlocked"
        which = "of the selection " if selected else ""
        self.state.status.emit(f"Rebar {which}{word}: {n[0]}" if n[0] else f"Rebar {which}already {word}")

    def _beams_with_bars(self) -> list:
        """The beams and columns with their own bars."""
        return [n for n, f in self.doc.model.frames.items()
                if f.type in ("Beam", "Column") and getattr(f, "rebar", None) is not None]

    def show_beam_lines(self):
        from .reinforcement_dialogs import BeamLinesDialog
        BeamLinesDialog(self).exec()

    def rebar_sets_table(self):
        """Design > Concrete Frame Design > Rebar Sets Table (and its export)."""
        from .reinforcement_dialogs import RebarSetsTableDialog
        d = self.doc.model.design
        if not (d.beam_reinforcement or d.column_reinforcement or self._beams_with_bars()):
            self.state.status.emit("No rebar yet")
            return
        RebarSetsTableDialog(self).exec()

    def toggle_rebar_set_labels(self):
        """Design > Concrete Frame Design > Show Rebar Labels (also View > Set Display Options >
        Labels: Rebar labels): the rebar (tag) of each concrete beam / column written on it in
        every window, locked / unlocked in two colours.  (2026-12-10: Rebar Table and Show Beam
        Lines and Supports taken off the menu - their commands kept.)"""
        on = not any(v.display_options.rebar_sets for v in self.views.viewports)
        self.views.set_option_all("rebar_sets", on)
        self.state.status.emit("Rebar labels on: blue locked, orange [u] unlocked" if on else "Rebar labels off")

    # --------------------------------------------------------------- File
    def close_model(self):
        if not self.maybe_save_changes("Close"):
            return
        u = self.doc.model.units
        self.doc.new(f"{u.force} {u.length}")

    def capture_picture(self, what: str = "main"):
        """File > Capture Picture: the program window / the active model window (with its
        drawing - the native OpenGL views are painted in from their render windows) or a
        region dragged over the program window."""
        from . import capture
        vps = list(self.views.viewports)
        if what == "window":
            vp = self.views.active
            pm = capture.compose(vp, [vp])
            return capture.save_picture(self, pm, "Capture Current Window", "view.png")
        pm = capture.compose(self, vps)
        if what == "region":
            g = self.geometry()
            top_left = self.mapToGlobal(QtCore.QPoint(0, 0))
            d = capture.RegionPicker(pm, QtCore.QRect(top_left, g.size()), self)
            if not d.exec():
                return None
            part = d.region()
            if part is None:
                return None
            return capture.save_picture(self, part, "Capture Selected Region", "region.png")
        return capture.save_picture(self, pm, "Capture Main Window", "main.png")

    def capture_main(self):
        return self.capture_picture("main")

    def project_info(self):
        """File > Project Information (reports, drawing title blocks)."""
        from .project_info import edit_project_info, info_dict
        v = edit_project_info(info_dict(self.doc.model.info), self)
        if v:
            # (titles for reports: the analysis results do not depend on them - they are kept)
            self.doc.edit_design(lambda m: [setattr(m.info, k, val) for k, val in v.items()])

    def show_equilibrium(self):
        """Analyze > Equilibrium Check: loads against reactions, and the mass by source."""
        if self.doc.results is None:
            QtWidgets.QMessageBox.information(self, "No results", "Run the analysis first.")
            return None
        from .equilibrium_ui import EquilibriumDialog
        d = EquilibriumDialog(self.doc.results, self)
        d.setAttribute(QtCore.Qt.WA_DeleteOnClose)  # (several may stand open beside each other: each goes when it is closed)
        d.show()
        return d

    def show_log(self):
        self.dock_log.show()
        self.dock_log.raise_()

    def show_tables(self):
        """Display > Show Tables: open the Results panel (hidden by default so the
        drawing gets the whole window)."""
        self.dock_results.show()
        self.dock_results.raise_()

    # --------------------------------------------------------------- Edit
    def _free_panels(self) -> List[str]:
        """The selected drawn load panels (an area load goes with its shell)."""
        m = self.doc.model
        return sorted(n for n in self.state.panels if n in m.panel_loads and not m.panel_loads[n].area)

    def edit_copy(self) -> bool:
        if not self._need_any():
            return False
        strips = sorted(self.state.strips)
        panels = self._free_panels()
        try:
            clip = C.copy_objects(self.doc.model, *self._sel(), strips=strips, panels=panels)
        except ModelError as exc:
            QtWidgets.QMessageBox.warning(self, "Copy", str(exc))
            return False
        self.state.clipboard = clip
        f, a, p = self._sel()
        parts = [f"{len(f)} frame(s)", f"{len(a)} shell(s)", f"{len(p)} joint(s)"]
        if panels:
            parts.append(f"{len(panels)} load panel(s)")
        if strips:
            parts.append(f"{len(strips)} design strip(s)")
        self._info(f"Copied {', '.join(parts)} - Ctrl+V to place them")
        return True

    def edit_cut(self):
        """Edit > Cut: what is on the clipboard goes from the model - nothing else.  An
        area load selected without its shell stays (it belongs to the shell)."""
        if not self.edit_copy():
            return
        st, m = self.state, self.doc.model
        clip = st.clipboard
        free = {p.name for p in clip.free_panels}
        left = sorted(n for n in st.panels if n not in free and n in m.panel_loads)
        from .tools import delete_objects
        n = delete_objects(self.doc, list(st.frames), list(st.areas), list(st.points), panels=sorted(free),
                           strips=sorted(st.strips))
        st.set_selection()
        j = getattr(delete_objects, "last_joints", 0)
        st.status.emit(f"Cut {n} object(s)" + (f" and {j} joint(s)" if j else ""))
        if left:
            QtWidgets.QMessageBox.information(
                self, "Cut", f"Area load(s) {', '.join(left[:6])} stay: an area load belongs to its shell "
                "(cut the shell to take its loads with it).")

    def edit_paste(self):
        """Ctrl+V: the copied objects follow the cursor; click where they go (CAD paste)."""
        if not self.state.clipboard or self.state.clipboard.empty:
            QtWidgets.QMessageBox.information(self, "Paste", "Nothing to paste - use Edit > Copy first.")
            return
        self.state.paste_conflict = None
        clash = C.definition_conflicts(self.doc.model, self.state.clipboard)
        if clash:
            choice = self._definition_choice(clash, "Paste")
            if choice is None:
                return
            self.state.paste_conflict = choice
        self.state.set_tool("paste")

    def _definition_choice(self, clash, title):
        if clash:  # the same name, a different definition (copied from another model)
            names = ", ".join(f"{C.CONFLICT_WORDS[t]} {n}" for t, n in clash)
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle(title)
            box.setIcon(QtWidgets.QMessageBox.Question)
            box.setText(f"This model has {names} under the same name as the copied objects, but different.")
            box.setInformativeText("Use this model's definitions (the pasted objects take its values), or bring "
                                   "the copied definitions in under new names (the pasted objects keep theirs)?")
            use = box.addButton("Use this model's", QtWidgets.QMessageBox.AcceptRole)
            ren = box.addButton("Bring in under new names", QtWidgets.QMessageBox.AcceptRole)
            box.addButton(QtWidgets.QMessageBox.Cancel)
            box.setDefaultButton(ren)
            box.exec()
            if box.clickedButton() not in (use, ren):
                return
            return "existing" if box.clickedButton() is use else "rename"

    @property
    def clipboard(self):
        return self.state.clipboard

    @clipboard.setter
    def clipboard(self, clip):
        self.state.clipboard = clip

    def edit_grid_at_joints(self):
        if not self._need("point"):
            return
        n = C.add_grid_lines_at_points(self.doc, list(self.state.points))
        self._info(f"Added {n} grid line(s)" if n else
                   "No grid line added - the selected joints are on grid lines already")

    def _selection_stories(self) -> List[str]:
        """The stories the selected frames / shells / joints / design strips are on."""
        m = self.doc.model
        f, a, p = self._sel()
        out = {m.frames[n].story for n in f if n in m.frames} | {m.areas[n].story for n in a if n in m.areas}
        if not out:
            out = {m.points[n].story for n in p if n in m.points}
        out |= {m.design_strips[n].story for n in getattr(self.state, "strips", ()) if n in m.design_strips}
        return [s for s in out if s in m.stories]

    def edit_replicate_tabs(self):
        if not self._need_any():
            return
        m = self.doc.model
        own = self._selection_stories()
        # a story takes the objects of its own tower: the list holds the stories of the
        # towers the selection is in (each tower's own Base carries no objects; the
        # selection's own story would only put copies on the originals)
        if m.multi_tower and own:
            tws = [t for t in m.towers if any(m.tower_of_story(st) == t for st in own)]
        elif m.multi_tower:
            tws = [m.default_tower() if self.doc.active_tower is None else self.doc.active_tower]
        else:
            tws = [None]
        targets, above, labels = [], [], {}
        for t in tws[::-1]:
            bottom_up = m.stories_of(t) if t is not None else m.stories_bottom_up()
            names = [s.name for s in bottom_up[1:] if s.name not in own][::-1]
            mine = [st for st in own if t is None or m.tower_of_story(st) == t]
            z_own = max((m.stories[st].elevation for st in mine), default=None)
            targets += names
            above += [n for n in names if z_own is None or m.stories[n].elevation > z_own]
            if len(tws) > 1:
                labels.update({n: f"{n}  ({t})" for n in names})
        def why_not(kind, v):
            """Why OK cannot make copies (the form stays open), or None."""
            if kind == "linear" and abs(v["dx"]) + abs(v["dy"]) + abs(v["dz"]) <= 1e-12:
                return "Give an offset (dx, dy or dz): with none the copies would lie on the originals."
            if kind == "radial" and abs(math.remainder(v["angle"], 360.0)) <= 1e-9:
                return "Give an angle that is not 0 or a whole turn: the copies would lie on the originals."
            if kind == "radial":  # a copy that comes round onto the originals (90 deg x 4)
                k = next((k for k in range(1, int(v["n"]) + 1)
                          if abs(math.remainder(k * v["angle"], 360.0)) <= 1e-6), None)
                if k is not None and QtWidgets.QMessageBox.question(
                        self, "Replicate", f"Copy {k} of {int(v['n'])} comes round onto the originals "
                        f"({k} x {v['angle']:g} deg = a whole turn): it would lie on them and double their "
                        f"stiffness and loads.\n\nMake the copies anyway?  (No: change the number - "
                        f"{k - 1} copies make a full ring.)",
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                        QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                    return ""
            if kind == "story" and not v["stories"]:
                return "Tick the stories to copy to."
            if kind == "story" and not own:
                return "The selected objects are not on a story: use the Linear tab (dz) instead."
            return None

        # mirror copies: Edit > Mirror (MM) draws the axis in the window
        d = TabbedFormDialog("Array / Replicate to Stories", [
            # (lengths in the display units of coordinates, shown by each field)
            ("linear", "Linear", [("dx", "dx", 0.0, {"item": "coordinates"}),
                                  ("dy", "dy", 0.0, {"item": "coordinates"}),
                                  ("dz", "dz", 0.0, {"item": "coordinates"}),
                                  ("n", "Number", 1, {"min": 1, "max": 1000})]),
            ("radial", "Radial", [("cx", "Rotate about point  X", 0.0, {"item": "coordinates"}),
                                  ("cy", "Y", 0.0, {"item": "coordinates"}),
                                  ("angle", "Angle (deg)", 90.0), ("n", "Number", 1, {"min": 1, "max": 360})]),
            ("story", "Story", [("stories", "Copy to stories" + (f" (from {', '.join(own)})" if own else "")
                                 + (" - each object to the stories of its own tower" if len(tws) > 1 else ""),
                                 above, {"checks": targets, "labels": labels})]),
        ], self, extra=[("delete", "Delete original objects", False)], validate=why_not)
        if not d.exec():
            return
        kind, v = d.result_values()
        sel = self._sel()
        strips = sorted(self.state.strips)
        if kind == "story":
            from .tools import replicate_to_stories
            base = None
            # several stories of one tower: what "copy to L3" means is the user's choice (a
            # selection in several towers goes object by object: a block cannot cross towers)
            if len(own) > 1 and len(tws) == 1:
                each = "Each object onto the ticked stories (at its height above its own story)"
                blocks = {f"As one block, {st} onto the ticked stories (the others keep their place above it)": st
                          for st in own}
                how = ask(self, "Replicate to Stories", [
                    ("how", f"The selection is on {', '.join(own)}", each, {"choices": [each] + list(blocks)})],
                    note="One block: every object moves by the same height, so objects of the upper stories "
                         "land above the ticked stories.")
                if not how:
                    return
                base = blocks.get(how["how"])
            made = self._try("Replicate", lambda: replicate_to_stories(self.doc, *sel, v["stories"],
                                                                       delete_original=v.get("delete", False),
                                                                       strips=strips, base_story=base,
                                                                       panels=self._free_panels()))
        else:
            if kind == "linear":
                T, rev = C.linear_transforms(v["dx"], v["dy"], v["dz"], v["n"]), False
            else:
                T, rev = C.radial_transforms(v["cx"], v["cy"], v["angle"], v["n"]), False
            made = self._try("Replicate", lambda: C.replicate_transform(self.doc, *sel, T, reverse_areas=rev,
                                                                        delete_original=v.get("delete", False),
                                                                        strips=strips, panels=self._free_panels()))
        if made is None:
            return
        if not made:
            return QtWidgets.QMessageBox.information(
                self, "Replicate", "Nothing was made from the selection.")
        self._info(f"Replicate: created {len(made)} object(s)")

    def edit_merge_joints(self):
        if not self._need("point"):
            return
        v = ask(self, "Merge Selected Joints", [("tol", "Merge tolerance", 10 * self.doc.model.options.merge_tolerance,
                                                 {"item": "coordinates"})])
        if v:
            n = C.merge_joints(self.doc, list(self.state.points), v["tol"])
            self.state.clear_selection()
            self._info(f"Merged {n} joint(s)")

    def edit_join_frames(self):
        if not self._need("frame"):
            return
        sel = list(self.state.frames)
        joined = C.join_frames(self.doc, sel)
        self.state.set_selection([f for f in sel if f in self.doc.model.frames])
        problems = getattr(C.join_frames, "last_problems", [])
        if joined and not problems:
            return self._info(f"Joined {len(joined)} frame(s)")
        if not joined and not getattr(C.join_frames, "last_pairs", 0):
            text = ("Nothing to join: no two of the selected frames continue each other in a straight line "
                    "(they must share an end joint and lie on one line). Select the pieces of one member.")
        else:
            text = (f"Joined {len(joined)} frame(s).\n\nNot joined:\n" + "\n".join("- " + p for p in problems[:12])
                    + ("\n..." if len(problems) > 12 else ""))
        QtWidgets.QMessageBox.information(self, "Join Frames", text)

    def edit_reverse_frames(self):
        """Edit > Edit Frames > Reverse Frame Connectivity: swap ends i and j.  The
        frame ends (i / j and an arrow i -> j) are switched on in every window so the
        new direction shows; Set Display Options > Frame ends turns them off."""
        if not self._need("frame"):
            return
        n = C.reverse_frames(self.doc, list(self.state.frames))
        views = getattr(self, "views", None)
        if views is not None and hasattr(views, "set_option_all"):
            views.set_option_all("frame_ends", True)
        self._info(f"Reversed {n} frame(s) - Start / End shown (View > Set Display Options > Frame Start / End)")

    def edit_divide_shells(self):
        """Edit > Edit Shells > Divide Shells: equal pieces n1 x n2, a largest piece size,
        or along frames drawn on the shell, grid lines and story levels (like Divide Frames)."""
        if not self._need("area"):
            return
        from . import shell_divide as SD
        from .divide_dialog import DivideShellsDialog
        m = self.doc.model
        areas = [n for n in self.state.areas if n in m.areas and m.areas[n].type != "Opening"]
        sel_frames = list(self.state.frames)
        d = DivideShellsDialog(10 * m.options.merge_tolerance, self, model=m)
        d.set_preview(lambda kind, v: SD.preview_2d(m, SD.pieces_for(m, areas[:200], kind, v, sel_frames)))
        if not d.exec():
            return
        kind, v = d.choice()
        if kind == "cross" and v["grids"] and v["grid_which"] not in ("shown", "all") and not v["grid_which"]:
            return QtWidgets.QMessageBox.information(self, "Divide Shells", "No grid line was chosen.")
        pieces = SD.pieces_for(m, areas, kind, v, sel_frames)
        n_div = sum(1 for ps in pieces.values() if len(ps) > 1)
        if not n_div:
            return QtWidgets.QMessageBox.information(
                self, "Divide Shells", "Nothing to divide: no cut runs right across the selected shells"
                + (" (a frame cuts a shell only where it lies on the shell and runs across it)."
                   if kind == "cross" and v["frames"] else "."))
        made = self._try("Divide Shells", lambda: SD.divide(self.doc, pieces))
        if made is None:  # (refused - it said "divided into 0 pieces" and let go of the selection)
            return
        self.state.set_selection(areas=[n for n in made if n in self.doc.model.areas])
        self._info(f"Divide Shells: {n_div} shell(s) divided into {len(made)} piece(s)")

    def _shell_edit_done(self, title: str, done: list, notes: list, what: str):
        if done:
            self.state.set_selection(areas=[n for n in done if n in self.doc.model.areas])
        self._info(f"{title}: {what}" + (f" ({len(notes)} skipped)" if notes else ""))
        if notes:
            more = f"\n... and {len(notes) - 20} more" if len(notes) > 20 else ""
            QtWidgets.QMessageBox.information(self, title, "\n".join(notes[:20]) + more)

    def edit_merge_shells(self):
        if not self._need("area"):
            return
        from . import shell_edit as SE
        done, notes = SE.merge_shells(self.doc, list(self.state.areas))
        self._shell_edit_done("Merge Shells", done, notes,
                              f"merged into {', '.join(done)}" if done else "nothing merged")

    def edit_expand_shells(self):
        if not self._need("area"):
            return
        v = ask(self, "Expand/Shrink Shells", [("offset", "Offset all edges by", 0.1, {"item": "coordinates"})],
                note="Positive expands, negative shrinks.  Neighbouring objects are not changed.")
        if not v:
            return
        from . import shell_edit as SE
        done, notes = SE.expand_shells(self.doc, list(self.state.areas), v["offset"])
        self._shell_edit_done("Expand/Shrink Shells", done, notes, f"{len(done)} shell(s) changed")

    def edit_split_edge(self):
        """Edit > Edit Shells > Split Shell Edge: joints added on the edges of the selected
        shells (the shape stays) - at the selected joints / every joint on an edge, or
        each edge into equal parts / parts no longer than a length."""
        if not self._need("area"):
            return
        sel_j = [p for p in self.state.points if p in self.doc.model.points]
        modes = ["At the selected joints on the edges" if sel_j else "At every joint lying on an edge",
                 "Each edge into equal parts", "Each edge into parts no longer than"]
        v = ask(self, "Split Shell Edge", [
            ("mode", "Add joints", modes[0], {"choices": modes}),
            ("parts", "Equal parts", 2),
            ("length", "Largest part", 1.0, {"item": "coordinates"})],
            note="The shells keep their shape: the new joints are corners on straight edges "
                 "(to connect a beam or a neighbouring shell at mid-edge).")
        if not v:
            return
        from . import shell_edit as SE
        k = modes.index(v["mode"])
        mode = SE.SPLIT_MODES[k]
        value = v["parts"] if k == 1 else v["length"]
        done, notes = SE.split_edges(self.doc, list(self.state.areas), mode, value, sel_j)
        self._shell_edit_done("Split Shell Edge", done, notes, f"{len(done)} shell(s) changed")

    def edit_remove_shell_joints(self):
        """Edit > Edit Shells > Remove Joints From Shells: the selected joints taken out of
        the selected shells (none selected: every shell using them)."""
        m = self.doc.model
        joints = [p for p in self.state.points if p in m.points]
        if not joints:
            return QtWidgets.QMessageBox.information(
                self, "Remove Joints From Shells", "Select the joints to take out (and the shells, "
                "or none for every shell using them).")
        from . import shell_edit as SE
        done, notes = SE.remove_joints(self.doc, list(self.state.areas), joints)
        if not done and notes:
            return QtWidgets.QMessageBox.information(self, "Remove Joints From Shells", "\n".join(notes[:12]))
        self._shell_edit_done("Remove Joints From Shells", done, notes, f"{len(done)} shell(s) changed")

    def edit_divide_for_openings(self):
        if not self._need("area"):
            return
        from . import shell_edit as SE
        done, notes = SE.divide_for_openings(self.doc, list(self.state.areas))
        self._shell_edit_done("Divide Walls for Openings", done, notes, f"{len(done)} piece(s)")

    def edit_reverse_wall(self):
        if not self._need("area"):
            return
        m = self.doc.model
        chosen = [n for n in self.state.areas if n in m.areas]
        # walls only (the command's name): a floor or ramp selected with them keeps its axes -
        # its local 3 turned down would turn its normal loads and its top / bottom
        walls = [n for n in chosen if m.areas[n].type == "Wall"]
        others = len(chosen) - len(walls)
        if not walls:
            return self._info("Reverse Wall Local 3 Axis: no wall selected - the command turns walls only"
                              + (f" ({others} other shell(s) left as they are)" if others else ""))
        C.reverse_area_axis(self.doc, walls)
        views = getattr(self, "views", None)
        if views is not None and hasattr(views, "set_option_all"):
            views.set_option_all("area_local_axes", True)
        self._info(f"Reversed the local axis 3 of {len(walls)} wall(s)"
                   + (f" - {others} floor / ramp / other shell(s) selected with them left as they are" if others else "")
                   + " - shell local axes shown (View > Set Display Options > Shell local axes)")

    # ------------------------------------------------------- design strips
    def _show_strips(self):
        """The strip commands show the strips in every window (Display Options)."""
        views = getattr(self, "views", None)
        if views is not None and hasattr(views, "set_option_all"):
            views.set_option_all("design_strips", True)

    def _strip_report(self, title: str, rep, what: str):
        lines = [what] + [f"- {n}" for n in rep.notes]
        if rep.warnings:
            lines += ["", "Check:"] + [f"- {w}" for w in rep.warnings]
        text = "\n".join(lines)
        for w in rep.warnings:
            self.logger.log(f"{title}: {w}") if hasattr(self, "logger") else None
        box = QtWidgets.QMessageBox.warning if rep.warnings else QtWidgets.QMessageBox.information
        box(self, title, text)

    def _plan_story(self) -> Optional[str]:
        vp = getattr(self, "viewport", None)
        c = getattr(vp, "config", None)
        if c is not None and c.kind == "plan" and c.story in self.doc.model.stories:
            return c.story
        return None

    def edit_auto_strips(self):
        """Edit > Add/Edit Design Strips > Auto Design Strips: the strips of the chosen
        stories laid out from their supports (design data: the results are kept)."""
        from .strip_dialog import AutoStripsDialog
        from .strip_commands import auto_strips
        d = AutoStripsDialog(self.doc.model, self._plan_story(), self)
        if not d.exec():
            return
        stories, opt = d.chosen_stories(), d.options()
        bar = QtWidgets.QProgressDialog("Laying out the design strips ...", "Cancel", 0, max(len(stories), 1), self)
        bar.setWindowTitle("Auto Design Strips")
        bar.setWindowModality(QtCore.Qt.WindowModal)
        bar.setMinimumDuration(400)

        def progress(k, n, st):
            bar.setMaximum(max(n, 1))
            bar.setValue(k)
            if st:
                bar.setLabelText(f"Laying out the design strips: {st}  ({k + 1} of {n})")
            QtWidgets.QApplication.processEvents()
            return not bar.wasCanceled()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            rep = auto_strips(self.doc, stories, opt, progress=progress)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            retire(bar)
        if rep.cancelled:
            self.statusBar().showMessage("Auto Design Strips cancelled - nothing was changed", 6000)
            return
        self._show_strips()
        made = sum(rep.made.values())
        what = (f"{made} design strip(s) made on {len(rep.made)} story(ies)" if made else "No strip was made") + \
            (f"; {rep.removed} earlier strip(s) replaced" if rep.removed else "")
        self._strip_report("Auto Design Strips", rep, what)

    def edit_auto_strip_widths(self):
        """Edit > Add/Edit Design Strips > Auto Strip Widths."""
        from .strip_dialog import AutoWidthsDialog
        from .strip_commands import auto_widths
        d = AutoWidthsDialog(self.doc.model, self._plan_story(), sorted(getattr(self.state, "strips", ())), self)
        if not d.exec():
            return
        rep = auto_widths(self.doc, d.chosen_stories(), d.names(), d.middle.isChecked())
        self._show_strips()
        n = sum(rep.made.values())
        self._strip_report("Auto Strip Widths", rep, f"Widths of {n} column strip(s) worked out again" +
                           (f"; {rep.removed} middle strip(s) made again" if rep.removed else ""))

    def edit_relabel(self):
        """Edit > Auto Relabel All: the label rules (prefixes, start corner, order,
        per story ...) with a preview, then every object labelled by them."""
        from .label_dialog import AutoRelabelDialog
        d = AutoRelabelDialog(self.doc, self)
        if d.exec():
            self.statusBar().showMessage(f"Auto Relabel All: {getattr(d, 'count', 0)} object(s) labelled", 6000)

    def edit_change_labels(self):
        """Edit > Change Labels: new labels for the selected objects (a numbering or typed);
        labels are names only - the analysis results stay."""
        st = self.state
        strips = sorted(getattr(st, "strips", ()))
        if not (st.frames or st.areas or st.points or strips):
            self._wait_for("any", 1)  # (select, then Enter / right-click runs the command)
            return
        from .label_dialog import ChangeLabelsDialog
        d = ChangeLabelsDialog(self.doc, {"frame": sorted(st.frames), "area": sorted(st.areas),
                                          "point": sorted(st.points), "strip": strips}, self)
        if d.kind.count() == 0:
            QtWidgets.QMessageBox.information(self, "Change Labels", "Select the objects to label first.")
            return
        if d.exec() and getattr(d, "changed", 0):
            self.statusBar().showMessage(f"Change Labels: {d.changed} label(s) changed", 6000)

    # --------------------------------------------------------------- View
    def view_set_plan(self):
        stories = [s.name for s in self.doc.model.stories_bottom_up()][::-1]
        if not stories:
            return self._info("No stories yet - Edit > Edit Stories and Grid Systems adds them")
        cur = self.viewport.config.story if self.viewport.config.story in stories else stories[0]
        v = ask(self, "Set Plan View", [("story", "Plan view at", cur, {"choices": stories})])
        if v:
            self.viewport.set_view("plan", story=v["story"])

    def view_set_elevation(self):
        from ..model.grids import global_ordinate
        m = self.doc.model
        found = [(g, global_ordinate(m, g)) for g in m.grid_lines if g.direction in ("X", "Y")]
        found = [(g, v) for g, v in found if v is not None]
        if not found:
            return self._info("No grid lines yet - Edit > Edit Stories and Grid Systems adds them "
                              "(an elevation is shown along a grid line)")
        # a name two systems use (two towers' "A"): each line told apart by its system and
        # where it is - as the window names it ("A [Shifted]"), never the first of the name
        count: dict = {}
        for g, _v in found:
            count[(g.name, g.direction)] = count.get((g.name, g.direction), 0) + 1
        lines, labels = [], []
        try:
            from ..display_units import DisplayUnits
            k = DisplayUnits.of(m).factor("coordinates")
        except Exception:  # (shown in the model's units)
            k = 1.0
        for g, v in found:
            key = g.name if count[(g.name, g.direction)] == 1 else f"{g.name} [{g.system}]"
            lines.append((key, g.direction))
            labels.append(f"{key}  ({'Y-Z' if g.direction == 'X' else 'X-Z'} plane, "
                          f"{g.direction} = {v * k:g})")
        cfg = self.viewport.config  # (an elevation window: the grid line it shows first)
        cur = next((lb for lb, (n, d) in zip(labels, lines) if cfg.kind in ("xz", "yz") and n == cfg.grid), labels[0])
        v = ask(self, "Set Elevation View", [("grid", "Elevation at grid line", cur, {"choices": labels})])
        if v:
            name, d = lines[labels.index(v["grid"])]
            self.viewport.set_view("yz" if d == "X" else "xz", grid=name)

    def view_refresh_all(self):
        """View > Refresh All Windows (the one refresh since 2026-12-02): every window's
        picture made again - those on screen now, the others when they are shown."""
        for vp in self.views.viewports:
            vp.refresh()  # the windows not on screen when they are shown again
        self._info("All windows drawn again")

    # ------------------------------------------------------------- Define
    def define_shell_sections(self):
        self._define("shell_sections", "Slab / Wall Sections", dialogs.shell_section_factory)

    def define_deck_sections(self):
        """Define > Deck / Precast Sections: metal deck with concrete, hollow core, solid plank,
        double-T - from a catalog (country, company) or typed in."""
        from .deck_dialog import DeckSectionsDialog
        DeckSectionsDialog(self.doc, self).exec()

    def concrete_interaction(self):
        """Design > Concrete Frame Design > Interaction Diagram: the P-M capacity of the selected
        columns (all the columns with bars when none is selected) and, after an analysis, the
        forces of the load combinations on it."""
        from ..model.column_rebar import own_bars
        from .interaction_dialog import InteractionDialog
        m = self.doc.model
        cols = [n for n, f in m.frames.items() if f.type == "Column" and own_bars(f) is not None]
        if not cols:
            return QtWidgets.QMessageBox.information(
                self, "Interaction Diagram", "No column has bars yet (Detailing > Add/Edit "
                "Column Rebar).")
        # (2026-12-16, owner's ask) columns only: a beam, brace or floor picked is not drawn as if it
        # had a P-M diagram - left out and told; nothing but those picked: not opened
        frames = [n for n in self.state.frames if n in m.frames]
        areas = [n for n in self.state.areas if n in m.areas]
        sel = [n for n in frames if n in cols]
        others = []
        for kind, k in (("beam", sum(1 for n in frames if m.frames[n].type == "Beam")),
                        ("brace / other frame", sum(1 for n in frames if m.frames[n].type not in ("Beam", "Column"))),
                        ("column without bars", sum(1 for n in frames if m.frames[n].type == "Column" and n not in cols)),
                        ("floor / wall", len(areas))):
            if k:
                others.append(f"{k} {kind}{'' if k == 1 else '(s)'}")
        if others and not sel:
            return QtWidgets.QMessageBox.information(
                self, "Interaction Diagram", "The interaction diagram (P-M) is for columns with bars. The "
                f"selection has none ({', '.join(others)}).\n\nSelect columns, or nothing for all the columns "
                "with bars.")
        if others:
            self._info(f"Interaction Diagram: columns only - left out {', '.join(others)}")
        InteractionDialog(m, sel or cols, getattr(self.doc, "results", None), self, doc=self.doc).exec()

    def design_deck_check(self):
        """Design > Deck / Precast Floor Check: the superimposed load on each panel span against
        the product's table (needs no analysis)."""
        from .deck_check_dialog import DeckCheckDialog
        DeckCheckDialog(self.doc.model, self, doc=self.doc).exec()

    def define_groups(self):
        """Define > Group Definitions: the list of groups (not modal: pick objects meanwhile)."""
        from .group_dialog import GroupsDialog
        d = getattr(self, "_groups_dialog", None)
        try:
            if d is None or not d.isVisible():
                d = None
        except RuntimeError:  # (closed: deleted)
            d = None
        if d is None:
            d = self._groups_dialog = GroupsDialog(self.doc, self.state, self)
        d.show()
        d.raise_()
        return d

    def define_diaphragms(self):
        """Define > Diaphragms: rigid or semi-rigid, one list (rename, delete)."""
        self._define("diaphragms", "Diaphragms", dialogs.diaphragm_factory)

    def define_modal_cases(self):
        """Define > Modal Cases: the modal cases of the model (they are in Define > Load Cases too)."""
        from ..model.loads import ModalCase
        self._define("load_cases", "Modal Cases", dialogs.modal_case_factory, only=ModalCase)

    def define_mass_source(self):
        from .dialogs import MassSourceDialog
        m = self.doc.model
        ms = next(iter(m.mass_sources.values()))
        d = MassSourceDialog(m, ms, self)
        if not d.exec():
            return
        v = d.values()
        loads = v["patterns"]
        same = (v["element"], v["added"], v["lateral"], v["vertical"], v["lump"]) == \
            (ms.include_element_mass, ms.include_added_mass, ms.include_lateral, ms.include_vertical, ms.lump_at_stories)
        if same and loads == {k: float(x) for k, x in ms.load_patterns.items()}:
            return  # (OK with nothing changed: the model is not touched)

        def mutate(model):
            s = model.mass_sources[ms.name]
            s.include_element_mass, s.include_added_mass = v["element"], v["added"]
            s.include_lateral, s.include_vertical, s.lump_at_stories = v["lateral"], v["vertical"], v["lump"]
            s.load_patterns = loads

        self._try("Mass Source", lambda: self.doc.edit(mutate))

    def assign_panel_loads(self):
        """Assign > Panel Loads: edit the selected panel (or every panel one by one)."""
        names = list(self.state.panels) or list(self.doc.model.panel_loads)
        if not names:
            self.state.status.emit("Draw a load panel first (Draw Load Panel)")
            return
        for n in names:
            self.edit_panel_load(n)

    # --------------------------------------------------------------- Load
    def define_hinges(self):
        """Define > Nonlinear Hinges > Frame Hinges (20 Dec 2026)."""
        from .hinge_dialogs import HingeListDialog
        # (22 Dec 2026, as ETABS) a short list; each property in its own window
        HingeListDialog(self.doc, self, selected=list(self.state.frames)).exec()

    def assign_hinges(self):
        """Assign > Frame > Hinges: the hinges of the frames picked (Manual)."""
        from .hinge_dialogs import AssignHingesDialog
        frames = [f for f in self.state.frames if f in self.doc.model.frames]
        if not frames:
            QtWidgets.QMessageBox.information(self, "Hinges", "Select frames first.")
            return
        AssignHingesDialog(self.doc, frames, self).exec()

    def assign_wall_hinge(self):
        """Assign > Wall > Wall Hinge (22 Dec 2026): the walls picked become nonlinear in the nonlinear
        cases (model.nonlinear.WallHinge) - their bars are the walls' own (Detailing > Add/Edit Wall
        Rebar, 2026-12-22)."""
        from ..model.nonlinear import WallHinge

        kinds = {"Fiber": "Fiber P-M3 (one per wall object)", "PM3": "P-M3 hinges (ASCE 41-17 Table 10-19)",
                 "Layered": "Layered membrane (each element)"}
        bounds = ["Not confined", "Partial", "Confined"]
        shears = {"Elastic": "Elastic", "Table 10-20": "Nonlinear (ASCE 41-17 Table 10-20)"}

        def fields(a):
            wh = a.wall_hinge or WallHinge()
            return [("on", "Nonlinear wall", a.wall_hinge is not None),
                    ("kind", "Type", kinds.get(wh.kind, kinds["Fiber"]), {"choices": list(kinds.values())}),
                    ("lp", "Fiber hinge length (0 = 0.5 lw, not over the height)", float(wh.hinge_length),
                     {"item": "length"}),
                    ("boundary", "Boundary (ASCE 41-17 Table 10-19)", wh.boundary if wh.boundary in bounds
                     else bounds[0], {"choices": bounds}),
                    ("shear", "Shear (P-M3)", shears.get(getattr(wh, "shear", "Elastic"), shears["Elastic"]),
                     {"choices": list(shears.values())}),
                    ("-", "P-M3: expected / specified strength"),
                    ("fc_f", "f'c factor", float(getattr(wh, "fc_factor", 1.0) or 1.0)),
                    ("fy_f", "fy factor", float(getattr(wh, "fy_factor", 1.0) or 1.0))]

        def apply(names, v):
            walls = self._of_kind(names, "Wall")
            if not v["on"]:
                C.assign(self.doc, "area", walls, wall_hinge=None)
                return
            if float(v.get("fc_f") or 0) <= 0 or float(v.get("fy_f") or 0) <= 0:
                return "Strength factors must be more than zero."
            kind = next((k for k, t in kinds.items() if t == v.get("kind")), "Fiber")
            C.assign(self.doc, "area", walls, wall_hinge=WallHinge(
                kind=kind, boundary=v.get("boundary") or bounds[0], hinge_length=max(float(v.get("lp") or 0.0), 0.0),
                fc_factor=float(v["fc_f"]), fy_factor=float(v["fy_f"]),
                shear=next((k for k, t_ in shears.items() if t_ == v.get("shear")), "Elastic")))
            from ..model.wall_rebar import wall_bars
            bare = [n for n in walls if wall_bars(self.doc.model, self.doc.model.areas[n]) is None]
            if bare:
                return (f"Wall Hinge: assigned to {len(walls)} wall(s); no bars on {', '.join(bare[:4])}"
                        f"{' ...' if len(bare) > 4 else ''} - give them in Detailing > Add/Edit Wall Rebar")
        self.assign_form("wall.hinge", "Wall Hinge", ("area",), apply, fields=fields,
                         note="Used by the nonlinear cases. Bars: Detailing > Wall Rebar. Fiber and P-M3: "
                              "rectangular walls, each kept as one element. Layered: mesh finer in the height "
                              "where it yields.")

    def add_wall_rebar(self):
        """Detailing > Add/Edit Wall Rebar (2026-12-22): the bars of the walls picked - the web each way and
        the ends with or without boundary elements (model.wall_rebar.WallRebar); what breaks an ACI
        318-19 rule is told (the status line; all of it in Analyze > Check Model)."""
        from ..model.wall_rebar import BOUNDARY_TEXT, WallRebar, wall_bars, wall_rebar_problems, wall_stacks
        m = self.doc.model
        mats = [n for n, x in m.materials.items() if getattr(x, "type", "") in ("Rebar", "Steel") and x.fy] or [""]
        sizes = sorted(m.rebar_sizes, key=lambda n: m.rebar_sizes[n].diameter) or [""]
        btext = list(BOUNDARY_TEXT.values())

        def fields(a):
            r = wall_bars(m, a) or WallRebar(material=mats[0], size=sizes[0], h_size=sizes[0], be_size=sizes[0],
                                              tie_size=sizes[0])
            return [("on", "Wall bars", wall_bars(m, a) is not None or a.name == ""),
                    ("mat", "Bar material", r.material or mats[0], {"choices": mats}),
                    ("curtains", "Curtains", str(r.curtains), {"choices": ["1", "2"]}),
                    ("-", "Web (each curtain)"),
                    ("size", "Vertical bar", r.size or sizes[0], {"choices": sizes}),
                    ("spacing", "Vertical spacing", float(r.spacing), {"item": "section_dim"}),
                    ("h_size", "Horizontal bar", r.h_size or sizes[0], {"choices": sizes}),
                    ("h_spacing", "Horizontal spacing", float(r.h_spacing), {"item": "section_dim"}),
                    ("-", "Each end of the wall"),
                    ("boundary", "Boundary", BOUNDARY_TEXT.get(r.boundary, btext[0]), {"choices": btext}),
                    ("be_length", "Boundary length", float(r.be_length), {"item": "section_dim"}),
                    ("be_bars", "Boundary bars (each end)", int(r.be_bars)),
                    ("be_size", "Boundary bar", r.be_size or sizes[0], {"choices": sizes}),
                    ("tie_size", "Tie / hoop", r.tie_size or sizes[0], {"choices": sizes}),
                    ("tie_spacing", "Tie spacing", float(r.tie_spacing), {"item": "section_dim"}),
                    ("tie_legs", "Legs across the thickness (0 = one per bar pair)", int(r.tie_legs)),
                    ("cover", "Cover to ties (0 = project's column cover)", float(r.cover), {"item": "section_dim"})]

        def apply(names, v):
            walls = self._of_kind(names, "Wall")
            if not walls:
                return "Wall Rebar: pick walls"
            if not v["on"]:
                C.assign(self.doc, "area", walls, wall_rebar=None)
                return f"Wall Rebar: removed from {len(walls)} wall(s)"
            if float(v["spacing"] or 0) <= 0 or float(v["h_spacing"] or 0) <= 0:
                return "Spacing must be more than zero."
            b = next((k for k, t in BOUNDARY_TEXT.items() if t == v.get("boundary")), "None")
            n = int(round(v.get("be_bars") or 0))
            if b != "None" and (n <= 0 or float(v.get("be_length") or 0) <= 0):
                return "Give the boundary bars and length."
            if b != "None" and float(v.get("tie_spacing") or 0) <= 0:
                return "Give the tie spacing."
            r = WallRebar(material=v["mat"], size=v["size"], spacing=float(v["spacing"]), curtains=int(v["curtains"]),
                          h_size=v["h_size"], h_spacing=float(v["h_spacing"]), boundary=b,
                          be_length=float(v.get("be_length") or 0.0) if b != "None" else 0.0,
                          be_bars=max(n, 0) if b != "None" else 0, be_size=v["be_size"], tie_size=v["tie_size"],
                          tie_spacing=float(v.get("tie_spacing") or 0.1), tie_legs=max(int(v.get("tie_legs") or 0), 0),
                          cover=max(float(v.get("cover") or 0.0), 0.0))
            C.assign(self.doc, "area", walls, wall_rebar=r)
            stacks = wall_stacks(m)
            warn = [(w, msg) for w in walls for sev, msg in wall_rebar_problems(m, w, m.areas[w].wall_rebar, stacks)
                    if sev == "warning"]
            if warn:
                w, msg = warn[0]
                return (f"Wall Rebar: assigned to {len(walls)} wall(s) - {len(warn)} detailing warning(s), first: "
                        f"{w}: {msg} (all: Analyze > Check Model)")
            return f"Wall Rebar: assigned to {len(walls)} wall(s) - no detailing warnings"
        self.assign_form("wall.rebar", "Wall Rebar", ("area",), apply, fields=fields, of="Wall",
                         note="Checked to ACI 318-19 (Ch. 11; 18.10 when the project's seismic detailing is "
                              "Special). Boundary fields apply with a boundary.")

    def define_wall_hinges(self):
        """Define > Nonlinear Hinges > Wall Hinges: the walls with a wall hinge and their bars."""
        from ..model.wall_rebar import BOUNDARY_TEXT, wall_bars
        m = self.doc.model
        L = m.units.label("length")
        rows = []
        for n, a in m.areas.items():
            wh = getattr(a, "wall_hinge", None)
            if wh is None:
                continue
            r = wall_bars(m, a)
            if r is None:
                bars = "no bars (Detailing > Wall Rebar)"
            else:
                bars = f"{r.curtains} x {r.size} @ {r.spacing:g} {L} ({r.material})"
                if r.boundary != "None" and r.be_bars:
                    bars += f"; ends: {r.be_bars} {r.be_size} over {r.be_length:g} {L} ({BOUNDARY_TEXT[r.boundary]})"
            rows.append(f"{n}: {wh.kind}; {bars}; {wh.boundary}")
        text = "\n".join(rows) if rows else "No wall has a wall hinge. Use Assign > Wall > Wall Hinge."
        QtWidgets.QMessageBox.information(self, "Wall Hinges", text)

    def assign_auto_hinges(self):
        """Assign > Frame > Auto Hinges (DPT 1303-57): the beams and columns picked, or all of them;
        the nonlinear cases with them."""
        from .hinge_dialogs import AutoHingesDialog
        AutoHingesDialog(self.doc, self, selected=list(self.state.frames)).exec()

    def display_pushover(self):
        from .hinge_dialogs import PushoverCurveDialog
        if not self._need_results():
            return
        PushoverCurveDialog(self.doc, self).exec()

    def display_nl_summary(self):
        """Display > Nonlinear Case Summary (23 Dec 2026): what each nonlinear case was asked for and came to."""
        from .nl_summary_dialog import NonlinearSummaryDialog
        if self._need_results():
            NonlinearSummaryDialog(self.doc, self).exec()

    def display_hinge_results(self):
        from .hinge_dialogs import HingeResultsDialog
        if not self._need_results():
            return
        # (22 Dec 2026) beside the model window, which shows its case, step and colours
        def view(case):
            self.case_box.setCurrentText(case)
            self.mode_box.setValue(0)
            self.diagram_box.setCurrentText("None")
            self.act_deformed.setChecked(True)
            self._display_changed()
        retire(getattr(self, "_hinge_results_window", None))
        d = self._hinge_results_window = HingeResultsDialog(self.doc, self, on_view=view)
        d.setAttribute(QtCore.Qt.WA_DeleteOnClose, False)
        d.show()

    def follow_hinge(self, row, open_it: bool = False):
        """A hinge picked in a model window: its row, curve and values in Hinge Results - opened when asked to."""
        d = getattr(self, "_hinge_results_window", None)
        if d is None or not d.isVisible():
            if not open_it:
                return
            case = self.case_box.currentText()
            self.display_hinge_results()
            d = getattr(self, "_hinge_results_window", None)
            if d is None:
                return
            if d.case.findText(case) >= 0:
                d.case.setCurrentText(case)
        d.follow(row)

    def assign_deck_layout(self):
        """Assign > Slab > Deck / Precast Layout (2026-12-16, owner's ask): the direction the panels
        of the selected deck / precast floors span and how they are arranged; a beam selected with
        them is offered as the direction."""
        from .deck_layout_dialog import DeckLayoutDialog
        m = self.doc.model
        areas = [n for n in self.state.areas if n in m.areas and m.areas[n].section in m.shell_sections
                 and getattr(m.shell_sections[m.areas[n].section], "deck", None) is not None]
        if not areas:
            return QtWidgets.QMessageBox.information(
                self, "Deck / Precast Layout", "Select the deck / precast floors (and, for their direction, a beam).")
        beams = [n for n in self.state.frames if n in m.frames and m.frames[n].type == "Beam"]
        DeckLayoutDialog(self.doc, areas, beams, self).exec()

    def load_command(self, tool: str, **settings):
        """Start a load command (with preset form values)."""
        for k, v in settings.items():
            setattr(self.state.settings, k, v)
        self.state.set_tool(tool)

    def delete_loads_on_selection(self):
        """Load > Delete Loads on Selection: the loads of one pattern (or all) on the
        selected joints (forces, moments and prescribed displacements), frames, areas
        (their area-load panels) and panels."""
        m = self.doc.model
        st = self.state
        pts, frs, ars, pls = set(st.points), set(st.frames), set(st.areas), set(st.panels)
        if not (pts or frs or ars or pls):
            self.state.status.emit("Select the objects whose loads are to be deleted")
            return
        pats = sorted({ld.pattern for n in pts for ld in m.points[n].loads} |
                      {gd.pattern for n in pts for gd in m.points[n].ground_displacements} |
                      {ld.pattern for n in frs for ld in m.frames[n].loads} |
                      {c.pattern for p in m.panel_loads.values() if p.area in ars or p.name in pls for c in p.loads})
        if not pats:
            self.state.status.emit("The selection carries no loads")
            return
        choice, ok = QtWidgets.QInputDialog.getItem(self, "Delete Loads", "Load pattern:", ["(all patterns)"] + pats,
                                                    0, False)
        if not ok:
            return
        keep = (lambda pat: False) if choice == "(all patterns)" else (lambda pat: pat != choice)

        def mutate(model):
            for n in pts:
                model.points[n].loads = [ld for ld in model.points[n].loads if keep(ld.pattern)]
                # (a prescribed support displacement - a settlement - is a load of its pattern too)
                model.points[n].ground_displacements = [gd for gd in model.points[n].ground_displacements
                                                        if keep(gd.pattern)]
            for n in frs:
                model.frames[n].loads = [ld for ld in model.frames[n].loads if keep(ld.pattern)]
            for p in list(model.panel_loads.values()):
                if p.area in ars or p.name in pls:
                    p.loads = [c for c in p.loads if keep(c.pattern)]
                    if not p.loads and p.area:  # an area load with nothing left goes away
                        del model.panel_loads[p.name]

        self._try("Delete loads", lambda: self.doc.edit(mutate))

    def load_report(self):
        """Load > Load Panel / Area Load Report: per panel and pattern, the load
        applied and the load the members (frames / shells) carry."""
        from ..mesh.panel_loads import panel_loads_to_members
        m = self.doc.model
        try:
            _, _, rep = panel_loads_to_members(m)
        except Exception as exc:
            return QtWidgets.QMessageBox.warning(self, "Load report", str(exc))
        from ..display_units import DisplayUnits
        du = DisplayUnits.of(m)
        k, u = du.factor("force"), du.label("force")
        rep = {n: {pat: (app * k, car * k) for pat, (app, car) in per.items()} for n, per in rep.items()}
        lines = [f"{'Panel':<8} {'On':<10} {'Distribution':<13} {'Pattern':<12} {f'Applied [{u}]':>14} "
                 f"{f'Carried [{u}]':>14}"]
        totals = {}
        for name, per in rep.items():
            p = m.panel_loads[name]
            for pat, (app, car) in per.items():
                lines.append(f"{name:<8} {(p.area or 'polygon'):<10} {p.distribution:<13} {pat:<12} "
                             f"{app:>14.4g} {car:>14.4g}" + ("   <- not all carried" if abs(app - car) > 1e-3 * max(abs(app), 1e-9) else ""))
                t = totals.setdefault(pat, [0.0, 0.0])
                t[0] += app
                t[1] += car
        lines.append("")
        for pat, (app, car) in totals.items():
            lines.append(f"Total {pat}: applied {app:.6g} {u}, carried {car:.6g} {u}")
        box = QtWidgets.QDialog(self)
        box.setWindowTitle("Load Panel / Area Load Report")
        lay = QtWidgets.QVBoxLayout(box)
        txt = QtWidgets.QPlainTextEdit("\n".join(lines) if rep else "No load panels or area loads in the model.")
        txt.setReadOnly(True)
        txt.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        lay.addWidget(txt)
        box.resize(760, 420)
        box.show()
        old, self._load_report_dialog = getattr(self, "_load_report_dialog", None), box
        if old is not None:
            old.deleteLater()  # (one report at a time: the last one's window goes)

    # --------------------------------------------------------------- Draw
    def draw_snap_options(self):
        """Draw > Snap Options: the full form (stays open, Apply applies)."""
        from .snap_dialog import SnapOptionsDialog
        d = getattr(self, "_snap_dialog", None)
        if d is None or not d.isVisible():
            if d is not None:
                d.deleteLater()  # (the one closed before)
            d = SnapOptionsDialog(self.state.snap, self, unit=self.doc.model.units.label("length"))
            d.applied.connect(self.apply_snap_options)
            self._snap_dialog = d
        d.show()
        d.raise_()

    def apply_snap_options(self, options):
        self.state.set_snap_options(options)
        self._sync_snap_actions()
        if self.qsettings is not None:
            self.qsettings.setValue("draw/snap", options.to_json(self.doc.model.units.factor("length")))

    def toggle_snap_only(self, on=None):
        o = self.state.snap
        o.snap_only = (not o.snap_only) if on is None else bool(on)
        self.apply_snap_options(o)

    def _sync_snap_actions(self):
        o = self.state.snap
        for key, act in getattr(self, "snap_actions", {}).items():
            act.blockSignals(True)
            act.setChecked(o.snap_only if key == "snap_only" else o.osnap if key == "osnap" else o.enabled(key))
            act.blockSignals(False)

    # ------------------------------------------------------------- Select
    def select_by_property(self, mode: str, what: str):
        m = self.doc.model
        if what == "material":
            names, fn = list(m.materials), C.objects_with_material
        elif what == "frame_section":
            names, fn = list(m.frame_sections), C.objects_with_frame_section
        elif what.endswith("_spring"):
            kind = {"point": "point", "line": "frame", "area": "area"}[what.split("_")[0]]
            from ..model.springs import SPRING_TABLES
            names = list(getattr(m, SPRING_TABLES[kind]))
            fn = lambda model, n: C.objects_with_spring(model, kind, n)  # noqa: E731
        else:
            t = "Slab" if what == "slab_section" else "Wall"
            names = [s.name for s in m.shell_sections.values() if s.type == t]
            fn = C.objects_with_shell_section
        if not names:
            return QtWidgets.QMessageBox.information(self, "Select", "Nothing of that kind is defined.")
        d = dialogs.MultiChoiceDialog(("Select" if mode == "add" else "Deselect") + " by property", names, self)
        if d.exec():
            f, a, p = set(), set(), set()
            for n in d.values():
                ff, aa, pp = fn(m, n)
                f |= set(ff)
                a |= set(aa)
                p |= set(pp)
            self._select(mode, f, a, p)

    def select_by_pier(self, mode: str, spandrel: bool):
        m = self.doc.model
        attr = "spandrel" if spandrel else "pier"
        names = sorted({getattr(o, attr) for o in list(m.frames.values()) + list(m.areas.values())
                        if getattr(o, attr)})
        if not names:
            return QtWidgets.QMessageBox.information(self, "Select", f"No {attr} labels are assigned.")
        d = dialogs.MultiChoiceDialog(f"{'Select' if mode == 'add' else 'Deselect'} {attr} labels", names, self)
        if d.exec():
            f, a = set(), set()
            for n in d.values():
                ff, aa, _ = C.objects_with_pier(m, n, spandrel)
                f |= set(ff)
                a |= set(aa)
            self._select(mode, f, a)

    def select_by_label(self, mode: str, kind: str, unique: bool = False):
        what = {"point": "joint", "frame": "frame", "area": "shell"}[kind]
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Select by " + ("unique name" if unique else "label"),
            f"{what.title()} {'unique names' if unique else 'labels'} (comma separated):")
        if ok and text.strip():
            self._select(mode, *C.objects_with_label(self.doc.model, kind, text))

    def select_by_group(self, mode: str):
        m = self.doc.model
        if not m.groups:
            return QtWidgets.QMessageBox.information(self, "Select", "No groups are defined (Define > Group Definitions).")
        d = dialogs.MultiChoiceDialog("Select groups", list(m.groups), self)
        if d.exec():
            f, a, p = set(), set(), set()
            for g in d.values():
                ff, aa, pp = C.objects_in_group(m, g)
                f |= set(ff)
                a |= set(aa)
                p |= set(pp)
            self._select(mode, f, a, p)

    def select_by_stories(self, mode: str):
        m = self.doc.model
        d = dialogs.MultiChoiceDialog("Select stories", [s.name for s in m.stories_bottom_up()][::-1], self)
        if d.exec():
            st = set(d.values())
            self._select(mode, [f.name for f in m.frames.values() if f.story in st],
                         [a.name for a in m.areas.values() if a.story in st],
                         [p.name for p in m.points.values() if p.story in st])

    # ------------------------------------------------------------- Assign
    def _first(self, kind: str):
        table = {"point": "points", "frame": "frames", "area": "areas"}[kind]
        names = {"point": self.state.points, "frame": self.state.frames, "area": self.state.areas}[kind]
        return getattr(self.doc.model, table)[sorted(names)[0]]

    def _names(self, kind: str) -> List[str]:
        return list({"point": self.state.points, "frame": self.state.frames, "area": self.state.areas}[kind])

    def assign_form(self, key: str, title: str, picks, apply, fields=None, widget=None, note=None, of: str = "",
                    state=None):
        """Start an Assign command (see tools.AssignFormTool): its form opens at once in a
        window of its own, with the values of the objects selected before; pick / unpick
        objects in the model; Apply assigns and keeps the window, OK / Enter assigns and
        closes, Cancel closes without assigning.  ``of``: Slab / Floor / Wall - the picked shells
        the command changes (their values are the ones shown); ``state(obj)``: what a ``widget``
        form sets, to tell when the picked objects differ."""
        from .tools import AssignFormTool, AssignSpec
        if getattr(self, "_pending_assign", None) is not None:
            self.cancel_pending_assign()
        only = None
        if of in ("Slab", "Floor", "Wall"):
            def only(n):
                a = self.doc.model.areas.get(n)
                return a is not None and (a.type == "Wall") == (of == "Wall")
        spec = AssignSpec(key, title, tuple(picks), apply, fields=fields, widget=widget, note=note, only=only,
                          state=state)
        self.state.start_tool(lambda: AssignFormTool(self.doc, self.state.settings, spec))

    # the unit of an object value (shown with the number to type)
    _ATTR_QUANTITY = {"mass_per_length": "mass_per_length", "mass_per_area": "mass_per_area",
                      "spring": "weight_per_volume"}

    def _assign_number(self, kind: str, attr: str, title: str, label: str, of: str = ""):
        q = self._ATTR_QUANTITY.get(attr)
        if q:
            label = f"{label.split(' (')[0]} [{self.doc.model.units.shown(q)}]"
        self.assign_form(f"{kind}.{attr}.{of}", title, (kind,),
                         lambda names, v: C.assign(self.doc, kind, self._of_kind(names, of), **{attr: v["v"]}),
                         fields=lambda o: [("v", label, float(getattr(o, attr) or 0.0))], of=of)

    def _assign_angle(self, kind: str, of: str = ""):
        what = "Frame" if kind == "frame" else (of or "Shell")
        axis = 1 if kind == "frame" else 3
        self.assign_form(f"{kind}.angle.{of}", what + " Local Axes", (kind,),
                         lambda names, v: C.assign(self.doc, kind, self._of_kind(names, of), angle=v["angle"]),
                         fields=lambda o: [("angle", f"Rotate local axes about axis {axis} by [deg]",
                                            float(o.angle))], of=of)

    def _assign_label(self, kind: str, attr: str, of: str = ""):
        self.assign_form(f"{kind}.{attr}.{of}", f"{attr.title()} Label", (kind,),
                         lambda names, v: C.assign(self.doc, kind, self._of_kind(names, of),
                                                   **{attr: v["label"].strip() or None}),
                         fields=lambda o: [("label", f"{attr.title()} label (blank = none)",
                                            str(getattr(o, attr) or ""))], of=of)

    def define_springs(self, kind: str):
        """Define > Spring Properties: Point / Line / Area Springs, Soil Profiles."""
        from .spring_dialogs import SpringListDialog
        SpringListDialog(self.doc, kind, self).exec()

    NO_SPRING = "None"

    def _spring_field(self, kind: str, obj):
        """The Property row of the Assign > ... Springs forms: the properties there are, with Define... beside it."""
        from ..model.springs import SPRING_TABLES
        table = SPRING_TABLES[kind]

        def define(combo):
            from .spring_dialogs import SpringListDialog
            before, cur = set(getattr(self.doc.model, table)), combo.currentText()
            d = SpringListDialog(self.doc, kind, self, select=cur, use=True)
            if not d.exec():
                return
            names = list(getattr(self.doc.model, table))
            renamed = {was: now for now, was in d.draft.origin[kind].items()}
            new = [n for n in names if n not in before and n not in renamed.values()]
            want = d.used or (new[0] if len(new) == 1 else None)
            varies = combo.count() > 0 and combo.itemText(0).startswith("(")  # (the picked objects differ: it stays first)
            while combo.count() > varies:
                combo.removeItem(combo.count() - 1)
            combo.addItems([self.NO_SPRING] + names)
            if want in names:
                combo.setCurrentText(want)
                combo.activated.emit(combo.currentIndex())  # (chosen: no longer "varies")
            elif not varies:
                combo.setCurrentText(renamed.get(cur, cur) if renamed.get(cur, cur) in names else self.NO_SPRING)
            else:
                combo.setCurrentIndex(0)

        def says(name: str) -> str:
            from .spring_dialogs import details
            p = getattr(self.doc.model, table).get(name)
            return details(kind, p, self.doc.model.units, self.doc.model.link_properties) if p is not None else ""
        return ("prop", "Property", obj.spring_property or self.NO_SPRING,
                {"choices": [self.NO_SPRING] + list(getattr(self.doc.model, table)), "button": ("Define...", define), "says": says})

    def _spring_of(self, kind: str, v) -> Optional[str]:
        """The property chosen (None: none); refused when it is not there any more."""
        from ..model.springs import SPRING_TABLES
        name = v["prop"]
        if name in (None, "", self.NO_SPRING):
            return None
        if name not in getattr(self.doc.model, SPRING_TABLES[kind]):
            raise ModelError("UNKNOWN_SPRING_PROPERTY", f"{name} is not defined any more: choose another property.")
        return name

    def _assign_springs(self, kind: str, key: str, title: str, of: str = ""):
        """(24 Dec 2026, owner's choice) Assign > ... Springs: a property is chosen, its values are in Define.  Values an
        object still holds itself (frames of an import, joints on turned axes) are named, kept unless unticked."""
        from ..model.springs import clear_own_values, own_values
        table = {"point": "points", "frame": "frames", "area": "areas"}[kind]

        def fields(o):
            own = own_values(kind, o)
            return [self._spring_field(kind, o)] + ([("keep", "Keep the values given on the object itself too: "
                                                     + ", ".join(f"{v:.6g}" for v in own), True)] if own else [])

        def apply(names, v):
            names, name = (self._of_kind(names, of) if of else list(names)), self._spring_of(kind, v)

            def mutate(m):
                for n in names:
                    o = getattr(m, table).get(n)
                    if o is not None:
                        o.spring_property = name
                        if v.get("keep") is False:
                            clear_own_values(kind, o)
            C.checked_edit(self.doc, mutate, f"assign {title.lower()}")
        self.assign_form(key, title, (kind,), apply, fields=fields, of=of)

    def assign_line_springs(self):
        self._assign_springs("frame", "frame.line_springs", "Frame Line Springs")

    def assign_area_springs(self, of: str):
        self._assign_springs("area", f"area.spring.{of}", f"{of} Area Springs", of)

    def assign_point_springs(self):
        self._assign_springs("point", "point.springs", "Joint Springs")

    def assign_point_mass(self):
        mu = self.doc.model.units.shown("mass")
        mi = f"{mu}·{self.doc.model.units.shown('length')}²"
        self.assign_form("point.mass", "Joint Additional Mass", ("point",),
                         lambda names, v: C.assign(self.doc, "point", names, mass=(v["ux"], v["uy"], v["uz"]),
                                                   rotational_mass=(v["rx"], v["ry"], v["rz"])),
                         fields=lambda p: [
                             ("ux", f"Mass UX  [{mu}]", float(p.mass[0])), ("uy", f"Mass UY  [{mu}]", float(p.mass[1])),
                             ("uz", f"Mass UZ  [{mu}]", float(p.mass[2])),
                             ("rx", f"Mass moment RX  [{mi}]", float(p.rotational_mass[0])),
                             ("ry", f"Mass moment RY  [{mi}]", float(p.rotational_mass[1])),
                             ("rz", f"Mass moment RZ  [{mi}]", float(p.rotational_mass[2]))])

    def define_rebar_sizes(self):
        """Define > Reinforcing Bar Sizes: the project's bar sizes, with the
        standards' catalogs and CSV import / export."""
        from .rebar_manager import RebarSizesDialog
        RebarSizesDialog(self.doc, self).exec()

    def define_frame_sections(self):
        """Define > Frame Sections: the section manager (Add / Copy / Modify /
        Delete, drawing and properties of the selected section)."""
        from .section_manager import FrameSectionsDialog
        FrameSectionsDialog(self.doc, self).exec()

    def assign_frame_modifiers(self):
        from ..model.properties import FrameModifiers
        names_ = ("A", "As2", "As3", "J", "I22", "I33", "mass", "weight")
        labels = ("Cross-section (axial) area", "Shear area in 2 direction", "Shear area in 3 direction",
                  "Torsional constant", "Moment of inertia about 2 axis", "Moment of inertia about 3 axis",
                  "Mass", "Weight")

        def fields(f):
            cur = f.modifiers or FrameModifiers()
            return [(n, f"{l} [x section value]", float(getattr(cur, n))) for n, l in zip(names_, labels)]
        self.assign_form("frame.modifiers", "Frame Property/Stiffness Modifiers", ("frame",),
                         lambda names, v: C.assign(self.doc, "frame", names, modifiers=FrameModifiers(**v)),
                         fields=fields)

    def assign_shell_modifiers(self, kind: str = "Shell"):
        """Stiffness modifiers of the selected slabs / walls, and the other modifiers of
        the lateral load cases (stiffness set "lateral": a post-tensioned flat slab that
        is to take no part in the lateral system - Define > Load Cases: Stiffness)."""
        from ..model.properties import ShellModifiers
        keys = ("f11", "f22", "f12", "m11", "m22", "m12", "v13", "v23", "mass", "weight")
        stiff = keys[:8]

        def label(n):
            return {"mass": "Mass", "weight": "Weight"}.get(
                n, f"{n[0].upper()}{n[1:]} {'membrane' if n[0] == 'f' else 'bending' if n[0] == 'm' else 'shear'}")

        def fields(a):
            cur = a.modifiers or ShellModifiers()
            lat = a.lateral_modifiers
            out = [(n, label(n) + " [x section value]", float(getattr(cur, n))) for n in keys]
            out.append(("-", "Lateral load cases (earthquake, wind, modal, spectrum)"))
            out.append(("lat_on", "Other stiffness in the lateral cases", lat is not None))
            src = lat or cur
            out += [(f"lat_{n}", label(n) + " [x section value]", float(getattr(src, n))) for n in stiff]
            return out

        def apply(names, v):
            mods = ShellModifiers(**{n: v[n] for n in keys})
            lat = None
            if v.get("lat_on"):
                lat = ShellModifiers(**{n: v[f"lat_{n}"] for n in stiff}, mass=mods.mass, weight=mods.weight)
            C.assign(self.doc, "area", self._of_kind(names, kind), modifiers=mods, lateral_modifiers=lat)
        self.assign_form(f"{kind.lower()}.modifiers", f"{kind} Stiffness Modifiers", ("area",), apply,
                         fields=fields, of=kind,
                         note="Lateral cases: e.g. 0.01-0.25 for m11, m22, m12 of a post-tensioned flat slab that "
                              "takes no part in the lateral system; the gravity cases keep the values above")

    def _of_kind(self, names, kind: str):
        """The picked areas a Slab / Wall command changes: walls for Wall, the others
        (floors, ramps) for Slab; every one for the plain Shell commands."""
        m = self.doc.model
        if kind not in ("Slab", "Wall", "Floor"):
            return list(names)
        wall = kind == "Wall"
        mine = [n for n in names if n in m.areas and (m.areas[n].type == "Wall") == wall]
        if not mine:
            self.state.status.emit(f"None of the picked shells is a {'wall' if wall else 'floor'} "
                                   f"(Assign > {'Wall' if wall else 'Slab'}): nothing changed")
        return mine

    def assign_releases_full(self):
        labels = ("Axial load (P)", "Shear force 2 (V2)", "Shear force 3 (V3)", "Torsion (T)",
                  "Moment 22 (M2)", "Moment 33 (M3)")

        U = self.doc.model.units
        unit = [U.label("translational_stiffness")] * 3 + [U.label("moment") + "/rad"] * 3

        def fields(f):
            springs = {"i": (*f.fixity_i_trans, *f.fixity_i_rot), "j": (*f.fixity_j_trans, *f.fixity_j_rot)}
            out = []
            for k, lab in enumerate(labels):
                row = f"{lab} [{unit[k]}]"
                for e, end in (("i", "Start"), ("j", "End")):
                    out.append((f"{e}{k}", f"{lab} - released at the {end.lower()}",
                                bool(getattr(f, f"releases_{e}")[k]), {"row": row, "col": f"Release {end}"}))
                for e, end in (("i", "Start"), ("j", "End")):
                    out.append((f"s{e}{k}", f"{lab} - spring at the {end.lower()} (0: free)",
                                float(springs[e][k]), {"row": row, "col": f"Spring {end}"}))
            return out

        def apply(names, v):
            new = {}
            for e in "ij":
                rel = tuple(bool(v[f"{e}{k}"]) for k in range(6))
                k_s = [float(v[f"s{e}{k}"] or 0.0) for k in range(6)]
                for k in range(6):
                    if k_s[k] < 0:
                        raise ModelError("BAD_SPRING", f"{labels[k]}: a partial fixity spring cannot be negative.")
                    if k_s[k] and not rel[k]:
                        raise ModelError("NOT_RELEASED", f"{labels[k]}: a spring needs the release ticked "
                                                         f"({'Start' if e == 'i' else 'End'}).")
                new[f"releases_{e}"] = rel
                new[f"fixity_{e}_trans"], new[f"fixity_{e}_rot"] = tuple(k_s[:3]), tuple(k_s[3:])
            C.assign(self.doc, "frame", names, **new)
        self.assign_form("frame.releases", "Frame Releases / Partial Fixity", ("frame",), apply, fields=fields,
                         note="Spring: partial fixity of a released end; 0 = free.")

    def assign_end_offsets(self):
        m = self.doc.model

        def fields(f):
            default = f.auto_end_offsets is None and f.rigid_factor is None
            return [("default", "Use the model defaults (Analyze > Analysis Model Defaults)", default),
                    ("auto", "Automatic from connectivity", m.frame_auto_end_offsets(f)),
                    ("i", "Start: length offset", float(f.end_offset_i), {"item": "coordinates"}),
                    ("j", "End: length offset", float(f.end_offset_j), {"item": "coordinates"}),
                    ("rz", "Rigid-zone factor (0 = flexible ... 1 = fully rigid)", m.frame_rigid_factor(f))]

        def apply(names, v):
            if v["default"]:
                C.assign(self.doc, "frame", names, auto_end_offsets=None, rigid_factor=None,
                         end_offset_i=v["i"], end_offset_j=v["j"])
            else:
                C.assign(self.doc, "frame", names, auto_end_offsets=v["auto"], end_offset_i=v["i"],
                         end_offset_j=v["j"], rigid_factor=max(0.0, min(1.0, v["rz"])))
        self.assign_form("frame.end_offsets", "Frame End Length Offsets", ("frame",), apply, fields=fields,
                         note="Rigid-zone factor: the fraction of each end offset taken as rigid for bending and "
                              "shear (recommended: 0.5 for concrete frames; steel 0, or 1.0 only together with "
                              "panel zones).")

    def analyze_hinge_model(self):
        """Analyze > Analysis Model for Nonlinear Hinges (23 Dec 2026)."""
        from .hinge_dialogs import HingeAnalysisDialog
        HingeAnalysisDialog(self.doc, self).exec()

    def analyze_model_defaults(self):
        """Analyze > Analysis Model Defaults: what frames and slabs get unless the
        object says otherwise, and the mesh refinement check."""
        o = self.doc.model.options
        v = ask(self, "Analysis Model Defaults", [
            ("auto", "Frames: end offsets automatic from connectivity", bool(o.frame_auto_end_offsets)),
            ("rc", "Frames: rigid-zone factor, concrete", float(o.rigid_zone_factor_concrete)),
            ("rs", "Frames: rigid-zone factor, steel", float(o.rigid_zone_factor_steel)),
            ("ro", "Frames: rigid-zone factor, other materials", float(o.rigid_zone_factor_other)),
            ("slab", "Slabs: rigid zone over columns (slab inside the column section moves with it)",
             bool(o.slab_column_rigid_zone)),
            ("tol", "Check Mesh: allowed estimated error of the largest slab / wall deflection (%)",
             100.0 * float(o.mesh_refine_tolerance))],
            note="Used for every frame / slab that does not set its own value (Assign > Frame > End Length "
                 "Offsets sets one per frame).  Recommended: concrete 0.5; steel 0, or 1.0 only together "
                 "with panel zones; rigid zones over columns on (deflections and slab reinforcement lower, "
                 "punching ratios higher).  Imported models start with no automatic "
                 "offsets and factor 0, as in the original file.")
        if not v:
            return
        clip = lambda x: max(0.0, min(1.0, float(x)))

        def apply(mm):
            oo = mm.options
            oo.frame_auto_end_offsets = bool(v["auto"])
            oo.rigid_zone_factor_concrete = clip(v["rc"])
            oo.rigid_zone_factor_steel = clip(v["rs"])
            oo.rigid_zone_factor_other = clip(v["ro"])
            oo.slab_column_rigid_zone = bool(v["slab"])
            oo.mesh_refine_tolerance = max(0.001, float(v["tol"]) / 100.0)
        self.doc.edit(apply)

    def assign_insertion_point(self):
        """Assign > Frame > Insertion Point: the cardinal point on a picture of the section,
        whether its offset goes into the analysis, and the joint offsets."""
        from .insertion_dialog import InsertionPointWidget, frame_fields, frame_state, offset_fields, offset_state
        m = self.doc.model

        def widget(f):
            sec = f.section if f.section in m.frame_sections else next(iter(m.frame_sections), None)
            cp, transform = frame_state(f, m) if f.name else (10, False)
            # a beam moved to its real axis: the form shows what it was moved with, the move ticked
            was = C.moved_beam_state(self.doc.model, f.name) if f.name else None
            if was:
                import copy
                f = copy.copy(f)
                f.point_i, f.point_j = was["joints"]
                f.joint_offset_i, f.joint_offset_j, f.joint_offset_local = was["offset_i"], was["offset_j"], was["local"]
            local, shift, oi, oj = offset_state(f)
            axes = None
            if f.name:
                import numpy as np
                from ..mesh.geometry import frame_axes
                mm = self.doc.model
                try:
                    axes = frame_axes(np.array(mm.points[f.point_i].xyz, float),
                                      np.array(mm.points[f.point_j].xyz, float), f.angle)
                except (ValueError, KeyError):
                    axes = None
            w = InsertionPointWidget(m, sec, cp, transform, oi, oj, shift=shift, local=local, axes=axes)
            if was:
                w.move.setChecked(True)
            holder["w"] = w
            return w, w.values

        holder = {}

        def apply(names, v):
            fields = {**offset_fields(v), **frame_fields(v["cp"], v["transform"])}
            move = bool(v.get("move"))
            if move or v["transform"]:
                issues = C.offset_zone_issues(self.doc.model, names, fields, in_analysis_only=not move)
                if issues:
                    if self._offset_zone_choice(issues) != "move":
                        return "Insertion point: nothing assigned"
                    move = True
                    w = holder.get("w")
                    if w is not None:
                        w.move.setChecked(True)
            moved, links, notes, restored = C.set_insertion_point(self.doc, names, fields, move)
            parts = ["Insertion point assigned"]
            if restored:
                parts.append(f"{len(restored)} moved beam(s) put back on their joints")
            if moved:
                parts.append(f"{len(moved)} beam(s) moved to their real axis"
                             + (f" with {len(links)} rigid link(s)" if links else ", no rigid link"))
            msg = "; ".join(parts)
            self._info(msg)
            if notes:
                QtWidgets.QMessageBox.information(self, "Move Beams to Real Axis",
                                                  msg + ".\n\n" + "\n".join(notes[:20]))
        self.assign_form("frame.insertion", "Frame Insertion Point", ("frame",), apply, widget=widget,
                         state=lambda f: (frame_state(f, m), tuple(f.joint_offset_i), tuple(f.joint_offset_j),
                                          f.joint_offset_local, bool(f.real_axis)))

    def _offset_zone_choice(self, issues) -> str:
        """Offsets beyond the rigid zone of the joints: not kept as offsets (a rigid arm that
        is not in the building) - move the beams there instead (as drawn, no rigid link
        outside the rigid zone), or cancel."""
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle("Beyond the rigid zone")
        box.setText("These offsets take the beam beyond the rigid zone of its joints:")
        box.setInformativeText(
            "\n".join(issues[:12]) + ("\n..." if len(issues) > 12 else "") + "\n\n"
            "An offset (with or without a rigid link) is right only inside the rigid zone: inside the "
            "column, and with the joint's level within the beam's depth.  Beyond it a rigid link would "
            "make what it lies on rigid, or hold the beam where nothing does.\n\n"
            "Move the Beam puts it where it really is, the same as drawing it there: no offset and no "
            "rigid link outside the rigid zone.  It frames into the beam or column it lands on; where it "
            "lands on nothing you are told - draw what carries it.")
        mv = box.addButton("Move the Beam", QtWidgets.QMessageBox.AcceptRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(mv)
        box.exec()
        return "move" if box.clickedButton() is mv else "cancel"

    def assign_output_stations(self):
        self.assign_form("frame.stations", "Frame Output Stations", ("frame",),
                         lambda names, v: C.assign(self.doc, "frame", names, max_station_spacing=v["spacing"],
                                                   min_stations=v["n"]),
                         fields=lambda f: [
                             ("spacing", "Max station spacing (blank = by number)", f.max_station_spacing,
                              {"optional": True, "item": "coordinates"}),
                             ("n", "Min number of stations", int(f.min_stations), {"min": 2, "max": 100})])

    def assign_tc_limits(self):
        self.assign_form("frame.tc_limits", "Frame Tension/Compression Limits", ("frame",),
                         lambda names, v: C.assign(self.doc, "frame", names, tension_limit=v["t"],
                                                   compression_limit=v["c"]),
                         fields=lambda f: [
                             ("t", "Tension limit (blank = none)", f.tension_limit, {"optional": True, "item": "force"}),
                             ("c", "Compression limit (blank = none)", f.compression_limit,
                              {"optional": True, "item": "force"})])

    def assign_hinge_overwrites(self):
        """Assign > Frame > Hinge Overwrites (22 Dec 2026).  No subdivision: a hinge here is inside its element, anywhere
        along it."""
        self.assign_form("frame.hinge_overwrites", "Frame Hinge Overwrites", ("frame",),
                         lambda names, v: C.assign(self.doc, "frame", names, hinge_no_drop=v["no_drop"],
                                                   hinge_negative_stiffness=v["ratio"]),
                         fields=lambda f: [
                             ("no_drop", "Hinges never lose strength (not fiber hinges)", bool(f.hinge_no_drop)),
                             ("ratio", "Limiting negative stiffness ratio (blank = drops as defined)",
                              f.hinge_negative_stiffness, {"optional": True, "min": 0.001, "max": 0.5})])

    def assign_frame_mesh(self):
        from ..model.objects import MAX_FRAME_MESH_SEGMENTS
        self.assign_form("frame.mesh", "Frame Auto Mesh Options", ("frame",),
                         lambda names, v: C.assign(self.doc, "frame", names, auto_mesh=v["auto"],
                                                   mesh_at_intersections=v["inter"], mesh_segments=v["segments"]),
                         fields=lambda f: [
                             ("auto", "Enable automatic frame mesh", bool(f.auto_mesh)),
                             ("segments", "Equal divisions when enabled (1 = no extra cuts)", int(f.mesh_segments),
                              {"min": 1, "max": MAX_FRAME_MESH_SEGMENTS}),
                             ("inter", "Mesh at intersections with other frames and area edges",
                              bool(f.mesh_at_intersections))])

    def assign_frame_floor_mesh(self):
        self.assign_form("frame.floor_mesh", "Frame Floor Meshing Options", ("frame",),
                         lambda names, v: C.assign(self.doc, "frame", names, mesh_at_floor=v["floor"]),
                         fields=lambda f: [("floor", "Include frame in floor meshing (split at mesh nodes)",
                                            bool(f.mesh_at_floor))])

    def assign_shell_section_of(self, kind: str):
        if not self._need("area"):
            return
        secs = [s.name for s in self.doc.model.shell_sections.values() if s.type == kind] or \
            list(self.doc.model.shell_sections)
        if not secs:
            return QtWidgets.QMessageBox.information(self, "Assign", "Define a shell section first.")
        v = ask(self, f"Assign {kind} Section", [("sec", "Section", secs[0], {"choices": secs})])
        if v:
            names = [n for n in self._names("area")
                     if (self.doc.model.areas[n].type == "Wall") == (kind == "Wall")] or self._names("area")
            C.assign(self.doc, "area", names, section=v["sec"])

    def assign_openings(self, of: str = ""):
        self.assign_form(f"shell.openings.{of}", f"{of or 'Shell'} Openings", ("area",),
                         lambda names, v: C.assign(self.doc, "area", self._of_kind(names, of), type="Opening",
                                                   section=None),
                         fields=lambda a: [],
                         note="The picked shells become openings (holes in the floors / walls they lie in).")

    def assign_area_mesh(self, kind: str):
        """Assign > Slab / Wall > Auto Mesh Options, in the box: one choice for the picked
        areas - auto mesh, manual maximum mesh size, fine mesh (once found) or no mesh -
        and the allowed error of Find Fine Mesh."""
        from .mesh_dialog import AreaMeshDialog, area_mode
        m = self.doc.model

        def widget(a):
            mode = area_mode(a) if a.name else "auto"
            if mode == "auto" and m.options.use_fine_mesh and m.options.fine_mesh_factor:
                mode = "fine"  # (models saved with the earlier whole-model fine mesh)
            dlg = AreaMeshDialog(kind, m, mode, a.max_mesh_size, self.check_mesh, self)
            dlg.preview_input = lambda: (self.doc.model, self._of_kind(self._sel()[1], kind))
            bb = dlg.findChild(QtWidgets.QDialogButtonBox)
            if bb is not None:
                bb.hide()
            self._mesh_dialog = dlg  # Find Fine Mesh refreshes it when done
            # the allowed error: one undo step, results kept (it is the limit of Find Fine Mesh,
            # not an input of the analysis) - it was written past Undo before (13 Dec 2026)
            def set_tolerance(t):
                with self.doc.named("Fine Mesh Allowed Error"):
                    self.doc.edit_design(lambda mm: setattr(mm.options, "mesh_refine_tolerance", float(t)))
            dlg.set_tolerance = set_tolerance

            def values():
                v = dlg.values()  # (ValueError: shown, nothing assigned)
                dlg.apply_tolerance()
                return v
            return dlg, values

        def apply(names, v):
            mm = self.doc.model
            if mm.options.use_fine_mesh:
                # the earlier whole-model fine mesh becomes the fine mesh of each auto-meshed area
                rest = [n for n, ar in mm.areas.items() if ar.auto_mesh and not ar.max_mesh_size and not ar.fine_mesh]
                if rest:
                    C.assign(self.doc, "area", rest, fine_mesh=True)
                self.set_fine_mesh(False)
            C.assign(self.doc, "area", self._of_kind(names, kind), auto_mesh=v["auto"],
                     max_mesh_size=v["size"], fine_mesh=v["fine"])
            self._sync_fine_mesh()
        self.assign_form(f"{kind.lower()}.mesh", f"{kind} Auto Mesh Options", ("area",), apply, widget=widget, of=kind,
                         state=lambda a: (area_mode(a), a.max_mesh_size))

    def assign_frame_point_load(self):
        if not self._need("frame"):
            return
        m = self.doc.model
        if not m.load_patterns:
            return QtWidgets.QMessageBox.information(self, "No load pattern", "Define a load pattern first.")
        v = ask(self, "Assign Frame Point Loads", [
            ("pattern", "Load pattern", next(iter(m.load_patterns)), {"choices": list(m.load_patterns)}),
            ("type", "Load type", "Force", {"choices": ["Force", "Moment"]}),
            ("dir", "Direction", "Gravity", {"choices": ["Gravity", "X", "Y", "Z", "Local 1", "Local 2", "Local 3"]}),
            ("value", "Load", 0.0), ("rel", "Relative distance from Start", 0.5),
            ("replace", "Replace existing point loads in this pattern", True)])
        if not v:
            return
        names = self._names("frame")

        def mutate(model):
            for n in names:
                f = model.frames[n]
                if v["replace"]:
                    f.loads = [ld for ld in f.loads if not (ld.pattern == v["pattern"] and ld.kind == "point")]
                model.add_frame_point_load(n, v["pattern"], v["value"], rel=max(0.0, min(1.0, v["rel"])),
                                           direction=v["dir"], load_type=v["type"])

        self._try("Frame point load", lambda: self.doc.edit(mutate))

    def assign_group(self):
        if not any(self._sel()):
            if self.state.strips:
                QtWidgets.QMessageBox.information(self, "Assign Objects to Group", "Groups hold frames, shells and "
                                                  "joints: select those (design strips are not put in groups).")
                return
            self._wait_for("any", 1)
            return
        m = self.doc.model
        name, ok = QtWidgets.QInputDialog.getItem(self, "Assign Objects to Group", "Group:", list(m.groups) or ["GROUP1"],
                                                  0, True)
        if ok and name.strip():
            C.assign_to_group(self.doc, name.strip(), *self._sel())

    def clear_assign_display(self):
        self.load_box.setCurrentIndex(0)
        self.views.apply_display(self._with(supports=True, springs=False, releases=False, local_axes=False,
                                            section_names=False), self.viewport)

    def copy_assigns(self):
        st = self.state
        kinds = [(k, n) for k, names in (("frame", st.frames), ("area", st.areas), ("point", st.points)) for n in names]
        if len(kinds) != 1:
            return QtWidgets.QMessageBox.information(self, "Copy Assigns", "Select exactly one joint, frame or shell.")
        kind, name = kinds[0]
        try:
            self.assign_clipboard = C.copy_assigns(self.doc.model, kind, name)
        except ModelError as exc:
            return QtWidgets.QMessageBox.warning(self, "Copy Assigns", str(exc))
        self._info(f"Copied the assignments of {kind} {name}")

    def paste_assigns(self):
        clip = self.assign_clipboard
        if clip is None:
            return QtWidgets.QMessageBox.information(self, "Paste Assigns", "Use Assign > Copy Assigns first.")
        names = self._names(clip.kind)
        if not names:
            return self._need(clip.kind)
        v = ask(self, "Paste Assigns", [("loads", "Include loads", True)])
        if v:
            notes = []
            try:
                clashes = C.definition_conflicts(self.doc.model, clip.package(v["loads"]))
                choice = self._definition_choice(clashes, "Paste Assigns") if clashes else None
                if clashes and choice is None:
                    return
                C.paste_assigns(self.doc, clip, names, loads=v["loads"], notes=notes, on_conflict=choice)
            except ModelError as exc:
                return QtWidgets.QMessageBox.warning(self, "Paste Assigns", str(exc))
            if notes:
                QtWidgets.QMessageBox.information(self, "Paste Assigns", "\n".join(dict.fromkeys(notes)))

    # ------------------------------------------------------------ Analyze
    def analyze_dof(self):
        from .dof_dialog import DofDialog
        d = DofDialog(self.doc.model.options.active_dofs, self)
        if d.exec():
            dofs = d.value()
            self.doc.edit(lambda m: setattr(m.options, "active_dofs", dofs))

    def analyze_mesh(self, which: str):
        o = self.doc.model.options
        attr = f"{which}_mesh_max_size"
        v = ask(self, f"Automatic Mesh Settings for {which.title()}s",
                [("size", "Largest element size (blank = automatic)", getattr(o, attr),
                  {"optional": True, "item": "coordinates"})])
        if v and v["size"] is not None and v["size"] <= 0:
            return QtWidgets.QMessageBox.warning(self, f"Automatic Mesh Settings for {which.title()}s",
                                                 "The element size must be greater than zero (blank = automatic).")
        if v:
            self.doc.edit(lambda m: setattr(m.options, attr, v["size"]))

    # ------------------------------------------------------------ Display
    def _cases(self) -> List[str]:
        return [self.case_box.itemText(i) for i in range(self.case_box.count()) if self.case_box.itemText(i)]

    def _need_results(self) -> bool:
        if self.doc.results is None or not self._cases():
            QtWidgets.QMessageBox.information(self, "No results", "Run the analysis first (Analyze > Run Analysis, F5).")
            return False
        return True

    def _pick_case(self, title: str, extra=()) -> Optional[dict]:
        cases = self._cases()
        cur = self.case_box.currentText() or cases[0]
        return ask(self, title, [("case", "Load case / combination", cur, {"choices": cases})] + list(extra))

    def display_undeformed(self):
        for a in (self.act_deformed, self.act_reactions):
            a.setChecked(False)
        self.mode_box.setValue(0)
        self.diagram_box.setCurrentText("None")
        self._display_changed()

    def display_loads(self, kind: str):
        pats = list(self.doc.model.load_patterns)
        if not pats:
            return QtWidgets.QMessageBox.information(self, "Load Assigns", "No load patterns are defined.")
        v = ask(self, f"Show {'Joint' if kind == 'point' else kind.title()} Loads",
                [("pattern", "Load pattern", pats[0], {"choices": pats})])
        if v:
            self.load_box.setCurrentText(v["pattern"])

    def display_deformed(self):
        if not self._need_results():
            return
        extra = []
        from . import hinge_colours as HC
        from . import scene as _sc
        if any(fr.hinges for fr in self.doc.model.frames.values()):
            # (21 Dec 2026, QA H04) the hinges of a nonlinear case: one colour scheme at a time
            cur = HC.SCHEME_NAMES.get(_sc.DISPLAY.get("hinges", "performance"), HC.SCHEME_NAMES["performance"])
            extra.append(("hinges", "Hinges (nonlinear cases)", cur, {"choices": list(HC.SCHEME_NAMES.values())}))
        res = self.doc.results
        pushes = {n: len(r.history.get("steps", [])) for n, r in getattr(res, "cases", {}).items()
                  if getattr(r, "history", None) and r.history.get("kind") == "NonlinearStatic"
                  and r.history.get("displacements") is not None}
        if pushes:
            # (21 Dec 2026) the step of a pushover to show (as ETABS's step arrows): 0 the last
            cur = (_sc.DISPLAY.get("nl_step") or {}).get(self.case_box.currentText())
            extra.append(("nl_step", "Step of a pushover (0: the last)", 0 if cur is None else cur + 1))
        v = self._pick_case("Deformed Shape", extra)
        if v and "hinges" in v:
            _sc.DISPLAY["hinges"] = next((k for k, t in HC.SCHEME_NAMES.items() if t == v["hinges"]), "performance")
        if v and "nl_step" in v:
            steps = _sc.DISPLAY.setdefault("nl_step", {})
            k = int(v.get("nl_step") or 0)
            n = pushes.get(v["case"], 0)
            if k <= 0 or v["case"] not in pushes:
                steps.pop(v["case"], None)
            else:
                if k > n:
                    QtWidgets.QMessageBox.information(self, "Deformed Shape", f"{v['case']} has {n} steps: the last "
                                                                              "is shown.")
                steps[v["case"]] = min(k, n) - 1
        if v:
            self.case_box.setCurrentText(v["case"])
            self.mode_box.setValue(0)
            self.diagram_box.setCurrentText("None")
            self.act_deformed.setChecked(True)
            self._display_changed()

    def display_mode_shape(self):
        if not self._need_results():
            return
        # only the cases that have mode shapes (modal), each with its own number of modes
        res = self.doc.results
        n_modes = {}
        for name, r in getattr(res, "cases", {}).items():
            md = getattr(r, "modal", None)
            n = int(getattr(md, "n_modes", 0) or 0) if md is not None else 0
            if n > 0 and getattr(r, "type", "") == "Modal":
                n_modes[name] = n
        if not n_modes:
            QtWidgets.QMessageBox.information(self, "Mode Shape", "The analysis has no modal results: define and run "
                                              "a modal case (Define > Load Cases) to show mode shapes.")
            return
        cases = list(n_modes)
        cur = self.case_box.currentText() if self.case_box.currentText() in n_modes else cases[0]
        v = pick_mode(self, n_modes, cur, max(1, self.mode_box.value()))
        if not v:
            return
        self.case_box.setCurrentText(v["case"])
        self.mode_box.setValue(v["mode"])

    def display_reactions(self):
        if not self._need_results():
            return
        v = self._pick_case("Support/Spring Reactions")
        if v:
            self.case_box.setCurrentText(v["case"])
            self.act_reactions.setChecked(True)
            self._display_changed()

    def display_forces(self, kind: str):
        if not self._need_results():
            return
        comps = ["P", "V2", "V3", "T", "M2", "M3"] if kind == "frame" else \
            ["F11", "F22", "F12", "M11", "M22", "M12", "V13", "V23"]
        cur = self.diagram_box.currentText()
        v = self._pick_case("Frame Forces" if kind == "frame" else "Shell Stresses/Forces",
                            [("comp", "Component", cur if cur in comps else comps[-1], {"choices": comps})])
        if v:
            self.case_box.setCurrentText(v["case"])
            self.mode_box.setValue(0)
            self.diagram_box.setCurrentText(v["comp"])

    # ------------------------------------------------------------ Options
    def options_units(self):
        """Options > Display Units (Ctrl+U), also the units button > Show Units Form."""
        from .units_ui import UnitsDialog
        d = UnitsDialog(self.doc.model.units, self, display=self.doc.model.display_units)
        if d.exec() == QtWidgets.QDialog.Accepted:
            self.change_units(d.units(), d.display())

    def set_display_units(self, display: dict, units=None):
        """Units button > Display unit sets (Thai legacy ...): the item units, and the
        consistent units of the set when it has some."""
        self.change_units(units or self.doc.model.units, display)

    def change_units(self, units, display=None):
        """Express the model (and what is being drawn / snapped) in other units, and /
        or show the values item by item in other units (``display``)."""
        from ..units import UnitSystem
        units = units if isinstance(units, UnitSystem) else UnitSystem.parse(units)
        old = self.doc.model.units
        if units == old and (display is None or dict(display) == self.doc.model.display_units):
            return
        try:  # the drawing / snap values follow in _on_doc_change (_follow_model_units)
            self.doc.change_units(units, display)
        except (ModelError, ValueError, KeyError) as exc:
            QtWidgets.QMessageBox.warning(self, "Units", str(exc))
            return
        btn = getattr(self, "units_button", None)
        if btn is not None:
            btn.refresh()
        self.logger.log(f"Units: {old.text} -> {units.text} (all values converted; results kept)")
        self.statusBar().showMessage((f"Units {units.text}: every value converted, results kept" if units != old
                                      else "Display units changed") + " - Edit > Undo goes back", 8000)

    def _convert_session_values(self, old, new):
        """Values typed in the Properties of Object form, the values each tool keeps,
        the snap settings and a command in progress are in the model's units:
        convert them too, so the next object drawn is the same (ViewState.convert_units)."""
        self.state.convert_units(old, new)

    def options_tolerances(self):
        o = self.doc.model.options
        v = ask(self, "Tolerances", [("tol", "Auto merge tolerance", float(o.merge_tolerance), {"item": "coordinates"})])
        if v and v["tol"] > 0:
            # (a tolerance larger than a member would make that member "zero length": refused)
            self._try("Tolerances", lambda: C.checked_edit(
                self.doc, lambda m: setattr(m.options, "merge_tolerance", v["tol"])))

    def options_number_format(self):
        """Options > Number Format: the decimal sign of the forms and typed-in tables
        (automatic = the system region, point, comma).  Files written keep a point."""
        from . import numbers as N
        labels = dict(N.MODES)
        v = ask(self, "Number Format", [("mode", "Decimal sign in forms", labels[N.mode()],
                                         {"choices": [lab for _, lab in N.MODES]})],
                note="How numbers are shown and read in the forms and in the tables you type into. "
                     "Automatic follows the system region. A number that can be read two ways (1,000) is "
                     "read with this sign; one that cannot be read is refused and its field shown. "
                     "Exported files (CSV, JSON, CAD) always use a decimal point.")
        if not v:
            return
        key = next(k for k, lab in N.MODES if lab == v["mode"])
        N.set_mode(key)
        try:
            self.settings_store().setValue(N.SETTINGS_KEY, key)
        except Exception:
            pass
        self.statusBar().showMessage(f"Number format: {labels[key]} (decimal sign '{N.decimal_sign()}')", 5000)

    def define_th_functions(self):
        """Define > Functions > Time History: the records of the model, and a record file
        checked on screen before it is taken (P-G)."""
        from .record_dialog import RecordDialog
        RecordDialog(self.doc, self).exec()

    def options_autosave(self):
        """Options > Auto Save Model: how often the unsaved work is kept as a recovery point
        (minutes; 0 - never).  The project's own file is written by Save only (P-B)."""
        now = self._recovery_minutes()
        v = ask(self, "Auto Save", [("minutes", "Recovery point every [min]", float(now))],
                note="Unsaved work is kept beside the program's settings and offered after a crash. "
                     "0: none kept. The project file itself is written only by Save.")
        if not v:
            return
        try:
            minutes = float(v["minutes"])
        except (TypeError, ValueError):
            minutes = -1.0
        import math
        if not math.isfinite(minutes) or minutes < 0 or minutes > 1440:
            QtWidgets.QMessageBox.warning(self, "Auto Save", "Type minutes from 0 to 1440 (0: none).")
            return
        try:
            self.settings_store().setValue("recovery/minutes", minutes)
        except Exception:
            pass
        self.statusBar().showMessage("Recovery points: off" if minutes == 0 else
                                     f"Recovery point every {minutes:g} min of unsaved work", 5000)

    def edit_colors_tab(self, index: int):
        d = self.colors_dialog()
        tabs = d.findChild(QtWidgets.QTabWidget)
        if tabs is not None and index < tabs.count():
            tabs.setCurrentIndex(index)
        d.exec()

    def reset_toolbars(self):
        self.show_all_toolbars()

    def show_shortcuts(self):
        rows = []
        for path, label, cid, sc in iter_commands():
            a = self.menu_actions.get(cid)
            if a is None or a.property("planned"):
                continue  # (its key does nothing yet)
            key = a.shortcut().toString() if a is not None and not a.shortcut().isEmpty() else (sc or "")
            if key:
                rows.append((" > ".join(path + (label,)), key))
        for k, a in self.tool_actions.items():
            if not a.shortcut().isEmpty():
                rows.append(("Draw tool: " + a.text(), a.shortcut().toString()))
        rows += [("Mouse wheel", "Zoom at the cursor"), ("Middle-drag", "Pan"),
                 ("Right-drag / Shift + middle-drag / Shift + left-drag", "Rotate 3D view"),
                 ("Double-click the wheel", "Restore full view"), ("Arrow keys", "Rotate 3D (Ctrl: pan)"),
                 ("Esc / right click", "End the current draw command")]
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Default Keyboard Shortcuts")
        lay = QtWidgets.QVBoxLayout(d)
        t = QtWidgets.QTableWidget(len(rows), 2)
        t.setHorizontalHeaderLabels(["Command", "Shortcut"])
        for r, (c, k) in enumerate(rows):
            t.setItem(r, 0, QtWidgets.QTableWidgetItem(c))
            t.setItem(r, 1, QtWidgets.QTableWidgetItem(k))
        t.resizeColumnsToContents()
        t.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(t)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        d.resize(640, 640)
        self._shortcut_rows = rows
        d.exec()

    # --------------------------------------------------------------- Help
    def show_help(self, topic: str = "Quick guide"):
        """Help (F1) / Documentation: in a window of the program, beside the model."""
        from .help_window import HelpWindow
        d = getattr(self, "_help_window", None)
        if d is None:
            d = self._help_window = HelpWindow(self)
        d.open_topic(topic)
        d.show()
        d.raise_()

    def show_about(self):
        QtWidgets.QMessageBox.about(self, "About Structural Studio", self.about_text())

    def show_feature_status(self):
        """Help > Feature Status: every command of the menus as available / by context /
        planned, the standards and analysis cases of this build (P-M)."""
        from .feature_status import FeatureStatusDialog
        FeatureStatusDialog(self).exec()

    def show_installation_check(self):
        """Help > Installation Check: libraries, program files, folders, solver and PDF reader
        of this copy on this machine (P-L) - the rows of ``python -m structstudio.app --check``."""
        from .. import selfcheck
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            rows = selfcheck.run_checks(selfcheck.default_control_pdf())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Installation Check")
        lay = QtWidgets.QVBoxLayout(d)
        text = QtWidgets.QPlainTextEdit(selfcheck.as_text(rows))
        text.setReadOnly(True)
        text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        lay.addWidget(text)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        copy = bb.addButton("Copy", QtWidgets.QDialogButtonBox.ActionRole)
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(text.toPlainText()))
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        d.resize(760, 420)
        from .fit import install
        install(d, grow=False)
        d.check_rows = rows
        d.exec()

    def save_support_bundle(self):
        """Help > Support Bundle: a zip with the build, the model, what the results are of and
        the installation check - customer data left out unless the box is cleared (P-N).
        It is saved where chosen; nothing is sent."""
        from .. import support
        from . import file_guard
        from .main import log_path
        B = QtWidgets.QMessageBox
        box = B(B.Question, "Support Bundle", "Save a support bundle (.zip)?", B.Save | B.Cancel, self)
        box.setInformativeText("Build, model, result status and installation check. Nothing is sent.")
        hide = QtWidgets.QCheckBox("Hide project information and file names")
        hide.setChecked(True)
        box.setCheckBox(hide)
        if box.exec() != B.Save:
            return None
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Support Bundle", "support-bundle.zip", "Zip (*.zip)")
        if not path or file_guard.refuse(self, path, "Support Bundle"):
            return None
        try:
            status = self.doc.results_status()[0] if self.doc.results is not None else ""
            out = support.write_bundle(path, self.doc.model, self.doc.results, project_path=self.doc.path,
                                       status=status, hide_customer=hide.isChecked(), log_path=log_path())
        except Exception as exc:
            B.warning(self, "Support Bundle", f"Not saved:\n{path}\n\n{exc}")
            return None
        self.statusBar().showMessage(f"Support bundle saved: {path}", 8000)
        return out

    def about_text(self) -> str:
        """The version and the build (a hash of the program's own files - the same in About, in
        the exported files and in the launcher's check), where the program runs from."""
        from ..provenance import build_id
        b = build_id()
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return (f"Structural Studio {b['version']}\nBuild {b['build']}" + (f" [{b['tag']}]" if b["tag"] else "") +
                f"\n{root}\n\nObject-based building analysis program.\n"
                "Entries marked planned are not available yet.")


def pick_mode(parent, n_modes: dict, case: str, mode: int):
    """Display > Mode Shape: a modal case and one of its modes - the mode box goes from 1 to
    the number of modes of the case chosen (recheck UI-05: it took the largest of all)."""
    d = QtWidgets.QDialog(parent)
    d.setWindowTitle("Mode Shape")
    lay = QtWidgets.QFormLayout(d)
    cb = QtWidgets.QComboBox()
    cb.addItems(list(n_modes))
    cb.setCurrentText(case)
    sp = QtWidgets.QSpinBox()
    note = QtWidgets.QLabel()

    def sync(*_):
        n = n_modes.get(cb.currentText(), 1)
        sp.setRange(1, n)
        note.setText(f"{cb.currentText()}: modes 1 to {n}")
    cb.currentTextChanged.connect(sync)
    sync()
    sp.setValue(min(max(1, mode), sp.maximum()))
    lay.addRow("Modal case", cb)
    lay.addRow("Mode number", sp)
    lay.addRow(note)
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    bb.accepted.connect(d.accept)
    bb.rejected.connect(d.reject)
    lay.addRow(bb)
    d.case_box, d.mode_spin = cb, sp
    parent._mode_pick_dialog = d  # (tests reach it)
    if not d.exec():
        return None
    return {"case": cb.currentText(), "mode": sp.value()}
