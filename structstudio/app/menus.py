"""The menu bar, laid out like ETABS 21.

The structure (menus, order, sub-menus, names and default keyboard shortcuts)
follows the public ETABS help ("Menus" chapter and *Options > Default Keyboard
Shortcuts*).  Each entry names a command id; the main window registers a
handler for every command it implements.  Entries without a handler are shown
disabled and marked *planned* so the menu already reads like ETABS while the
features are being built.

Entry forms::

    "-"                                  separator
    ("Label", "cmd.id")                  command
    ("Label", "cmd.id", "Ctrl+R")        command with its ETABS shortcut
    ("Label", [entries...])              sub-menu
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from PySide6 import QtGui, QtWidgets

Entry = Union[str, tuple]

# loads other than the four Load commands (joint / frame / area loads, load panels)
_OTHER_LOADS = [("Joint Ground Displacement...", "assign.ground_disp"),
                ("Joint Temperature...", "assign.joint_temperature"),
                ("Frame Temperature...", "assign.frame_temperature"),
                ("Shell Temperature...", "assign.shell_temperature"),
                ("Shell Non-uniform...", "assign.shell_nonuniform"),
                ("Wind Pressure Coefficients...", "assign.wind_cp"),
                ("Open Structure Wind Parameters...", "assign.open_wind")]


def _frame_design(prefix: str, lateral: bool = False, auto_null: bool = True, change: bool = True):
    items = [("View/Revise Preferences...", f"{prefix}.prefs"), ("View/Revise Overwrites...", f"{prefix}.overwrites")]
    if lateral:
        items.append(("Lateral Bracing...", f"{prefix}.bracing"))
    items += [("Select Design Groups...", f"{prefix}.groups"), ("Select Design Combinations...", f"{prefix}.combos"),
              "-", ("Start Design/Check", f"{prefix}.start"), ("Interactive Design", f"{prefix}.interactive"),
              ("Display Design Info...", f"{prefix}.info"), "-"]
    if auto_null:
        items.append(("Make Auto Select Section Null", f"{prefix}.null_auto"))
    if change:
        items.append(("Change Design Section...", f"{prefix}.change"))
    items += [("Reset Design Section to Last Analysis", f"{prefix}.reset_section"),
              ("Verify Analysis vs Design Section", f"{prefix}.verify_section"),
              ("Verify All Members Passed", f"{prefix}.verify_passed"), "-",
              ("Reset All Overwrites", f"{prefix}.reset_overwrites"), ("Delete Design Results", f"{prefix}.delete")]
    return items


def _concrete_frame_design():
    """Concrete Frame Design: the design commands; the members' bars are given under Detailing
    (2026-12-22, owner: the rebar commands moved there) - a member with bars is checked with them."""
    items = _frame_design("design.concrete", auto_null=False)
    return items[:2] + ["-", ("Interaction Diagram...", "design.concrete.interaction"), "-"] + items[2:]


def _rebar_items():
    """Detailing: the bars of the beams (span by span), the columns and the walls (2026-12-22, moved
    from Design > Concrete Frame Design; the same commands - they work as Assign: pick, Enter)."""
    return [("Add/Edit Beam Rebar...", "design.concrete.add_beam"),
            ("Add/Edit Column Rebar...", "design.concrete.add_column"),
            ("Add/Edit Wall Rebar...", "detail.wall_rebar"),
            ("Copy Beam Rebar to Other Beams...", "design.concrete.copy_beam"),
            ("Copy Column Rebar to Other Columns...", "design.concrete.copy_column"),
            ("Remove Rebar from Selection", "design.concrete.remove_rebar"),
            ("Show Rebar Labels", "design.concrete.sets_show"),
            ("Show Rebar in 3D...", "design.concrete.rebar_3d"),
            ("More Rebar Commands", [
                ("Auto Tag Beams and Columns...", "design.concrete.auto_tag"), "-",
                ("Lock Rebar of Selection", "design.concrete.sets_lock_sel"),
                ("Unlock Rebar of Selection", "design.concrete.sets_unlock_sel"),
                ("Lock All Rebar", "design.concrete.tags_lock"),
                ("Unlock All Rebar", "design.concrete.tags_unlock")]), "-"]


OBJECT_TYPES = ("Joints", "Columns", "Beams", "Braces", "Floors", "Walls", "Openings", "Null Lines", "Supports")


def _select_items(mode: str) -> List[Entry]:
    """Select > Select / Deselect sub-menu (ETABS lists the same filters in both)."""
    s = f"select.{mode}"
    items: List[Entry] = []
    if mode == "add":
        items += [("Pointer/Window", "tool.select"), ("Poly", "select.poly", "Ctrl+Shift+O"),
                  ("Intersecting Poly", "select.intersecting_poly", "Ctrl+Shift+P"),
                  ("Intersecting Line", "tool.select_line", "Ctrl+Shift+L"),
                  ("Coordinate Specification", [("Click Joint in XY Plane", "select.coord_xy"),
                                                ("Click Joint in XZ Plane", "select.coord_xz"),
                                                ("Click Joint in YZ Plane", "select.coord_yz")]), "-"]
    items += [
        ("Object Type", [(t, f"{s}.type.{t}") for t in OBJECT_TYPES]),
        ("Properties", [("Material Properties...", f"{s}.material"), ("Frame Sections...", f"{s}.frame_section"),
                        ("Slab Sections...", f"{s}.slab_section"), ("Deck / Precast Sections...", f"{s}.deck_section"),
                        ("Wall Sections...", f"{s}.wall_section"), ("Point Springs...", f"{s}.point_spring"),
                        ("Line Springs...", f"{s}.line_spring"), ("Area Springs...", f"{s}.area_spring"),
                        ("Panel Zone...", f"{s}.panel_zone")]),
        ("Labels", [("Pier Labels...", f"{s}.pier"), ("Spandrel Labels...", f"{s}.spandrel"), "-",
                    ("Joint Labels...", f"{s}.label.point"), ("Frame Labels...", f"{s}.label.frame"),
                    ("Shell Labels...", f"{s}.label.area"), "-",
                    ("Joint Unique Names...", f"{s}.name.point"), ("Frame Unique Names...", f"{s}.name.frame"),
                    ("Shell Unique Names...", f"{s}.name.area")]),
        ("Groups...", f"{s}.groups", "Ctrl+G" if mode == "add" else None),
        ("Towers...", f"{s}.towers"),
        ("Stories...", f"{s}.stories"),
        "-",
        ("All", f"{s}.all", "Ctrl+A" if mode == "add" else None),
    ]
    return items


ETABS_MENUS: List[Tuple[str, List[Entry]]] = [
    ("&File", [
        ("New Model...", "file.new", "Ctrl+N"),
        ("Open...", "file.open", "Ctrl+O"),
        ("Recent Models", "file.recent_menu"),
        ("Start Page...", "file.start_page"),
        ("Close", "file.close", "Ctrl+Shift+E"),
        "-",
        ("Save", "file.save", "Ctrl+S"),
        ("Save As...", "file.save_as", "Ctrl+Shift+S"),
        "-",
        # Import / Export: each entry says which program the file is of (or goes to) and its
        # file type - the one place where other programs are named (owner's decision, 13 Dec 2026)
        ("Import", [("ETABS / SAP2000 / SAFE Model (.e2k .$et .edb .s2k .$2k .sdb .f2k .fdb)...",
                     "file.import_csi", "Ctrl+Shift+I"),
                    ("ETABS / SAP2000 / SAFE Database Tables (.xlsx .xls .mdb .accdb .txt)...", "file.import_tables"),
                    "-",
                    ("AutoCAD Architectural Grids (.dxf .dwg)...", "file.import_dxf_grids"),
                    ("AutoCAD Floor Plan (.dxf .dwg)...", "file.import_dxf_plan"),
                    ("AutoCAD 3D Model (.dxf .dwg)...", "file.import_dxf_3d"),
                    ("IFC Model (.ifc)...", "file.import_ifc"),
                    ("Revit Structure Model (.exr)...", "file.import_revit")]),
        ("Export", [("Results (.json)...", "file.export_results"),
                    ("Model Tables, Text (.tables.txt)...", "file.export_tables"),
                    ("ETABS Model Text File (.e2k)...", "file.export_e2k"),
                    ("Model Tables, Excel (.xlsx)...", "file.export_excel"),
                    ("AutoCAD Drawing (.dxf .dwg)...", "file.export_dxf"),
                    ("IFC Model (.ifc)...", "file.export_ifc")]),
        "-",
        ("Create Report...", "file.report"),
        ("Capture Picture", [("Main Window", "file.capture_main", "Ctrl+Shift+6"),
                             ("Current Window", "file.capture_window", "Ctrl+Shift+7"),
                             ("Selected Region (drag a rectangle)...", "file.capture_region", "Ctrl+Shift+5")]),
        "-",
        ("Project Information...", "file.project_info"),
        "-",
        ("Exit", "file.exit", "Alt+F4"),
    ]),
    ("&Edit", [
        ("Undo", "edit.undo", "Ctrl+Z"),
        ("Redo", "edit.redo", "Ctrl+Y"),
        "-",
        ("Cut", "edit.cut", "Ctrl+X"),
        ("Copy to Clipboard", "edit.copy", "Ctrl+C"),
        ("Paste (click a point, or type dx,dy,dz)", "edit.paste", "Ctrl+V"),
        ("Delete", "edit.delete", "Del"),
        ("Find Object (name, label, grid, x,y,z)...", "edit.find", "Ctrl+F"),
        "-",
        # one place for every modify command (CAD style; numbers can be typed in the window)
        ("Move  (MV)", "edit.move"),  # Ctrl+M and M V: the action's own shortcuts
        ("Copy by Base Point  (CO)", "tool.copy"),
        ("Reshape - drag joints  (RS)", "tool.reshape"),
        ("Rotate  (RO)", "tool.rotate"),
        ("Mirror  (MM)", "tool.mirror"),
        ("Offset  (OF)", "tool.offset"),
        ("Trim  (TR)", "tool.trim"),
        ("Extend  (EX)", "tool.extend"),
        ("Array / Replicate to Stories...", "edit.replicate", "Ctrl+R"),
        "-",
        ("Add to Model From Template", [("2D Frames...", "edit.template_2d"), ("3D Structures...", "edit.template_3d")]),
        "-",
        ("Edit Stories and Grid Systems...", "edit.grid_stories"),
        ("Edit Grids on Screen", "edit.grids_on_screen"),
        ("Grid System Mode", "edit.grid_mode_menu"),
        ("Add Grid Lines at Selected Joints", "edit.grid_at_joints"),
        ("Move Objects with Grid Lines", "edit.glue_joints"),
        ("Keep Objects on Their Stories", "edit.carry_stories"),
        "-",
        ("Merge Joints...", "edit.merge_joints"),
        "-",
        ("Edit Frames", [("Divide Frames...", "edit.divide_frames"), ("Join Frames", "edit.join_frames"),
                         ("Reverse Frame Connectivity", "edit.reverse_frames")]),
        # Move Beams to Real Axis: in Assign > Frame > Insertion Point; frame type: Object Properties
        ("Edit Shells", [("Divide Shells...", "edit.divide_shells"), ("Merge Shells", "edit.merge_shells"),
                         ("Expand/Shrink Shells...", "edit.expand_shells"), ("Split Shell Edge...", "edit.split_edge"),
                         ("Remove Joints From Shells", "edit.remove_shell_joints"), "-",
                         ("Reverse Wall Local 3 Axis", "edit.reverse_wall"),
                         ("Divide Walls for Openings", "edit.divide_wall_openings")]),
        # Chamfer / curved slab edges / curved walls: draw the outline as a polygon instead
        # links (isolators, dampers, gaps) and post-tensioning tendons: not in this version
        # slab design strips (drawn in Draw > Draw Design Strips); no slab panels / support
        # lines: the column strips lie on the lines of supports themselves
        ("Add/Edit Design Strips", [("Auto Design Strips...", "edit.strips_auto"),
                                    ("Auto Strip Widths...", "edit.strip_widths")]),
        "-",
        ("Auto Relabel All...", "edit.relabel"),
        ("Change Labels...", "edit.change_labels"),
    ]),
    ("&View", [
        ("Set 3D View", "view.3d", "Ctrl+Shift+F3"),  # (the standard 3-D view: no form to fill in)
        ("Set Plan View...", "view.plan", "Ctrl+Shift+F1"),
        ("Set Elevation View...", "view.elevation", "Ctrl+Shift+F2"),
        ("3D Cut Box", "view.cut_box"),
        ("Set Display Options...", "view.display", "Ctrl+W"),
        "-",
        ("Rubber Band Zoom", "view.zoom_window", "F2"),
        ("Restore Full View", "view.full", "F3"),
        ("Zoom In One Step", "view.zoom_in", "Shift+F2"),
        ("Zoom Out One Step", "view.zoom_out", "Shift+F3"),
        ("Pan", "view.pan", "F10"),
        ("Rotate 3D View", "view.rotate"),
        ("Measure", [("Line", "tool.measure_line"), ("Area", "tool.measure_area"), ("Angle", "tool.measure_angle")]),
        "-",
        ("Set Grid System Visibility", "view.grid_menu"),
        ("Show Axes", "view.axes"),
        ("Object Labels", "view.labels"),
        ("Extruded View (real sections)", "view.extrude"),
        "-",
        ("Show Selected Objects Only", "view.show_selected", "Ctrl+Shift+J"),
        ("Invert Visibility of Objects", "view.invert_visibility"),
        ("Make Selected Objects Invisible", "view.hide_selected"),
        ("Restore Visibility of Previous Selection", "view.restore_visibility"),
        ("Show All Objects", "view.show_all", "Ctrl+Shift+A"),
        "-",
        ("Refresh All Windows", "view.refresh_view", "Ctrl+Shift+V"),
    ]),
    ("&Define", [
        ("Project Settings...", "define.project_settings"),
        "-",
        ("Material Properties...", "define.materials"),
        ("Reinforcing Bar Sizes...", "define.rebar"),
        ("Section Properties", [("Frame Sections...", "define.frame_sections"),
                                # (2026-12-16: one window for both, so one item)
                                ("Slab / Wall Sections...", "define.slab_sections"),
                                ("Deck / Precast Sections...", "define.deck_sections"),
                                "-",
                                ("Panel Zone...", "define.panel_zone")]),
        # (2026-12-20, owner's choice: hinges are not section properties; frame and wall hinges
        # together - assigning them, Auto included, is under Assign)
        ("Nonlinear Hinges", [("Frame Hinges...", "define.hinges"), ("Wall Hinges...", "define.wall_hinges")]),
        # (2026-12-24, owner's choice: footings are to be a module of their own, not a spring property)
        ("Spring Properties", [("Point Springs...", "define.point_springs"), ("Line Springs...", "define.line_springs"),
                               ("Area Springs...", "define.area_springs"),
                               ("Link Properties...", "define.link_properties"), ("Soil Profiles...", "define.soil")]),
        ("Diaphragms...", "define.diaphragms"),
        ("Pier Labels...", "define.piers"),
        ("Spandrel Labels...", "define.spandrels"),
        ("Group Definitions...", "define.groups"),
        ("Section Cuts...", "define.section_cuts"),
        ("Strain Gauge Properties", [("Line Gauges...", "define.line_gauges"), ("Quad Gauges...", "define.quad_gauges")]),
        "-",
        ("Functions", [("Response Spectrum...", "define.rs_functions"), ("Time History...", "define.th_functions")]),
        ("Generalized Displacements...", "define.gen_disp"),
        ("Mass Source...", "define.mass_source"),
        ("P-Delta Options...", "define.pdelta"),
        ("Modal Cases...", "define.modal"),
        "-",
        ("Load Patterns...", "define.load_patterns"),
        ("Load Cases...", "define.load_cases"),
        ("Load Combinations...", "define.combos"),
        ("Auto Construction Sequence Case...", "define.construction"),
        ("Walking Vibrations...", "define.walking"),
        "-",
        ("Performance Checks...", "define.performance"),
        ("Table Named Sets...", "define.table_sets"),
        ("Named Assignment Sets...", "define.assign_sets"),
    ]),
    # CAD drawings to draw over: placed after the materials and sections are defined, before
    # drawing - in the order they are used (place, put in place, what is shown, the files)
    ("Referen&ces", [
        ("Import Drawing (DXF / PDF)...", "ref.place"),
        "-",
        ("Move", "ref.move"),
        ("Rotate", "ref.rotate"),
        ("Edit Reference...", "ref.edit"),
        # (moving / turning a drawing is undone by Edit > Undo, Ctrl+Z, in the order of the work)
        "-",
        ("Show in This Window", "ref.show_window", "Ctrl+Alt+R"),
        ("Drawings in This Window", "ref.here"),
        ("Snap to References", "ref.snap", "Ctrl+Alt+S"),
        ("Zoom to Reference", "ref.zoom"),
        "-",
        ("Reload Linked Drawings", "ref.reload"),
        ("Manage References...", "ref.manage"),
    ]),
    ("D&raw", [
        ("Select Object", "tool.select"),
        ("Reshape Object", "tool.reshape"),
        "-",
        ("Draw Joint Objects", "tool.point"),
        ("Draw Beam/Column/Brace Objects", [
            ("Draw Beam/Column/Brace (Plan, Elev, 3D)", "tool.beam"),
            ("Quick Draw Beams (Plan, Elev)", "tool.quick_beam"),
            ("Draw Columns (Plan, Elev, 3D)", "tool.column"),
            ("Quick Draw Columns (Plan, Elev)", "tool.quick_column"),
            ("Quick Draw Secondary Beams (Plan)", "tool.secondary_beams"),
            ("Quick Draw Braces (Elev)", "tool.quick_brace")]),
        ("Draw Floor/Wall Objects", [
            ("Draw Floor/Wall (Plan, Elev, 3D)", "tool.slab"),
            ("Draw Rectangular Floor/Wall (Plan, Elev)", "tool.rect_slab"),
            ("Quick Draw Floor/Wall (Plan, Elev)", "tool.quick_slab"),
            ("Draw Walls (Plan, Elev, 3D)", "tool.wall"),
            ("Quick Draw Walls (Plan, Elev)", "tool.quick_wall"),
            ("Draw Openings (Plan, Elev)", "tool.opening"),
            ("Draw Wall Openings (Elev)", "draw.wall_openings")]),
        ("Draw Rigid Links", "tool.rigid_link"),
        ("Draw Slab Rebar", "draw.slab_rebar"),
        ("Draw Design Strips", "tool.strip"),
        "-",
        ("Draw Dimension Lines", "draw.dimensions"),
        ("Draw Reference Points", "draw.ref_points"),
        ("Draw Reference Planes", "draw.ref_planes"),
        ("Draw Section Cuts", "draw.section_cuts"),
        ("Draw Developed Elevation Definition", "draw.developed"),
        ("Draw Wall Stacks", "draw.wall_stacks"),
        ("Auto Draw Cladding", "draw.cladding"),
        ("Draw Line Strain Gauge", "draw.line_gauge"),
        ("Draw Quad Strain Gauge", "draw.quad_gauge"),
        "-",
        ("Snaps and Guides (on / off, Options...)", "draw.snap_menu"),
    ]),
    ("&Select", [
        ("Select", _select_items("add")),
        ("Deselect", _select_items("remove")),
        "-",
        ("Invert Selection", "select.invert", "Ctrl+K"),
        ("Get Previous Selection", "select.previous", "Ctrl+J"),
        ("Clear Selection", "select.clear", "Ctrl+Q"),
    ]),
    ("&Assign", [
        ("Joint", [("Restraints...", "assign.restraints"), ("Springs...", "assign.point_springs"),
                   ("Diaphragms...", "assign.point_diaphragm"), ("Panel Zone...", "assign.panel_zone"),
                   ("Additional Mass...", "assign.point_mass"),
                   ("Joint Floor Meshing Options...", "assign.joint_meshing")]),
        ("Frame", [("Section Property...", "assign.frame_section"),
                   ("Property Modifiers...", "assign.frame_modifiers"),
                   ("Releases/Partial Fixity...", "assign.releases"),
                   ("End Length Offsets...", "assign.end_offsets"),
                   ("Insertion Point...", "assign.insertion_point"),
                   ("Local Axes...", "assign.frame_axes"),
                   ("Output Stations...", "assign.output_stations"),
                   ("Tension/Compression Limits...", "assign.tc_limits"),
                   ("Hinges...", "assign.hinges"), ("Auto Hinges...", "assign.auto_hinges"),
                   ("Hinge Overwrites...", "assign.hinge_overwrites"),
                   ("Line Springs...", "assign.line_springs"),
                   ("Additional Mass...", "assign.frame_mass"),
                   ("Pier Label...", "assign.frame_pier"), ("Spandrel Label...", "assign.frame_spandrel"),
                   ("Frame Auto Mesh Options...", "assign.frame_mesh"),
                   ("Frame Floor Meshing Options...", "assign.frame_floor_mesh"),
                   ("Moment Frame Beam Type...", "assign.beam_type"),
                   ("Column Splice Overwrite...", "assign.splice"),
                   ("Nonprismatic Property Parameters...", "assign.nonprismatic"),
                   ("Material Overwrites...", "assign.frame_material")]),
        # floors and walls have their own commands (pier / spandrel / wall hinge are
        # wall-only, deck / diaphragm / floor mesh slab-only); the common ones in both
        ("Slab", [("Slab Section...", "assign.slab_section"), ("Deck / Precast Section...", "assign.deck_section"),
                  ("Deck / Precast Layout...", "assign.deck_layout"),
                  ("Openings...", "assign.slab_openings"),
                  ("Stiffness Modifiers...", "assign.slab_modifiers"),
                  ("Thickness Overwrites...", "assign.thickness"),
                  ("Insertion Point...", "assign.shell_insertion"),
                  ("Diaphragms...", "assign.area_diaphragm"),
                  ("Edge Releases...", "assign.edge_releases"), ("Line Releases...", "assign.line_releases"),
                  ("Local Axes...", "assign.slab_axes"),
                  ("Area Springs...", "assign.area_springs"),
                  ("Additional Mass...", "assign.slab_mass"),
                  ("Floor Auto Mesh Options...", "assign.floor_mesh"),
                  ("Auto Edge Constraints...", "assign.edge_constraints"),
                  ("Material Overwrite...", "assign.shell_material")]),
        ("Wall", [("Wall Section...", "assign.wall_section"),
                  ("Openings...", "assign.wall_openings"),
                  ("Stiffness Modifiers...", "assign.wall_modifiers"),
                  ("Local Axes...", "assign.wall_axes"),
                  ("Area Springs...", "assign.wall_springs"),
                  ("Additional Mass...", "assign.wall_mass"),
                  ("Pier Label...", "assign.shell_pier"), ("Spandrel Label...", "assign.shell_spandrel"),
                  ("Wall Hinge...", "assign.wall_hinge"),
                  ("Wall Auto Mesh Options...", "assign.wall_mesh")]),
        ("Gauge Properties", [("Line Gauge Properties...", "assign.line_gauge"),
                              ("Quad Gauge Properties...", "assign.quad_gauge")]),
        ("Pier Force Acceptance Criteria...", "assign.pier_criteria"),
        ("Spandrel Force Acceptance Criteria...", "assign.spandrel_criteria"),
        "-",

        ("Assign Objects to Tower...", "assign.tower"),
        ("Assign Objects to Group...", "assign.group"),
        ("Clear Display of Assigns", "assign.clear_display"),
        ("Copy Assigns", "assign.copy"),
        ("Paste Assigns", "assign.paste"),
    ]),
    # Load menu (CYPE 3D concept: loads are a step of their own between assigning
    # properties and analysing).  Area loads are load panels: click a floor / wall to
    # make one on it, or draw a panel over any polygon; joint and frame loads go on
    # the joints and frames (click, or the forms for the selection).
    ("&Load", [
        # one command per load kind.  Command first: set the load in Properties of
        # Object, pick the objects, Enter / right-click.  Objects first: select them,
        # then the command - the form shows their load to edit.  Workflow order: define
        # the patterns / cases / combinations first, then assign the loads.
        ("Load Patterns...", "define.load_patterns"),
        ("Load Cases...", "define.load_cases"),
        ("Load Combinations...", "define.combos"),
        "-",
        ("Area Load (Floors / Walls)", "tool.area_load"),
        ("Frame Load", "tool.frame_load"),
        ("Joint Load", "tool.joint_load"),
        ("Load Panel (draw / edit / move / copy / delete)...", "tool.panel_load"),
        ("Other Loads", _OTHER_LOADS),
        "-",
        ("Delete Loads on Selection...", "load.delete"),
        ("Load Panel / Area Load Report...", "load.report"),
        ("Show Loads...", "load.show"),
    ]),
    ("A&nalyze", [
        ("Check Model...", "analyze.check"),
        ("Set Active Degrees of Freedom...", "analyze.dof"),
        ("Set Load Cases to Run...", "analyze.cases_to_run"),
        ("Advanced Solver Options...", "analyze.solver"),
        ("Advanced Design and Response Recovery Options...", "analyze.recovery"),
        ("Analysis Model Defaults (end offsets, rigid zones, mesh check)...", "analyze.model_defaults"),
        ("Automatic Mesh Settings for Floors...", "analyze.floor_mesh"),
        ("Automatic Mesh Settings for Walls...", "analyze.wall_mesh"),
        ("Cracking Analysis Options...", "analyze.cracking"),
        "-",
        ("Run Analysis", "analyze.run", "F5"),
        ("Model Alive", "analyze.alive"),
        ("Modify Undeformed Geometry...", "analyze.modify_geometry"),
        "-",
        ("Last Analysis Run Log...", "analyze.log"),
        ("Last Analysis Problems...", "analyze.problems"),
        ("Equilibrium Check...", "analyze.equilibrium"),
        ("Lock/Unlock Model", "analyze.lock"),
        ("Analysis Model for Nonlinear Hinges...", "analyze.hinge_model"),
    ]),
    ("Dis&play", [
        ("Undeformed Shape", "display.undeformed", "F4"),
        ("Show Analysis Mesh", "display.mesh"),
        ("Deformed Shape...", "display.deformed", "F6"),
        ("Mode Shape...", "display.mode"),
        ("Force/Stress Diagrams", [("Support/Spring Reactions...", "display.reactions", "F7"),
                                   ("Frame/Pier/Spandrel Forces...", "display.frame_forces", "F8"),
                                   ("Shell Stresses/Forces...", "display.shell_forces", "F9"),
                                   ("Diaphragm Forces...", "display.diaphragm_forces"),
                                   ("Soil Pressure...", "display.soil_pressure")]),
        ("Energy/Virtual Work Diagram...", "display.energy"),
        ("Story Response Plots...", "display.story_response"),
        ("Combined Story Response...", "display.combined_story"),
        ("Response Spectrum Curves...", "display.rs_curves"),
        ("Plot Functions...", "display.plot_functions", "F12"),
        ("Static Pushover Curve...", "display.pushover"),
        ("Hinge Results...", "display.hinges"),
        ("Nonlinear Case Summary...", "display.nl_summary"),
        "-",
        ("Save Named Display...", "display.save_named"),
        ("Show Named Display...", "display.show_named"),
        "-",
        ("Show Tables...", "display.tables", "Ctrl+T"),
    ]),
    ("Desi&gn", [
        ("Steel Frame Design", _frame_design("design.steel", lateral=True)),
        ("Concrete Frame Design", _concrete_frame_design()),
        ("Composite Beam Design", _frame_design("design.composite_beam")),
        ("Composite Column Design", _frame_design("design.composite_column", change=False)),
        ("Steel Joist Design", _frame_design("design.joist", lateral=True)),
        ("Overwrite Frame Design Procedure...", "design.procedure"),
        "-",
        ("Shear Wall Design", [("View/Revise Preferences...", "design.wall.prefs"),
                               ("Assign Pier Sections...", "design.wall.pier_sections"),
                               ("View/Revise Pier Overwrites...", "design.wall.pier_overwrites"),
                               ("View/Revise Spandrel Overwrites...", "design.wall.spandrel_overwrites"),
                               ("Select Design Combinations...", "design.wall.combos"), "-",
                               ("Start Design/Check", "design.wall.start"),
                               ("Interactive Wall Design", "design.wall.interactive"),
                               ("Display Design Info...", "design.wall.info"), "-",
                               ("Reset All Pier/Spandrel Overwrites", "design.wall.reset"),
                               ("Delete Design Results", "design.wall.delete")]),
        ("Concrete Slab Design", [("View/Revise Preferences...", "design.slab.prefs"),
                                  ("View/Revise Flexural Design Overwrites...", "design.slab.flex_overwrites"),
                                  ("View/Revise Punching Check Overwrites...", "design.slab.punch_overwrites"),
                                  ("Select Design Combinations...", "design.slab.combos"),
                                  ("Select Stories for Slab Design...", "design.slab.stories"), "-",
                                  ("Slab Design Model (membrane floors)...", "design.slab.model"),
                                  ("Start Design", "design.slab.start"),
                                  ("Display Flexural Design...", "design.slab.flexure"),
                                  ("Display Punching Check...", "design.slab.punching"),
                                  ("Slab-Column Drift Check (ACI 318 18.14.5)...", "design.slab.drift_check"), "-",
                                  ("Reset All Flexural Design Overwrites", "design.slab.reset_flex"),
                                  ("Reset All Punching Overwrites", "design.slab.reset_punch"),
                                  ("Delete Design Results", "design.slab.delete")]),
        ("Deck / Precast Floor Check...", "design.deck.check"),
        "-",
        ("Live Load Reduction Factors...", "design.llrf"),
        ("Set Lateral Displacement Targets...", "design.drift_targets"),
        ("Set Time Period Targets...", "design.period_targets"),
    ]),
    ("De&tailing", _rebar_items() + [
        ("Bar Selection and Curtailment Rules", [("Beams...", "detail.rules_beams"),
                                                 ("Slabs / Mats / Footings...", "detail.rules_slabs"),
                                                 ("Column Stacks...", "detail.rules_columns"),
                                                 ("Walls...", "detail.rules_walls")]),
        ("Clear Detailing", "detail.clear"),
        ("Start Concrete Detailing", "detail.concrete"),
        ("Start Steel Detailing", "detail.steel"),
        ("Drawing Management", [("Drawing Sheet Setup...", "detail.sheets"),
                                ("Drawing Format Properties...", "detail.format"),
                                ("Drawing Sheet List...", "detail.sheet_list"),
                                ("Open Drawing Manager...", "detail.manager")]),
        ("Generate / Show Beam Groups", "detail.beam_groups"),
        ("Detailing Comments / Log...", "detail.log"),
    ]),
    ("&Window", [
        ("Panels (show / hide)", "options.panels_menu"),
        ("Toolbars (show / hide)", "options.toolbars_menu"),
        ("Show Model Explorer", "options.model_explorer"),
        ("Draw Toolbar (left palette)", "options.palette_menu"),
        ("Reset Default Layout", "options.reset_toolbars"),
        "-",
        ("Window Layout (1 - 9 model windows)", "options.windows_menu"),
        ("Move Active Window", "options.move_window_menu"),
        "-",
        ("Dark / Light Mode", "window.theme"),
        ("Graphics", [
            ("Color Objects By", "options.color_by_menu"),
            ("Graphics Colors", [("Display Colors...", "options.colors_display"),
                                 ("Output Colors...", "options.colors_output")]),
            ("Graphics Sizes (supports, lines, text)...", "options.sizes"),
            ("Moment Diagrams on Tension Side", "options.moment_tension"),
            ("Plan Diagrams: Positive Below / Right", "options.plan_positive_below"),
            ("Architectural Plan Options...", "options.arch_plan"),
            ("Show Crosshairs", "options.crosshairs"),
            ("Show Bounding Plane", "options.bounding_plane"),
            ("Show Value at Cursor for Assign/Design Info", "options.value_at_cursor"),
            "-",
            ("Restore Graphics Defaults...", "options.graphics_defaults"),
        ]),
    ]),
    ("&Options", [
        ("Display Units...", "options.units", "Ctrl+U"),
        ("Tolerances...", "options.tolerances"),
        ("Number Format...", "options.number_format"),
        "-",
        ("Auto Save Model...", "options.autosave"),
        ("Show Start Page at Startup", "options.start_page"),
        ("Allow Multiple Towers", "options.towers"),
        ("Animation Sound", "options.sound"),
        ("Use Multi-processing for Design/Results", "options.multiprocessing"),
        "-",
        ("Default Keyboard Shortcuts...", "options.shortcuts"),
        ("Save User Default Settings", "options.save_defaults"),
        ("Reset User Default Settings", "options.reset_defaults"),
    ]),
    ("&Help", [
        ("Structural Studio Help", "help.help", "F1"),
        ("Documentation...", "help.docs"),
        ("Structural Studio on the Web", "help.web"),
        ("News", "help.news"),
        ("Watch and Learn", "help.learn"),
        "-",
        ("Feature Status...", "help.features"),
        ("Installation Check...", "help.check"),
        ("Support Bundle...", "help.support"),
        ("About Structural Studio", "help.about"),
        ("Change Language", "help.language", "Ctrl+L"),
    ]),
]


def iter_commands(entries: Sequence[Entry] = None, path: Tuple[str, ...] = ()):
    """(menu path, label, command id, shortcut) for every command in the spec."""
    if entries is None:
        for title, items in ETABS_MENUS:
            yield from iter_commands(items, (title.replace("&", ""),))
        return
    for e in entries:
        if e == "-":
            continue
        label, target = e[0], e[1]
        if isinstance(target, list):
            yield from iter_commands(target, path + (label,))
        else:
            yield path, label, target, (e[2] if len(e) > 2 else None)


PLANNED_TIP = "Planned - not available in this version yet"
PLANNED_MARK = " (planned)"  # after the name of a menu entry that is not in this build


def command_title(text: Optional[str]) -> Optional[str]:
    """The name of a command for Undo / Redo: its menu text without "...", the typed
    shortcut ("Move  (MV)") and the & of the mnemonic."""
    import re
    if not text:
        return None
    t = re.sub(r"\s{2,}\(.*\)\s*$", "", str(text)).replace("&", "").replace("...", "").strip()
    return t or None


def guarded_call(fn, window=None, *args, name: Optional[str] = None):
    """Run a command; a model that stays locked (the user answered No to unlocking it) or
    an analysis still running is not an error: the command just does nothing, and the
    reason goes to the status bar.  ``name``: what Undo / Redo call the edits it makes."""
    from ..model import ModelError
    doc = getattr(window, "doc", None) if window is not None else None
    prev = getattr(doc, "command_name", None) if doc is not None else None
    title = command_title(name)
    named = doc is not None and title and not title.startswith(("Undo", "Redo"))
    if named:
        doc.command_name = title
    try:
        return fn(*args)
    except ModelError as exc:
        if getattr(exc, "code", None) not in ("MODEL_LOCKED", "ANALYSIS_RUNNING"):
            raise
        try:
            if window is not None and hasattr(window, "statusBar"):
                window.statusBar().showMessage(exc.message if hasattr(exc, "message") else str(exc), 6000)
        except RuntimeError:
            pass
        return None
    finally:
        if named:
            doc.command_name = prev


class MenuBuilder:
    """Builds the ETABS menu bar from :data:`ETABS_MENUS`.

    ``actions`` : command id -> existing QAction (shared with toolbars);
    ``commands``: command id -> callable (an action is made for it);
    ``menus``   : command id -> callable(parent menu) that fills a sub-menu
    (e.g. the theme choices).  Anything else becomes a disabled, *planned* entry.
    """

    def __init__(self, window: QtWidgets.QMainWindow, actions: Dict[str, QtGui.QAction],
                 commands: Dict[str, Callable], menus: Dict[str, Callable[[QtWidgets.QMenu], None]],
                 make: Callable[..., QtGui.QAction]):
        self.window = window
        self.actions = actions
        self.commands = commands
        self.menus = menus
        self.make = make
        self.planned: List[str] = []
        self.implemented: List[str] = []

    def build(self, menubar: QtWidgets.QMenuBar) -> Dict[str, QtWidgets.QMenu]:
        out = {}
        for title, items in ETABS_MENUS:
            menu = menubar.addMenu(title)
            menu.setToolTipsVisible(True)
            self._fill(menu, items)
            out[title.replace("&", "")] = menu
        return out

    def _fill(self, menu: QtWidgets.QMenu, items: Sequence[Entry]):
        for e in items:
            if e == "-":
                menu.addSeparator()
                continue
            label, target = e[0], e[1]
            shortcut = e[2] if len(e) > 2 else None
            if isinstance(target, list):
                sub = menu.addMenu(label)
                sub.setToolTipsVisible(True)
                self._fill(sub, target)
                if not any(a.isEnabled() for a in sub.actions() if not a.isSeparator()):
                    sub.menuAction().setToolTip(PLANNED_TIP)
                    sub.menuAction().setEnabled(False)
                    sub.menuAction().setText(label + PLANNED_MARK)
                continue
            if target in self.menus:
                sub = menu.addMenu(label)
                sub.setToolTipsVisible(True)
                self.menus[target](sub)
                self.implemented.append(target)
                continue
            menu.addAction(self.action(target, label, shortcut))

    def action(self, cid: str, label: str, shortcut: Optional[str]) -> QtGui.QAction:
        a = self.actions.get(cid)
        if a is not None:
            if a.property("menu_text") is None:  # ETABS wording; the first menu that uses it wins
                a.setProperty("menu_text", label)
                a.setText(label)
            if shortcut:
                old = a.shortcut().toString()
                a.setShortcut(QtGui.QKeySequence(shortcut))
                if old and old != shortcut:  # (its tooltip named the key it had: the key it has now)
                    tip = a.toolTip()
                    for was, now in ((f"({old})", f"({shortcut})"), (f"({old},", f"({shortcut},")):
                        tip = tip.replace(was, now)
                    a.setToolTip(tip)
            self.implemented.append(cid)
            return a
        fn = self.commands.get(cid)
        if fn is not None:
            a = self.make(label, lambda _=False, f=fn, t=label: guarded_call(f, self.window, name=t), shortcut)
            self.actions[cid] = a
            self.implemented.append(cid)
            return a
        # (told in its text, not only by its grey: a command that is off for now - no model, no
        # selection - is grey too, and is not the same thing - P-M)
        a = QtGui.QAction(label + PLANNED_MARK, self.window)
        a.setEnabled(False)
        a.setToolTip(PLANNED_TIP)
        a.setStatusTip(PLANNED_TIP)
        a.setProperty("planned", True)
        self.actions[cid] = a
        self.planned.append(cid)
        return a
