# ETABS-compatible conventions implemented

Source: *CSI Analysis Reference Manual* (rev. 18, 2017) and the *ETABS Software
Verification* manual shipped with ETABS 21 (public documentation).  Page numbers refer
to the Analysis Reference.

| Topic | Rule implemented | Where | Source |
|---|---|---|---|
| Global axes | right-handed, +Z up | everywhere | ch. III |
| Frame local axes | 1 = I→J; 1-2 plane vertical, 2 has +Z sense; vertical members (sin < 1e-3): 2 = +X; coordinate angle rotates 2-3 about +1 | `mesh/geometry.frame_axes` | p.109-110 |
| Section properties | A, J, I33 (bending in 1-2), I22 (bending in 1-3), As2, As3; zero shear area = shear deformation ignored | `model/properties.FrameSection`, `engine/elements/frame` | p.116 |
| Property modifiers | section-level × object-level multipliers for A, As2, As3, J, I22, I33, mass, weight | `mesh/mesher._section_props` | p.123 |
| Insertion points | cardinal points 1-11 + joint offsets; rigid links joint→centroid; local axes re-derived when the axis direction changes | `mesher._build_frame_elements`, `FrameFormulation.T_off` | p.125-127 |
| End offsets / rigid zone | flexible length Lf = L − rigid·(ioff+joff) for bending and shear only; axial and torsion use the full length; a moment/shear release makes that end offset fully rigid; output only on the clear length | `FrameFormulation` | p.127-131 |
| End releases | U1..R3 at either end, partial fixity springs, unstable combinations rejected; not available on fiber (nonlinear) members - such a member is refused before the run with UNSUPPORTED_FIBER_RELEASE, never replaced by an elastic one | `FrameFormulation.condense` | p.131-132 |
| Span loads | concentrated / trapezoidal partial loads, global or local, projected option; consistent (interpolation-based) equivalent nodal loads | `FrameFormulation.fixed_end_load_vector` | p.135-139 |
| Internal force sign | P tension +, V2/V3/T positive on the +1 face in the + local directions; positive M3 causes compression on the +2 face; M2 is positive for the 1-3 plane bending a positive V3 produces (opposite of the right-hand moment about +2 - checked against SAP2000 Ex. 1-004 and OpenSees) | `FrameFormulation.internal_forces` | p.143-144 |
| Section force at a point load | value just after the load, except at end J (the element end force, value just before) - SAP2000 lists both values at a load station | `_load_resultant_left` | SAP2000 Ex. 1-001, 1-003 |
| Unstable structures | equations whose pivot drops below 1e-12 of the largest are reported (joint + DOF) as "unstable or ill-conditioned", results are still produced (SAPFire behaviour) | `engine/kernel.py`, `Solver._report_instability` | OpenSees cross-check |
| Frame mass | lumped half-half at I and J, translational only; ρA·mod + mpl | `FrameFormulation.lumped_mass` | p.134 |
| Self weight | w·A·mod + wpl, global −Z, pattern self-weight multiplier; beams/braces (not columns) weigh — and carry mass — only on the clear length between end offsets (as ETABS): weighed length = clamp(L − ioff − joff, 0, L) whatever the rigid-zone factor, so a member with offsets weighs less than w·A·L by design (e.g. 21.6 kN instead of 25.92 kN when the offsets take 1/6 of the length); checked against an ETABS 21 export (TwoTowers: Dead base FZ 3154.56 kN equal, periods within 0.5 %) | `mesher`, `assembly.load_vector_full` | p.134 |
| Springs to the ground | point, line, area springs, links, one-way springs: see `docs/SPRINGS.md` | `mesh/supports.py`, `engine/springs.py` | independent checks, tests/unit/test_springs_engine.py |
| Diaphragm constraint | u1j = u1i − r3i Δx2, u2j = u2i + r3i Δx1, r3i = r3j (master-slave transformation); virtual master; mixing restraints and constraints rejected | `assembly.Assembler._number_dofs` | p.53-54 |
| Automatic story mass | area mass lumped to mesh nodes; analytical polar inertia of each area object enforced at the diaphragm master | `mesher._build_constraints` | p.334 (mass source), verification Ex.4 |
| Mass source | element self mass, added mass, mass from load patterns (gravity loads / g), lateral-only option (ETABS default) | `MassSource`, `assembly.mass_full` | p.334-336 |
| Gravity constant | 9.80665 m/s² SI; ETABS text import sets 386.4 in/s² (kip-in) / 32.2 ft/s² | `AnalysisOptions.gravity` | verification Ex.4 |
| Modal analysis | eigenvectors, mass-normalised (φᵀMφ = 1); participation factors and mass ratios about the centre of mass | `solvers.modal` | p.375-378 |
| Response spectrum | function in g × scale; constant extrapolation outside the defined periods; CQC/SRSS/ABS modal combination; SRSS/ABS directional combination; U1/U2 rotated by the case angle | `solvers.response_spectrum` | p.385-392 |
| Load combinations | Linear Add / Envelope / Absolute / SRSS / Range with max-min pairs; spectrum cases contribute ±max | `results.Results._combine` | p.351-353 |
| Shell element | planar 4-node; MITC4 transverse shear; membrane = bilinear + QM6 incompatible modes + drilling DOF tied by a Hughes-Brezzi penalty γ = 0.7·G·t, fully integrated, with the incompatible modes included in the penalty's continuum rotation (no locking in in-plane bending); thin = DKQ discrete Kirchhoff quadrilateral (Batoz & Tahar 1982, right-hand nodal rotations, shears from moment equilibrium), thick = MITC4 with the actual shear; f11…v23 modifiers | `engine/elements/shell` | ch. X; calibrated on ETABS 21 Ex.15 |
| Shell resultants sign | CSI: S11 = F11/t − 12·M11·x3/t³ - positive M11/M22/M12 compress the +3 face (gravity slab: positive at mid-span, negative over beams/walls); V13/V23 from equilibrium (sign not yet checked against CSI) | `engine/elements/shell.resultants` | CSI Analysis Reference, shell internal force output |
| Wall meshing (ETABS import) | `OBJMESHTYPE DEFAULT` walls are one shell element per wall panel, as ETABS does (finer meshes converge to the SAP2000 refined-mesh values instead) | `io/e2k._area_assign` | ETABS 21 Ex.15 results |
| Insertion point stiffness | cardinal-point offsets transform the frame stiffness only with `TRANSFORMSTIFF "Yes"`; otherwise the member acts on the joint line (spandrels in a rigid diaphragm carry P = 0, as in ETABS) | `io/e2k._line_assign` | ETABS 21 Ex.15c |
| Coincident joints | an unconnected point object at the location of another point stays a separate joint (load points tied only through the diaphragm) | `mesher.build` step 1 | ETABS 21 Ex.15 |
| Released DOFs without stiffness | a released rotation of a member with I = 0 (truss) is disconnected, not an error | `FrameFormulation.condense` | ETABS 21 Ex.10/11 |
| RS base reactions | combined from the modal base totals (CQC/SRSS/ABS/NRC 10 %), not summed from support envelopes | `solvers.response_spectrum` | ETABS 21 |
| NRC 10 % modal combination | modes within 10 % in frequency add 2·|Ri·Rj| | `solvers._correlation` | Reg. Guide 1.92 / ETABS `NRC10` |
| Automatic end offsets | rigid-zone factor with "automatic from connectivity": column top offset = largest beam depth framing in; beam/brace end offset = half the column dimension in the beam direction | `mesher._auto_end_offsets` | p.128 |
| Cardinal point 0 / absent | centroid (10) | `io/e2k._line_assign` | verification Ex.9 |
| Diaphragm master | placed at the centre of lateral mass of the diaphragm (eccentric masses keep their coupling) | `assembly._place_masters_at_center_of_mass` | p.53 |
| Auto base restraints | ETABS text import: generated mesh nodes at the base level are fully restrained; mesh nodes generated at a story level join that story's diaphragm; restrained joints are dropped from diaphragms with a warning | `mesher.build` | ETABS behaviour |
| Area local axes | 3 = normal from node order (floors forced to +Z); 1 horizontal (global +X for horizontal elements) | `geometry.shell_axes` | p.185-186 |

## Nonlinear analysis conventions

| Topic | Rule implemented | Where | Source |
|---|---|---|---|
| Hinge sign | hinge moment and rotation in the CSI M3 / M2 sign convention of the member end (positive M3 compresses the +2 face) | `elements.FrameHinge` | CSI Analysis Ref., frame hinges |
| Hinge backbone | B-C-D-E as (plastic deformation, force), optional scale factors; rigid-plastic (stiffness = rigid_factor x 6EI/L) | `builder.NonlinearBuilder.hinge` | CSI hinge properties |
| Hinge states | A-B, B-C, C-D, D-E, >E from the total deformation; performance <IO, IO-LS, LS-CP, >CP from the plastic deformation | `FrameHinge.state_label/performance` | CSI pushover tables |
| Acceleration loads in pushover | F = -M r a (as linear acceleration loads): use a negative scale to push in +X | `runner.nonlinear_static` | CSI acceleration loads |
| Mode load | F = scale x M phi, phi normalised to a unit maximum translation | `runner.nonlinear_static` | CSI "Mode" load |
| Continue from a case | all loads of the previous case stay applied; geometric nonlinearity of the new case | `NonlinearRunner._start` | CSI nonlinear staging |
| Time-history base motion | relative-displacement formulation, uniform excitation; U1/U2 rotated by the load angle | `runner.time_history` | CSI time history |
| Linear TH | zero initial conditions; modal method exact for piecewise-linear loading | `runner.modal_time_history` | CSI linear modal TH |
| Concrete frame reinforcement (Design > Concrete Frame Design) | design data, not a section property. **Beams (2026-12-09): a beam's bars are a property of the beam, span by span - no beam rebar sets.** A span is the part of a beam line between two supports, a cantilever the part beyond the last; each frame of a span carries the bars of the whole span (`Frame.rebar`, `SpanRebar`), kept along the frame's own direction (start: the support at its I end; a frame drawn the other way carries it mirrored, `read_span` / `write_span` give it along the line), so copies, divides and replicates keep them. A span has three zones - start support, midspan, end support (a cantilever one, its whole length) - each a `BeamZone`; materials, cover, aggregate, corner bars, reaches, status (locked: given; unlocked: to be designed, kept aside) and tag are the span's. What each end is comes from the structure (`end_info`, the reason shown): the beam's end released for M3 (no spring) - pinned; the beam going on over the support into the next span or a cantilever (that end not released) - takes moment; built into a column or wall - takes moment; a restraint holding the rotation the line bends about - takes moment, else pinned; resting on a girder (a beam support) - pinned (its torsion not counted on); a cantilever's support always takes moment, its tip is free; the user may set moment / pinned (kept, the model's answer said). Top bars reach (`zone_layout`): end_zone x L (L/4) from a support at the end of the line or a pinned end, support_zone (L/3) x the longer span (at most L/2) where the beam goes on, max(L/3, the cantilever) at a cantilever's support, shared in proportion where they meet. Add/Edit Beam Rebar (as Assign: select, or pick then Enter / right-click): the spans of the selected concrete beams, along one beam line, one after the other (else told why: `pick_spans`); a tab per span with its two ends (changeable), tag and cards; over a support that takes moment the top bars of the two spans shown are one set (edited on one side, the other follows) and, on OK, the span beyond the selection takes them too (a box, on by default); the section of the beams shown and New Section... as in the column window; one undo step (a section change: a model change, the analysis run again). The closer stirrups at the supports have zones of their own, apart from the top bars' reach (`stirrup_zone`, `stirrup_layout`): 2h from the support's face by default (ACI 318-19 18.6.4.1; h the span's depth, the face from the support's width along the line), or L/4, L/5, L/3 from the support, or as far as the top bars reach (the beam rebar sets turned into spans keep this, as they were drawn); each card's stirrups are over its stirrup zone, drawn and dimensioned on a line of their own under the spans. The window (reworked 2026-12-09, `beam_rebar_dialog`, `beam_elevation`): a span drawn in pieces is one span - all its pieces selected, else told (`pick_spans`); what the spans shown share above (materials, cover, aggregate, status); a tab per span (made when first opened: the window opens quickly) with its section (+ New Section...), tag, its ends as the model gives them (shown, not set here: change the model's releases / restraints / supports), how far its top bars reach from each support (typical, L/4, 0.3L, L/3, L/5 or a length of your own from the support's centre line: `start_reach` / `end_reach`), where the midspan's extra bottom bars stop (L/8 by default, 0.15L, L/5, L/10, where the top bars stop, or a length: `bottom_cut`, `bottom_layout` - apart from the top bars), how far the closer stirrups go (`stirrup_zone`, or a length from the face), and a card per section numbered along the spans shown (1, 2, 3 | 4, 5, 6 ...); the 2 corner bars of each card's 1st layers always there, of any size (the count fixed: `lock_count`). Over a support that takes moment the top bars of the two sides are one set: edited on one side the other follows (a tab not opened too), and a span beyond the ones shown takes them on OK whenever they differ (told) - so the two sides never differ. The elevation (`build_drawing`, `SpanElevationView`): the spans shown and up to 2.5 m (45 % of a shorter one) of the ones beyond, cut with break lines, to one scale both ways as large as the height allows (scrolled sideways; an overview with a box when they do not fit; Fit all in the width); a column below and / or above as it is, a wall, a girder cut, a restraint, a column standing on the beam (a load: not a support - `_support_kinds` counts a column's upper end only); the grid lines crossing (`grid_crossings`); the span picked shaded (a click picks one); the corner bars through each span, the top bars over a support reaching their own length into each side, the midspan's bottom bars between their cut-offs, hooks into the far face (less the cover) at the end supports and at a cantilever's tip; the stirrups at their spacing over their own zones; numbered cuts; chains of the top bars, spans, bottom bars and stirrup zones. A column smaller above (ACI 318-19 10.7.4, `offset_notes`, drawn in the stack): a face set back less than 75 mm - the bars bent over at no more than 1 in 6 below the floor, ties within 150 mm of the bends (10.7.4.1, 10.7.6.4); 75 mm or more - the bars stop at the floor (hooked in) and separate dowels lap with those above (10.7.4.2); larger above - dowels. The project's rebar cover (later 2026-12-09): Design > Concrete Frame Design > View/Revise Preferences (`ConcreteFramePrefs`: beams to the stirrups, 30 mm by default; columns to the ties, 40 mm); a span's or column's bars follow it unless overridden in its Rebar window (`cover_own`; `follow_project_cover` when it changes); schema 2.9 - files before: a cover other than the default is the member's own (`mark_own_covers`). The elevation's overview (with the grid lines) only when the spans picked do not all fit in the view, else they are scrolled into view; a straight bar that stops in a span simply ends (no tick); the windows' wording kept short. Master sections (2026-12-09, schema 2.10): a section card can be a Master; another can be Same as a master of the window (`SpanRebar.masters`, `same_as`: zone -> "frame:zone", the zone as the master frame's own, `zone_ref` / `resolve_ref`) - its bars follow the master and are not edited there; over a support the other side still follows (one set of bars) and a section whose bars that changes is no longer the same (told); a master unticked leaves its followers their bars, their own; on OK the spans of the line not shown follow their masters (`follow_masters`); Copy Beam Rebar does not copy masters or links. Seismic detailing (2026-12-09, schema 2.11, `model/seismic.py`): one switch for the project in Design > Concrete Frame Design > View/Revise Preferences (`ConcreteFramePrefs.seismic`, on by default; `seismic_frame` special | intermediate) - on: the beams' closer stirrups over their stirrup zone (at least 2h from the face, told when shorter) and the columns' closer ties at each end (`column_end_ties` -> spacing, bottom length, top length: the column's own spacing or the frame's limit rounded down to 25 mm; each end over lo - Standard - or its own length, `end_length` / `ColumnRebar.end_length_top` (schema 2.12; files before: the one length at both ends); each end's length drawn beside it in the stack and checked against lo), no farther apart than ACI 318-19 allows - special: beams 18.6.4.4 (d/4, 6 db / 5 db above fy 420 MPa, 150 mm), 18.6.4.6 (d/2), columns 18.7.5.3 (b/4, 6 db / 5 db, so = 100 + (350 - hx)/3 within 100 - 150 mm), 18.7.5.5 (beyond lo: 6 db, 150 mm); intermediate: beams 18.4.2.4 (d/4, 8 db / 6 db, 24 dtie, 300 mm), 18.4.2.5, columns 18.4.3.3 (8 db / 6 db, 24 dtie, b/2, 300 mm) - said in the windows (the limit on each spacing's tooltip) and by Check Model (REBAR_SEISMIC_SPACING); a new span's support stirrups start at the limit; off: no closer zones (each beam section's stirrups over its own zone, `stirrup_layout`; the columns' ties at one spacing). A guide to the detailing, not a strength check. Define > Project Settings (2026-12-10, schema 2.13, `model/project_settings.py`, `app/project_settings_dialog.py`): one window for the project's global settings - Project (its information; Project Information... opens it), Standards (`ProjectSettings` concrete_code / steel_code / seismic_code, each saying what in the program uses it - steel and seismic loads not used yet), Materials (the material a new frame section, slab section and new bars start from: `default_material` - the project's if still in the model, else the first of its type; ties: plain bars first), Rebar (the covers: beams to the stirrups, columns to the ties, slabs to their bars' centre - `slab_cover`, the slab checks' effective depth where the slab section gives none, 30 mm by default; and, read only, per bar size the development and lap lengths and hooks for the default frame concrete and bars - ld / ld top 25.4.2.3, class B laps 25.5.2, ldh 25.4.3.1 with psi_r 1.6, psi_o 1.25, psi_c f'c/105 + 0.6, at least 8 db and 150 mm, hooks Tables 25.3.1 / 25.3.2: `detailing_rows`; each member uses its own concrete, bars and cover), Seismic (the switch and the frame); OK keeps all in one undo step (design data: results kept). Design > Concrete Frame Design > View/Revise Preferences opens the same window on Rebar (`ConcretePrefsDialog`). Files before 2.13: the settings as new (the first material of each type). Added the same day (schema 2.14): a Units page - the project's default units in detail (`UnitsEditor`, as Options > Display Units: the model units and the display units per item; `ProjectSettings.units` / `display_units`, none set until chosen), the model switched to them on OK when ticked (a step of its own); the units button in the lower right offers Project default (switches to them) and Make These the Project Default; the cold-formed steel standard (AISI S100-16) and default material apart from hot-rolled steel (a new cold-formed shape takes it: `material_for(model, kind, shape)`); a wind-load standard apart from the seismic one (ASCE 7-16 or DPT 1311-50; not used yet - wind loads are set in their load patterns); local regulations as an option on top of the standards, any number ticked together (`also_meet`, `stricter`: the strictest of those ticked governs where stricter than the standard, where all are silent the standard) - built in: Thailand, with only the provisions read from its Ministerial Regulations themselves (B.E. 2566: load combinations, strength reduction factors, live loads, fire resistance and its cover in separate announcements; B.E. 2564: earthquake), none of which sets a value the program uses yet, which the window says; other countries' regulations can be added, edited and removed (`local_laws`: name and rows of clause / what it sets / note / values - "item = value" separated by ; - kept with the project, for the record - no values read from them yet); Values... (or a double-click on a regulation or provision) shows what each provision sets (`law_details`, `LawValuesDialog`) - for Thailand the values as MR 2566 writes them, read from its text (Royal Gazette vol. 140, part 54 Kor): allowable-stress and strength load combinations (clauses 6, 7), strength reduction factors with / without specified construction QC (8), minimum live loads (11), reductions and impact (13 - 16), simple wind pressures (17), fire resistance hours (23; the cover for it by announcement, 24); MR 2564 not entered yet; the Materials page has Define Materials... beside it (the lists refreshed after); the development / lap lengths and hooks by the standard chosen (`detailing_code`: ACI 318-19, or ACI 318-14 - no psi_g, simplified 25.4.2.2, general 25.4.2.3, ldh 0.24 fy db / sqrt(f'c) with the 25.4.3.2 factors 1.0); a value typed over the code's is the bar size's own (`detailing_own`, metres, blue in the table, the code's in its tooltip; Reset to code clears them) and is used for every member whatever its concrete (`apply_own_lengths` in `set_lengths`: the Rebar windows, schedules and tables, noted "by hand"; renaming the bar size carries them); a picture beside the table (`app/detail_pictures.py`) shows what the value picked measures (straight ld and ld top, lap, ldh with its 12db, standard hook D and extension, the tie's 135-degree hook) with that bar size's values - drawings, not to scale. The Rebar windows' Checks panel (2026-12-09, `app/checks_panel.py`): at the bottom of the beam and the column window, what is wrong with the bars given - Where (span · section number / column (storey)), Problem, Standard (the clause named in the message, split out: `split_clause`) - warnings (fit, stirrup legs, seismic spacing, 2h / lo, bottom bars into a support) and notes (support bars carried on OK, a section no longer the same as its master, a lap of two sizes, offset bends); every span / column of the window, not only the tabs opened; folded to one line (the count and the first), open to its rows (1 - 5, then it scrolls; the open / folded kept in the settings); a row clicked shows its span's tab / column. The rebar windows are kept small (2026-12-09; room for the design to come): they open within 1340 x 760 (a 1366 x 768 screen); the beam window's section cards put the drawing beside the bars (`PositionPanel(compact=True)`), each card's title on its Master line, the length rules folded into one line with their summary (open / folded and the elevation's share of the height kept in the program settings, `beam_rebar/*`), the ends short with their reasons in the tooltip, the note beside OK / Cancel; the elevation's rows are tight (the unit top left); the column window has the faces and the legs on one row each, the end ties on one row, the circular row only for a circle. Copy Beam Rebar to Other Beams: the selected beam's span (one, with bars) to the beams picked next - only those of the same section size (shape and dimensions); mirrored when the ends match that way; ends that differ and the spans skipped are told (`copy_to_spans`). Remove Rebar from Selection takes a beam's bars off its whole span. Check Model (`span_problems`): REBAR_SPAN_MISMATCH (a span's frames carry different bars or some none), REBAR_SUPPORT_MISMATCH (the top bars either side of a support that takes moment differ), REBAR_BOTTOM_INTO_SUPPORT (bottom bars at a support less than 1/3 of the midspan's into a pinned support, 1/4 into one that takes moment, ACI 318-19 9.7.3.8.1), REBAR_BARS_DONT_FIT, REBAR_SET_INCOMPLETE, REBAR_MARK_SIZE, REBAR_SET_NOT_CONCRETE / REBAR_NOT_BEAM / REBAR_NO_SPAN, REBAR_TAG_CONFLICT (one tag on spans of different details). Auto Tag Beams and Columns: the spans with the same details (one section size, the same ends, the same bars - either way round) share a tag (`auto_tag_spans`), locked tags kept. The Rebar Table has a row per span (span, ends, the three zones). Show Rebar in Windows: a beam's tag (or "rebar"), N.A without bars. Show Rebar in 3D (2026-12-10; Design > Concrete Frame Design, and the right-click Rebar menu: `app/rebar_3d.py`, `app/rebar_3d_view.py`): a window of its own with the whole building drawn faintly with its real sections (every frame, the floors and walls - an opacity slider, 12 % to start; floors / walls can be hidden; depth peeling) and inside it the bars of the members selected (none: every member with bars; members without bars show none), each a tube of its own diameter: the beams' bars and stirrups laid out as the beam window draws them (reaches, cut-offs, layers at their least gaps, `layer_xs`), a standard 90-degree hook into the far face at a line's ends, the stirrups from 50 mm off a face at each zone's spacing closed with two 135-degree hooks at a top corner (along the corner's bisector) and their inner legs as cross ties (a 135 and a 90-degree hook); the columns' bars around the faces lapped into the column above by their class B lap (`set_lengths`: the project's standard and lengths given by hand), at the top of a stack turned into the floor by a standard hook (up to cover + 2 db under the top), their ties at the closer spacing over each end (`column_end_ties`) and the column's own between, closed by 135-degree hooks, cross ties for legs beyond 2. Every bend at its least inside diameter (centre-line radius (bend + db) / 2, `fillet`) and every hook with its extension past the bend by ACI 318-19 Tables 25.3.1 / 25.3.2 or the values given by hand (`hooks_of`). A click on a bar names it (size, diameter, member, centre-line length). Not drawn: footings' bars, cranks at laps. Later the same day: navigated as the model's 3-D windows are (`navigation.py`: right drag turns as a turntable with +Z up, middle drag pans, Shift + middle drag turns, the wheel zooms at the pointer as close as wanted - the focal point follows, the near plane with it -, a double click on the wheel fits; the arrows turn, Ctrl + arrows pan, + / - and Shift+F2 / Shift+F3 zoom a step, F3 the full view, Home and Ctrl+Shift+F3 the 3-D view, Ctrl+Shift+F1 / F2 plan / elevation; a left drag turns too, a left click names a bar); the ties drawn as bent round their bars (`hoop_2d`, `cross_tie_2d`): each corner bent round its corner bar at the larger of the code's least bend and the bar (centre-line radius), the bar resting against the bend (`hug`: (R - tie/2 - bar/2)(1 - 1/sqrt 2) in from the straight legs each way), both 135-degree hooks wrapping the hooked corner's bar and running into the core at 45 degrees, cross ties beside the bars they hold, a 135-degree hook round one and a 90-degree hook round the other, each bar resting against the outer side of its bend. Beam rebar sets of earlier versions are turned into the spans' bars when a file is opened (`convert_beam_sets`, told; no bar changed: a span's start / end take the set's section at that support, its midspan the set's midspan, a cantilever the set's section 4), and by Add/Edit Beam Rebar for one still in memory (undoable). Schema 2.8 (`Frame.rebar`). **Columns (2026-12-09): a column's bars are a property of the column - no column rebar sets.** Each column (one storey of a stack) carries its own bars and ties (`Frame.rebar`, `ColumnRebar`: the fields of a column set without a name). Add/Edit Column Rebar (as Assign): the selected concrete columns, one above the other in one stack (else told why: `pick_columns`); the whole stack drawn beside (the columns shown strong, the others with their tag or N.A; a click picks a tab); a tab per column with its section (changeable, New Section...), bars, ties - closer at the ends over a length, lo of ACI 318-19 18.7.5.1 (the larger of the section's larger side, 1/6 of the clear height - the length less the deepest beam at its top - and 450 mm) at a click and told when shorter -, tag, Same bars as the column below, and a note where the bar size changes at a floor (a lap of two sizes: the larger of ld of the larger bar and the lap of the smaller, ACI 318-19 25.5.1.4); a column without bars starts from the one below; one undo step. Copy Column Rebar to Other Columns: the same section size only (`copy_to_columns`); Remove Rebar from Selection takes them off. Check Model (`column_problems`): incomplete, undefined sizes, bars that do not fit, bars on a member that is not a concrete column; REBAR_TAG_CONFLICT. Auto Tag gives the columns with the same section size and bars one tag (`auto_tag_columns`). The column rebar sets of earlier versions become each column's bars on open (`convert_column_sets`, told) and by Add/Edit Column Rebar for ones still in memory (undoable). (The rebar set text below is the earlier way, kept to read older files: its windows, Assign and Renumber are off the menus.) rebar sets (code: marks; `model.design.beam_reinforcement`, `column_reinforcement`) assigned to frames (`Frame.reinforcement`). A rebar set is the bars of one place - a run of whole spans (and cantilevers) one after the other along one beam line, or a run of columns one above the other in one column stack; bars like another place's are copied, not shared (Assign ... Rebar Set > Bars of a new set; Bars like the set > Copy its bars here). Assign Beam / Column Rebar Set: a new set for each place (whole line / whole spans / picked beams; whole stack / picked columns), a set of the schedule (a further place gets a copy, the set keeps its own place; a run cut in two copies the set to the second part), or none. Locked: the bars given are the frames' bars (to be checked by the concrete design); unlocked or none: to be designed (the bars kept aside) - neither is a strength check: the concrete frame design is not available yet, said with the state in the windows, the table (Strength check: not run) and the export; Lock / Unlock All Rebar Sets, and those of the selection. The set's own name runs BS# / CS# as sets are made (`auto_name`); Renumber Rebar Sets renames those by place (story from the bottom, y, x), keeping the names the user gave. The tag (`label`: the name in the drawings and reports) is apart from the set's name and from the analysis and design: optional, typed (then locked) or given by Auto Tag Rebar Sets - one tag for the sets with the same details (section sizes and bars), from the smallest section up (then the least steel, then the place), optionally a run per floor with its number in front (2B1: levels numbered from the base), locked tags (`tag_locked`) kept and given to the same details; a tag shared by sets whose bars differ is told when the drawings and reports are made (`label_conflicts`), not by Check Model. A beam set has the sections of the typical beam details only (2026-12-08): 1 midspan of an end span or a simple beam (`mid`), 2 interior support (`interior`), 3 midspan of an interior span (`mid_int`), 4 a cantilever with its support (`cant_supp`, top bars reaching the greater of L/3 of the span and the cantilever's length), 5 end support (`end`) - those its beams have, never more, whatever their sizes (`set_zone_keys`); the bars are checked in every size. Files before schema 2.7 (`migrate_beam_sections`, on open, told): bars kept by size (`position|section`) - the sizes with the same bars stay one set, each size with other bars gets a set of its own with them; a `cantilever` section whose bars differ from its support's - the cantilever gets a set of its own with them as its section 4; no bar is changed (`mid_int` falls back to `mid`). A layer is groups of bars of any sizes (`BarLayer` count / size, extra / extra_size, `more`: 4-DB20 + 1-DB16 = 2 DB20 corners + 2 DB20 + 1 DB16), each group laid half at each side inward in turn, an odd one in the middle; its fit counts each size (`layer_fit`) with the clear gaps all the same - the drawing lays the bars the same way (`layer_xs`); written with the groups of a layer joined by + and the layers by / (4-DB20 + 1-DB16 / 2-DB16). The elevation draws every layer at its depth (the next a clear gap max(db, 25 mm) in - the gap the depth check uses, `layer_gap`; the bars of each span at its own set's cover) and the bars beside the corners as a line just inside the corner bars over their part, redrawn as the schedule is edited. The 2 top and 2 bottom corner bars are the set's (`corner_top`, `corner_bottom`), the same at every section: each 1st layer is the corners + bars between (older sets take the commonest 1st-layer size, the bar count kept: `apply_corners`; a section that differs is REBAR_CORNER_BARS). A beam set is of one depth: a span of another depth is another place (assigning gives it a set of its own; a set over depths is REBAR_SET_SHARED). Top and bottom bars take any number of layers (`top_more`, `bottom_more` beyond the 2nd), clear gaps between layers max(db, 25 mm) (ACI 318 25.2.2), at most the layers that fit the depth with the other side's (`max_layers`; beyond: REBAR_BARS_DONT_FIT). A set stays one place through edits of the model: frames copied, pasted or replicated with their set, or a set cut in two by a deleted span, get copies of the set (`keep_sets_apart` in `Document.edit`, told in the messages); a set that loses its place to another assignment is removed (told, undoable); a set no frame carries is noted (REBAR_SET_UNUSED, shown "(no place)" in the list). A renamed frame section keeps a set's sections of that size (`rename_section_in_sets`). Details compare by the bars however the groups are split (`signature`) and only in the sections a set's place has (`used_zone_keys`). In the schedule each section is a card with its fixed number 1-5 (the elevation's cut marks the same); "Same bars as section N" copies another section's bars (the two stay two sections). A position kept by size only falls back to the first size's bars (`zone_for`). The rebar sets windows never exceed the screen (the sections and the body scroll); the elevation writes every part's bars, a line for each layer when a part is narrow. Schema 2.7 (2.6: layers in groups, corner bars, tags; 2.7: sections 1-5 only, earlier ones moved as above). Rebar sets are for concrete members (a section of a Concrete material) only: Assign and the right-click menu leave other members as they are - before and after the spread along spans / lines / stacks (told); a set on another member is REBAR_SET_NOT_CONCRETE (and none takes it off). Design > Concrete Frame Design (2026-12-09): Add/Edit Beam Rebar / Add/Edit Column Rebar work as Assign - the members selected first, or picked after (Enter / right-click) - then the window opens on their bars: members with no set get a new one (Add); just one set's members open it (Edit); part of one set - asked: the set as a whole, or a set of their own from its bars (`add_rebar`, `_rebar_choice`); members of several sets, or some with none - a window lists every set with how many of its members are selected: edit the one chosen as a whole, or a set of their own for the selected (they leave their sets) from the bars of the set chosen or the usual starting bars, the set most of them carry the first guess (`RebarChoiceDialog`, `sets_in_selection`); Remove Rebar from Selection takes the set off the selected beams (whole spans) and columns - to be designed, a set left with no member deleted (`remove_rebar`); the right-click menu has both; Manage Beam / Column Rebar Sets look through and edit all; Assign, beam lines, Auto Tag, Renumber and Lock / Unlock are under More Rebar Set Commands. Add and Copy in the rebar sets windows work as Assign (2026-12-08): the edits so far are applied, the window closes, the beam spans (whole spans) / columns are picked in the model, Enter or right-click makes a new set on them (Copy: with the bars of the set shown) and opens the window on it (`new_rebar_set_for`); without a model window (a bare dialog) Add makes an unplaced set as before. The section of the members is shown and changed in the windows (2026-12-09): the beam window names the section of the set's beams (several: named, one may be given to all) and gives another to all of them; the column window names each storey's (picked in the stack) and gives that storey another; a change is applied on OK as a change of the model (the analysis is run again; `section_changes`, drawn at once); New Section... makes a frame section the project lacks from a form started from the one shown (named by its sizes), stores it at once (its own undo step, kept if the window is cancelled) and gives it (`new_section_like`). No section is chosen: each section card draws the section of the set's own beams at its position (the narrowest where they differ; `_position_sections`), the column window the picked storey's. A set lacking its rebar grade or bar sizes is REBAR_SET_INCOMPLETE (its members named) and a new one is left unlocked until complete (`missing_data`); one tag on sets with different bars is REBAR_TAG_CONFLICT, marked in the table and asked before an export (`label_conflicts`); a set made with the bars of another does not take its tag. Tags keep letters of any script with their marks (Thai too), digits and . _ - (`clean_tag`, the Tag field and Auto Tag alike; a prefix that would change is shown before Auto Tag runs); Auto Tag's base floor number 0 is 0. A circular column's steel (Auto Tag order) is its bars around. The section draws the stirrup's inner legs (legs - 2) as they are bent (2026-12-09): each a single leg hooked 135 degrees around a middle bar of the 1st top layer and one of the 1st bottom layer below it (`leg_bars`, within half their diameters + 10 mm), so more than 2 legs need such pairs - the legs box allows no more, more is said under the section and by Check Model (REBAR_STIRRUP_LEGS, `span_leg_problems`); it says the legs; the elevation writes nL- when not 2. The layer limit counts the layers as they are and more of the smallest (`max_layers`). The table: the beam lines once per table; Excel keeps names and tags as text (only the member count a number). Bar sizes are read by Options > Number Format, the text typed kept when refused. An Assign whose set is not in the project (deleted since, or the form was of another project) assigns nothing (UNKNOWN_REBAR_SET); an Assign form of a project another replaced assigns nothing (PROJECT_CHANGED). A bar size renamed in Define > Reinforcing Bar Sizes is renamed in every set (`rename_rebar_size`); a size a set names that the project lacks is shown by its name, marked, and kept - never replaced by another size; diameters and areas are finite and > 0 (a decimal comma read). Show in Model (the rebar sets) selects the set's members: plan windows go to their story, elevation windows to the elevation holding them (on a grid line when one is there, turned to the other direction when needed; `ModelViewport.go_to_objects`), 3-D windows keep their view. Right-click on selected concrete beams / columns: Rebar Set - a new set for them (beams: whole spans), assign, edit, lock / unlock; Assign with nothing selected waits for the selection (Enter / right-click). A set at more than one place is REBAR_SET_SHARED. Files before schema 2.5: a tag given to several places is split into a set for each place (copies BS# / CS#, the old name as their tag). Column stacks are chains (`column_stacks`): at a joint a column joins the one going on from it within 10 degrees - at a fork only the clearly straightest, none when the branches are as straight; columns side by side are never one stack. Beam lines: straight chains of Beam frames (within 10 degrees) joined end to end; supports = columns, walls, restrained or vertically sprung joints (also through rigid links), the beam a line frames into at its end, a deeper beam crossing it; spans between supports, cantilevers beyond the last. Schedule sections 1-5 as above; support bars reach 0.25 L from an end support, L/3 of the longer adjacent span from an interior support and max(L/3 of the span, cantilever length) from a cantilever's support (changeable per set: L/5, L/4, 0.3 L, L/3). A beam line may take several sets, changing only at a support (a set changing inside a span is a Check Model warning, REBAR_TAG_IN_SPAN). Only the sections a set's beams have are asked (all five while it is not assigned; the others are kept). The elevation is drawn to scale, the same in both directions (each span at its own depth with the tops level, column widths along the line, bars with hooks at the end supports, stirrups along each span from 50 mm off a support's real face along the line - a wall's thickness or a girder's width over the sine of their angle - to 50 mm off the other, each step the spacing of the part it starts in so no gap exceeds it at a junction, the last one 50 mm off the face, a scale bar); the spans with another set are drawn faded with its name; a long line keeps at least 55 px per metre and scrolls sideways unless Fit whole line. The bars are checked to fit in every section size the set's frames have (REBAR_BARS_DONT_FIT); a set on several sizes (REBAR_TAG_SIZES) or on spans whose longest is over 1.5 times the shortest (REBAR_TAG_SPANS) is noted (info). The beam schedule offers no section used only by columns (and the reverse). The schedules are filled with choices only (bar count and size from the project's sizes, lengths in boxes with their unit and range) and draw each section and the beam line; a layer of bars that does not fit is flagged under its section, the rule named: a beam layer max(25 mm, db, 4/3 dagg) (ACI 318-19 25.2.1), column bars max(40 mm, 1.5 db, 4/3 dagg) (25.2.3), a circular column by the straight gap between neighbouring bars (the chord); dagg the set's Max aggregate (`aggregate`, 0 = 20 mm assumed) (`clear_need`, `clear_rule`); tie legs beyond the bars they hold are told in the window and by Check Model. A length kept in a set is kept to the last digit when its window is opened and OK'd (`LengthBox`: the decimals it needs, a value outside the usual range kept and marked), whatever the units shown. The column rebar sets window draws the whole column stack from its base to its top (2026-12-08; `ColumnStackView`): each storey at its own width, its set (tag), bars, ties (closer at the ends) and the bars running on through the floor above; a storey picked can take another column size (a change of the model on OK - the analysis is run again), bars of its own (a new set from the bars shown), the set of the storey below / above, or none; a run cut in two keeps a set for each part (`keep_sets_apart`); a storey of another set picked shows that set. Development and lap lengths of a set's longitudinal bars (not its stirrups / ties) are shown as a guide, not a check (`development`, `set_lengths`, `lengths_text`): ACI 318-19 25.4.2.3 simplified when the clear cover and clear gap are at least db (the minimum stirrups taken as met, said), else 25.4.2.4 with Ktr = 0 (the reason said); top bars x 1.3; ld at least 300 mm; class B lap = max(1.3 ld as computed, 300 mm) (25.5.2.1); no tension lap for bars larger than No. 36 (25.5.1.1: said, ld still given); for each concrete of the set's members, the controlling one (longest) named - the same whatever the sections are called; the conditions go into the table and its export. Rebar Sets Table: every set with its tag, status, strength check, place, sizes, beam sections 1-5 / column bars (layout on each face, tie legs, spacings and end zone, cover, grades, unit) and the development / lap lengths with their conditions (the beam lines worked out once for the table); Export to .xlsx (openpyxl) or .csv (`rebar_set_rows`, `export_rebar_table`); double-click opens the set. Show Rebar Sets in Windows (Display Options > Labels > Rebar sets): each concrete beam / column has its set (tag) written at a third of its length, locked blue, unlocked orange with [u], one with no set N.A in grey (2026-12-09; `build_rebar_set_labels`); members of another material none. The check / design of the sections is not implemented yet | `model/reinforcement.py`, `model/beam_lines.py`, `app/reinforcement_dialogs.py` | beam schedule practice of the drawings |
| Material stress-strain curve (Define > Materials > Nonlinear Properties) | every material has a curve, chosen by its engineering name and generated from the material's own f'c / fy / fu / E plus the curve's own inputs; only a curve that differs from the default is stored (`Material.nonlinear`), and it is regenerated when the material changes. Defaults (6 Dec 2026: the curves closest to tests and most used): concrete Popovics-Thorenfeldt (below); Kent-Park offered (strain at f'c = 2 f'c / E so that the curve starts with E, ultimate strain 0.005, tension 0.1 f'c; a law stored as Kent-Park stays Kent-Park); rebar and structural steel: yield plateau and strain hardening (`SteelPlateau`: E to fy, flat to eps_sh - typical 0.01 rebar, 0.015 mild steel - then Mander's 1984 power curve fu - (fu - fy)((eps_u - eps)/(eps_u - eps_sh))^p, p = 2 as in Priestley, Calvi & Kowalsky 2007, to fu at eps_u; the skeleton until the first reversal after yielding, then Steel02 from the reversal point with the secant hardening - a simplification of Chang & Mander 1994, in which partial unloading on the plateau also ends it); tendons and aluminium smooth yielding (Menegotto-Pinto, no plateau); smooth and bilinear offered for every steel; hardening from fu at the strain eps_u (rebar 0.10, steel 0.15, tendon 0.04; fu = 1.25 fy assumed when fu is not given) - the hardening ratio is never typed, so the curve and the material agree on fu. Other concrete curves (all start with E; tension ft = 0.1 f'c with linear softening Ets = 0.1 E, or none): Popovics-Thorenfeldt (Collins & Mitchell 1991: n = 0.8 + f'c/17, k = 0.67 + f'c/62 >= 1 after the peak, MPa; eps_c0 = (f'c/E) n/(n-1); eps_cu 0.0035; `ConcreteThorenfeldt`), Hognestad (parabola to f'c at 2 f'c/E, linear to 0.85 f'c at 0.0038; Concrete02), elastic-perfectly plastic (E to f'c, constant; eps_cu 0.0035 as the strain limit; `ConcreteEPP`). Their unloading ratio lambda is raised from 0.1 to 1.02 f_cu/(E eps_cu) when 0.1 would put the unloading focus point in compression; unloading / reloading of all of them is the Concrete02 rule on their envelope. The curve is stored with the material; the nonlinear analyses read the materials named in the fiber sections - a material's curve is not applied to them automatically yet | `app/nonlinear_material_dialog.py`, `model/nonlinear.py` | Kent & Park 1971; Menegotto & Pinto 1973 |
| Confined concrete | not a material's curve: confinement comes from the ties of a section (one concrete serves many sections, each with an unconfined cover and a confined core), so it is to be set in the fiber section (its form is not built yet). A file in which a material stored a confined curve opens with that material on the unconfined curve and a warning listing the tie values it had (`Model.retire_material_confinement`); a confined curve that a fiber section names is kept. Engine material `ConcreteMander`: the Mander envelope (Popovics curve with the confined strength f'cc and strain eps_cc, initial stiffness Ec; ultimate strain from the energy balance at first tie fracture, residual stress kept beyond it). The monotonic compression envelope equals OpenSees Concrete04 (`tests/xcheck/test_nonlinear_xcheck.py`); unloading / reloading and tension use the existing rules of `Concrete02`, which are not the Mander cyclic rules. `NonlinearMaterial.confined_concrete_mander` (older scripts) remains the three-line fit | `engine/nonlinear/materials.ConcreteMander`, `NonlinearMaterial.mander_concrete` | Mander, Priestley & Park 1988 |

## Verification status (tests/verification)

Reference: the **ETABS 21 results** of the CSI verification models, exported with
`scripts/Export-VerificationResults.cmd` (CSV in `tests/verification/data/etabs/results`),
compared item by item by `python -m structstudio.verification` and by the test suite.

| Example | Compared | Max. difference vs ETABS 21 |
|---|---|---|
| 2, 4, 6, 7, 8, 9 | every joint displacement, period, frame-force station (P V2 V3 T M2 M3) and base reaction of every static, spectrum and combination case | 0.000 % (Ex.6 periods 0.04 %) |
| 5 | same | 0.000 %; 0.2 % = 5e-4 kip-in numerical moments in pinned braces where ETABS prints 0 |
| 15a1–a9, 15d, 15e, 15f | every wall joint, base reactions | ≤ 3.0 % (most < 1.5 %), reactions exact |
| 15b, 15c1–c4 | wall-on-columns / wall-spandrel joints and frame forces | joints ≤ 2.6 %, frame forces ≤ 6.2 % |
| 3 | periods | ≤ 0.7 % (ETABS uses Ritz vectors); auto UBC97 / ASCE 7-02 / wind loads not implemented |
| 10, 11, 12–14 | — | panel-zone links not implemented; FNA (Wilson, eigen + link Ritz vectors) is implemented and checked against direct integration; Wen / damper links and nonlinear direct-integration time histories are implemented and verified against OpenSees (docs/NONLINEAR.md) |

## Known differences / not yet implemented

* The exact CSI membrane drilling formulation is not public; ours is calibrated to the
  ETABS 21 wall results (≤ 3 % joints, ≤ 6 % spandrel moments).  An Allman-type variant
  (`shell.ALLMAN`) is kept for research but bends a wall on columns under its own
  weight, which ETABS does not.
* Auto lateral loads (Ex.3), link elements, panel-zone links and nonlinear / time-history
  cases (Ex.10–14) are not implemented yet.

* Ritz vectors (eigenvectors used), rigid-response (Gupta f1/f2), CQC3 angle envelope,
  accidental eccentricity, damping scaling of spectra.
* Semi-rigid diaphragms, auto line constraints, edge releases, partial end fixity springs on shells.
* Non-prismatic sections, tension/compression limits, hinges, links, cables, tendons.
* Story drift uses point-to-point differences (max over points), like ETABS "Story Drifts" table,
  but without the "max over average" statistic.
* Membrane floors: the loads normal to a membrane floor (its self weight, uniform and
  height-varying pressures, load panels on it) go to the nearest beams by tributary area
  (two-way); the membrane itself is meshed with a tiny out-of-plane stabilisation.  The
  total force is exact in each axis and Applied = Carried, but the load acts where the beams
  are, so the base moments are those of the tributary distribution, not of the real place of
  the load (a patch beside a beam: My 0 for -12.5 kN m; a 40 -> 0 kPa ramp: Mx -785.4 for
  -853.3).  Use a ShellThick / ShellThin floor when the moments at the real place of the load
  matter.  Checks: membrane = force per axis, Applied = Carried, no false warning; shell =
  force and moments.
* One-way membrane floors: a shell section with `one_way_load` (Membrane only; ignored with a
  warning on a shell) makes its floors span along each area's local 1 axis (the area angle
  turns it): the floor is cut into strips along local 1, each simply supported on the beams it
  crosses (a cantilever past the last beam: its force and root moment to that beam); beams
  parallel to local 1 take nothing.  A load panel drawn with its own one-way / two-way
  distribution keeps it.  Along the span the load keeps its place (a patch near a beam: the
  exact base moments).  No beam across the span: Check Model error MEMBRANE_NO_BEAMS.  Import:
  `ONEWAYLOADDIST "Yes"` (text model) / `OneWayLoad=Yes` (database tables).  Shown as a double
  arrow along the span (View > Set Display Options > Object Visibility > Floors: membrane floor load arrows, membrane parts not carried).
* One-way strips with no beam across the span: (a) a floor edge outside a beam along the
  span (that beam - its axis, or its joint line for an axis moved to the column face - lies
  between the strip and the part with beams across) cantilevers sideways to that beam: its
  force and, for a membrane floor, its root moment (the two-way overhang rule); info note
  "F1, Live: one-way floor edge cantilevering sideways from beam B1 ...: N to that beam".
  (b) any other strip (an inner band, a beam along the span farther than where the beams
  across stop) is not carried and the mesher says so ("one-way strips with no beam across
  the span ...: N not carried, between the lines through ... and ...") besides the
  "% not applied" warning.  The strips are cut where the beams across end, so a band is
  carried or not as a whole.  A floor with no beam across its span anywhere (only beams
  along it): all of it not carried, said ("F1, Live: one-way floor with no beam across its span
  anywhere ... turn the span (local axis angle + 90) ..."); the not-carried bands are said one
  by one; every note names its floor / panel and pattern.  The display (Object Visibility > Floors: membrane floor load arrows / parts not carried,
  two switches) draws, from the same layout function as the loads (`one_way_layout`, cached
  per model state; drawn one-way load panels too, `panel_one_way_layout`): a single orange arrow from the free edge to the beam that carries it for (a) and for a
  part past the last beam across the span (a cantilever along the span; a floor that only
  cantilevers gets no double arrow), a red hatched band for (b) (Check Model warns ONE_WAY_NOT_CARRIED before the run; the whole floor when no beam
  crosses the span); a two-way membrane floor gets two crossed double arrows (local 1 and 2),
  so it is told from a shell floor, and an orange arrow to each beam it cantilevers past when
  that part is deep (10 % of the floor) or the floor only cantilevers (a corner balcony on two
  beams at 90 deg: an arrow to each, no cross) - from `two_way_layout`, the two-way rule of
  the loads.  The span / cross arrows are 40 % of the floor, the cantilever arrows 60 % of their depth; the
  heads 15 % of the arrow, at least 0.15 m; the area's info form lists them under "Loads to the beams" (2026-12-04).  Each strip is cut at its supports and integrated exactly, and a
  region on a floor (a patch over two floors) is clipped to that floor.  Openings count where
  they cut the floor, overlapping openings once; a GravityProjected load on a sloping
  membrane / bound panel is per unit of plan area (x cos).
* Time-history cases: joint displacements, reactions, frame station forces and the base
  resultant are max / min over every solution step (not only the saved steps, not the last
  step), directly and in combinations; story shears of a time history (or a combination
  containing one) are refused (NOT_AVAILABLE).  A nonlinear direct integration with an
  initial dynamic case starts with its velocity.  CQC of modes of one frequency: rho = 1,
  combined algebraically (ABS adds absolute values).
* Line loads from panels / membrane floors are stored at 41 stations per beam (piecewise
  linear; 11 before 2026-12-04): the force is exact, a load varying along the beam has a small
  moment error (a 40 -> 0 kPa ramp, one-way: Mx -853.92 for -853.33, 0.07 %; 11 stations gave
  0.95 %).  Two-way: a 128 x 128 grid (64 before); a sample as near to two bars or more is
  shared equally (it went all to the first bar: a square bay gave 41.25 / 40 / 40 / 38.75 kN
  for 40 each, and the result depended on the order of the bars).  One-way: each strip's load
  is spread over its width where it crosses a bar (not one point per strip).

## Importing SAP2000 / SAFE / ETABS tables

Source: the public CSI database-table format (`TABLE:` text files written by SAP2000 v8+,
SAFE v12+, ETABS), the table / field keys of ETABS 21 `Table and Field Keys.xml`, and the
official APIs (`DatabaseTables.GetAvailableTables / GetTableForEditingArray`).

| Behaviour | SAP2000 / CSiBridge | ETABS / SAFE 20+ | SAFE v12–2016 |
|---|---|---|---|
| Grid system after import | X · Y · Z (Z grid lines, else point elevations) | X · Y · Story | X · Y · Z |
| Frames divided at crossing objects | only with *Frame Auto Mesh* (AtJoints/AtFrames) | yes | yes |
| Area objects meshed | only with *Area Auto Mesh* | floors yes, walls one element per panel | yes |
| Default mass source | elements + added mass, all directions, not lumped | lateral, lumped at stories | as SAP2000 |
| g used for weight -> mass | 9.80665 m/s² | 386.4 in/s² / 32.2 ft/s² (ETABS) | 9.80665 m/s² |
| Far ends of columns / walls | as modelled | as modelled (base auto-restraints) | fixed when free (SAFE) |
| Soil / area springs | area springs by tributary area | area springs | subgrade modulus by tributary area (linear) |

* Versions differ in names, e.g. SAP2000 before v14 calls load patterns "load cases"
  (`LOAD CASE DEFINITIONS` with `SelfWtMult`) and load cases "analysis cases"; field `LoadCase`
  instead of `LoadPat`.  Every table / field is looked up through alias lists; ETABS Excel exports
  use display names ("Section Property") that are mapped to keys ("SectProp").
* Not yet imported (reported in the import report): links, solids, cables, non-diaphragm
  constraints, time-history / staged / moving-load cases, auto lateral loads, area / joint
  temperature loads, non-uniform area loads, tendon anchorage-set loss.  Spectrum functions defined by code parameters are used through their
  tabulated Period / Value rows.
* SAFE 22 returns numbers through `DatabaseTables.GetTableForEditingArray` with the trailing
  zeros of whole numbers removed (a 360 in span arrives as "36", E = 3000 ksi as "3"; text
  fields and numbers with decimals are intact).  `csi_convert.ps1` therefore checks each table
  route (editing / display array, editing / display CSV file) against the object API
  (`PointObj.GetCoordCartesian`, `PropMaterial.GetMPIsotropic`) and uses the first that agrees;
  the route is recorded as `TableRoute=` in PROGRAM CONTROL.  When none agrees, coordinates and
  materials are repaired from the object API and `NumbersSuspect=Yes` is written; the importer
  then warns, and it also warns whenever a modulus is below 50 x the material strength.
  Results exported through the `Results` object API are not affected.
* ETABS / SAFE object tables name an area "UniqueName" and use "Area" for the measured area
  (SAFE 22 "Floor Object Connectivity": `UniqueName=2 ... Perimeter=240 Area=3600`); SAP2000
  names it "Area".  The importer takes "UniqueName" when the row has a "Perimeter" (or a numeric
  "Area" beside a "UniqueName").  Before this, every SAFE 22 slab of the same size collapsed into
  one Null area without a section, and 18 of the 40 SAFE verification samples lost their loads.
* SAFE 22 number transfer, measured on the 40 SAFE verification models (S01-S07, thick and
  thin plates): the display route (`TableRoute=DisplayArray`) **rounds decimals** to the display
  format (0.0006944445 -> "0.00069", 1/12 -> "0.0833", about 0.6 % on loads) and, like the editing
  route, **loses the zeros of large whole numbers**: every spring stiffness of 1E+10 arrived as
  "1" (confirmed from SAFE's own reactions / displacements: k = 1.0E+10 kip/in/in on every
  edge).  `csi_convert.ps1` therefore merges the routes value by value (the editing value when
  it has decimals and rounds to the display value: `DecimalsFrom=EditArray`) and reads spring
  properties from the object API (`PropLineSpring` / `PropAreaSpring` / `PropPointSpring`:
  `SpringsFrom=ObjectAPI`; `SpringsSuspect=Yes` when a call fails).  The importer warns about
  SAFE spring stiffnesses equal to 1 unless the springs came from the API.  The API calls were
  written from the CSI API documentation and are not yet run against SAFE here.
* SAFE / ETABS **null lines** are imported as frames of type Null: no stiffness, no mass, no
  section; their loads go to the nodes along them (each piece between two nodes lumped statically
  to its nodes), their line springs and mesh lines are kept.  Before this, a line load on a null
  line (SAFE example 1, LL) was lost.  Two null lines crossing make no joint.
* SAFE **"Stiff" slab property** (column regions): 100 x the membrane and bending stiffness of
  the slab (`csi_import.STIFF_AREA_FACTOR`).  The SAFE manuals give no factor; 100 reproduces
  S05d (1.2 % thick, 5.9 % thin; 42 % with 1 x), larger factors change the results by < 1 %.
  The importer reports it.
* SAFE engine check (`scripts/safe_engine_check.py`, decimals from SAFE's `.$sf` text file and
  spring exponents fitted; worst |Uz| difference over the joints of the structure, relative to
  the largest SAFE |Uz| of the case):

  | family | a (coarse) thick / thin | b thick / thin | c (fine) thick / thin |
  |---|---|---|---|
  | S01 plate, simply supported | 3.2 / 0.04 % | 2.8 / 0.04 % | 1.7 / 0.04 % |
  | S02 plate, clamped | 14.5 / 0.04 % | 7.0 / 0.04 % | 4.5 / 0.04 % |
  | S03 | 1.7 / 0.00 % | 0.7 / 0.00 % | 0.3 / 0.00 % |
  | S04 slab with beams | 1.7 / 0.00 % | 0.7 / 0.00 % | 0.2 / 0.00 % |
  | S05 flat plate on columns | 27 / 0.00 % | 7.0 / 0.00 % | 3.4 / 0.00 % (S05d 1.2 / 0.00 %) |
  | S06 slab on grade | 20 / 0.00 % | 8.7 / 0.00 % | 5.2 / 0.00 % |

  **Thin slabs (DKQ, Nov 2026) match SAFE to the printed digits on every mesh**, including the
  coarse ones, beams in slabs (S04) and soil springs (S06): SAFE's thin plate is a discrete
  Kirchhoff element, and the earlier differences (12.8 / 31 / 33 / 43 % on the coarse meshes)
  came from the penalised-shear MITC4 that stood in for it.  The DKQ also makes beam moment
  diagrams under meshed slabs continuous (no jumps at the slab mesh nodes).  An early version
  with the rotation sign of a left-hand rule matched plates alone but stiffened beams in slabs
  (S04: 21 %); `test_thin_shell_dkq_rotation_sign_with_a_frame` guards it.
  The **thick** column is unchanged (MITC4): still stiffer than SAFE on coarse meshes, most at
  point loads; SAFE's thick-plate element is the next thing to match (the mesh-refinement trend
  is the same as for the old thin results, so the element, not localized meshing, is the likely
  cause).  S06 uses compression-only soil springs, imported as linear; S07a has only its four
  corner joints in the structure (other points are free strip ends that SAFE reports
  interpolated); both programs give |Uz| ~ 1E-21 there, so its joint comparison carries no
  information.  `structstudio.verification` skips joints that are not part of the structure.
* Validation: hand solutions (cantilever, uniform settlement on springs, load totals) and the same
  frame imported as ETABS tables and as SAP2000 tables giving identical displacements
  (`tests/unit/test_import_csi.py`).  Real files from the installed programs are collected with
  `scripts/Export-CsiSamples.cmd`.

## Supports, temperature, foundations, limits, nonprismatic members, tendons

Each rule below was checked against the SAP2000 verification models (results exported from
SAP2000 itself) and, where OpenSees can model it, against OpenSees in the random campaign.

| Feature | Rule | Checked with |
|---|---|---|
| Joint local axes | angles a, b, c: about +3, then the new +2, then the new +1; restraints, springs and ground displacements act in the local axes; joint displacements are reported in the local axes (CSI) | SAP2000 1-005e/f |
| Ground displacement | imposed on restrained DOFs (K_ff u_f = F_f - K_fs u_s); through a spring it moves the spring's ground end (load k dg); ignored on free DOFs; given in GLOBAL or joint LOCAL | SAP2000 1-005a-d, OpenSees `sp` |
| Frame temperature | uniform change: N = -E A alpha T when restrained; gradient across 2 / 3: hot side expands; a joint pattern scales the value at each end (linear between) | SAP2000 1-002a/b |
| Frame gravity load | multiplier x member self weight per length, in a global direction | SAP2000 1-008 |
| Frame springs (Winkler) | consistent element stiffness k integral(N^T N); the foundation reaction enters the base reaction. SAP2000 lumps the springs at the mesh joints, so its unmeshed results (1-013a/b) are coarser than ours; with a fine mesh (1-013c) both agree | SAP2000 1-013c, Hetenyi |
| Tension / compression limits | applied in every nonlinear case: linear static set to nonlinear (also on a P-Delta stiffness), P-Delta cases, nonlinear static (none / P-Delta) and nonlinear direct-integration time history. A member past its limit carries the limit force without axial stiffness; linear paths iterate on the set of capped members and recover it exactly through an imposed axial strain; in nonlinear cases the member is a domain element with the capped force. Not applied in linear cases (modal, spectrum, modal time history) or on members with hinges / fiber sections (a warning); large displacements with limits are refused | SAP2000 1-012b/c, audit ST-01 |
| Joint offsets | `CoordSys=Local` offsets are member local 1, 2, 3 components | SAP2000 1-011 |
| Nonprismatic sections | A and J vary linearly; I22 / I33 vary linearly, parabolically or cubically (I^1/n linear); shear deformation neglected (as SAP2000); bending stiffness of each element exact from the flexibility integrals of 1/EI | SAP2000 1-006a/b (0.000 %), OpenSees forceBeamColumn |
| Tendons ("Loads") | P(s) = P exp(-(mu alpha + K s)) minus uniform stress losses x area; the tendon pushes +P t / -P t at the anchors and d(P t)/ds along its length, eccentric to the member axis. SAP2000 discretises the tendon into chords (MaxDiscLen) and differs by up to 0.7 % from the continuous solution | SAP2000 1-009a |
| Tendons ("Elements") | bonded axial members between the discretisation points (rigid links to the frame), prestressed by an imposed shortening strain; elastic shortening follows from the analysis. SAP2000's base reactions for this option exclude the tendon members | SAP2000 1-009b/c |

OpenSees cross-check notes: force-based elements (`forceBeamColumn`) need Newton iterations
even when linear (a single `Linear` step leaves multi-element members ~2 % off); a ground
displacement that moves a shell support in its own plane engages the fictitious drilling
stiffness, which is program dependent, and is not compared.

## Load panels (CYPE 3D style surface loads on bars)

A load panel (`PanelLoad`) is a planar polygon (flat or inclined) that carries loads per
pattern and is resolved onto the members at analysis time (`mesh/panel_loads.py`,
`AnalysisModel.panel_report`); the panel itself has no stiffness.

| Rule | Detail |
|---|---|
| one_way | strips parallel to the span direction, simply supported on the bars they cross (exact: each strip load splits between its two supporting bars; strips with one support dump on it) |
| two_way | tributary areas of the receiving bars (nearest bar in the panel plane, sampled on a 64x64 grid with 4x4 sub-samples at the boundary cells, 0.1-0.5 % of the total) |
| shells | pressure on the areas the panel overlaps (the mesher distributes it as an area load) |
| receivers | all bars in the panel plane by default, or the listed frames only (CYPE "receiving frames") |
| direction | Gravity, +-X/Y/Z, projected (per unit horizontal / vertical projection) or any vector `vec:x,y,z` |
| varying | linear with height between `value_lower` (at the lowest point) and `value_upper` (highest): wind pressure, earth / water pressure |
| totals | `applied_total` (panel load) equals `carried_total` (member + shell loads) to the sampling accuracy; checked by `tests/unit/test_panel_loads.py` and a full analysis (base reaction) |

### Area loads are panels (schema 2.1)

Surface loads have one form: the load panel.  An *area load* is a panel made from an area
object (`PanelLoad.area`, `Model.add_area_load` / `add_area_panel`, `model/area_panels.py`).
Joint and frame loads stay on the joints and frames (`Point.loads`, `Frame.loads`).

| Rule | Detail |
|---|---|
| "shells" area panel | exactly the ETABS / SAP2000 uniform area load on that area only (direction passed through, "Normal" = local 3); checked equal to the old storage (`tests/unit/test_area_panels.py`) |
| one_way / two_way area panel | carries the load to the frames around the area's current polygon (also a load-only Null area) |
| edits (`Document.end_edit` -> `Model.sync_panels`) | the panel takes the area's current polygon (move, replicate, reshape); replicate / copy-paste / paste assigns copy the area's panels; Divide Shells gives every piece the area's panels (no load lost); deleting an area deletes its panels |
| drawn panels (`area` None) | load areas of their own: never changed by edits of floors; *Edit > Move* moves selected ones (`tools.move_panels`), Delete deletes them |
| migration | files with schema < 2.1 and every import (ETABS e2k, CSI tables, SAP2000 legacy s2k) move `Area.loads` into "shells" panels, one per area and pattern; `Area.loads` written by scripts are still analysed |
| loads on openings / unmeshed Null areas with "shells" | not analysed (as before); the load report shows them as not carried |

The "as applied to members" load display shows the resolved member loads instead of the
panels and floor loads.

Rebar menu, 2026-12-10: Design > Concrete Frame Design keeps Add/Edit Beam / Column Rebar, Copy ... Rebar, Remove Rebar from Selection, Show Rebar Labels (was Show Rebar in Windows: the rebar tag of each concrete beam / column written on it - also View > Set Display Options > Labels: Rebar labels), Show Rebar in 3D and More Rebar Commands; Rebar Table and Show Beam Lines and Supports taken off the menu as clutter (their commands kept, not reachable from a menu). Fixed 2026-12-11: turning Show Rebar Labels off took the locked / unlocked labels away but left the "N.A" of concrete members without bars (its actor, `rebar_none`, was not counted in the labels layer: `scene.model_layer_of`).

Rebar toolbar (2026-12-11, `MainWindow._build_rebar_toolbar`): on the top row after Analyze - a button for beams and one for columns (icons `rebar_beam`, `rebar_column`): a click opens Add/Edit Beam / Column Rebar, the arrow beside it Copy ... Rebar to Other ..., Remove Rebar from Selection, Lock / Unlock Rebar of Selection (the menu's commands); Rebar Labels (`rebar_labels`, pressed while the labels are shown in any window, through the same command as Show Rebar Labels) and Show Rebar in 3D (`rebar_3d`).

Problems ringed (2026-12-11): a warning in a Rebar window's Checks is also shown where it is by a red ring (`reinforcement_views.problem_ring`) - only in the side drawings, not on the sections. Beam window: round its section's cut over the beam's depth in the elevation (`SpanElevationView.set_problems`, keyed by (span, zone) - the cut entries carry `key`; the problems as the tooltip on the ring). Column window: in the stack at the storey's bottom / top end, its middle (beyond lo) or over it (`ColumnStackView.set_problems`; `ColumnRebarDialog.problem_spots` reads the spot from the message). Notes (detailing notes) are not ringed; a ring goes once its problem is put right.

Beam elevation hooks (2026-12-11): a bar end hooked in a support is drawn as a standard 90-degree hook - the bend at the bar's least inside diameter (centre-line radius R = (bend + db) / 2, `rebar_3d.hooks_of`) then its extension (ext90): top bars turned down, bottom bars up and bent inside the top bars' hooks (two bars in). The straight line stops where the bend starts (`beam_elevation._hook`). The view leaves room past the range's ends for half the support there (`SpanElevationView._ends`), and the bars are clipped to it, so the hooks show.

Column window (2026-12-11): named by storey - the tabs, the stack's labels, the checks' "where" and the header (Column stack S1 - S12); a frame's name (V0, C12 ...) only in the tooltips (it read like a tag); a storey holding two of the stack's columns, or none known, adds the frame's name. One tag for the column base to top: the Tag / Lock tag above (not a storey's tab), from the first tag from the base up; on OK given to the storeys edited and to the stack's other storeys with bars. A stack taller than its window has the whole of it small beside (`StackOverview`: a box where the view is, a click or drag moves the view; a red dot by a storey with a problem) - as the beams' overview along a line; the storey open is scrolled into view. Auto Tag (`auto_tag_columns`) tags a stack, not a storey: stacks with the same details storey by storey share one tag; a locked tag in a stack is kept for the rest of it; "by floor" is for beams only.

Whole line / whole column (2026-12-11): the Beam Rebar window shows the whole beam line (`beam_rebar_dialog.whole_line`: as far as its spans are concrete beams) and the Column Rebar window the whole column (`column_rebar.whole_stack`), however many spans / storeys were selected (gaps between them allowed: `pick_spans` / `pick_columns` with `gaps_ok`). The window opens at the first span / lowest storey selected - its tab, and the elevation / stack scrolled to it while the window settles (until the user moves the view); a tab opened brings its span into view. A span / storey shown without bars is drawn without them (N.A), not checked, and its tab says "no bars"; it gets bars on OK only when edited there (`gets_bars`: selected, with bars, or edited - `reinforcement_dialogs.watch_edits` marks a user's change in a tab, not the window's own). A span / storey with bars only shown is written on OK only if it changed here (over a support, the tag). What is changed in the fields above (materials, cover, aggregate, status) goes to those selected and edited only - the rest of the line / column is shown, not changed.

Decimals by unit (2026-12-11): every display item is shown with the decimals of its unit - the bigger the unit, the more (`display_units.DEFAULT_DECIMALS`: m 2, cm 1, mm 0; displacements two more: mm 2; kN 2, kgf 0, tonf 2, MPa 2, ksc 0 ...; a unit not in the table: by its size against the reference unit, `default_decimals`). An item can be given its own (Options > Display Units and Project Settings > Units, second tab: the Decimals column, "Auto (n)" = the unit's); it is kept with the item's unit in `display_units` under the key `<item>.decimals` (a string) - so it is saved, undone, and part of the project's default units with no other plumbing (`units_only()` drops those keys where a unit set is recognised; an older version ignores them). Rule: **a value typed is never rounded** (`decimals_text(..., typed=True)`: at least the decimals, more when the value needs them - 0.075 m; `LengthBox` takes six decimals typed and shows the unit's), **a value computed is rounded** to them, and a value that is not zero is never shown as zero. Where they show now: the result tables (`panels.table_places`; exports keep the full numbers), the diagram and reaction labels in the model windows, the analysis summary, the rebar windows' drawings (`reinforcement_views.length_text`: spans, zones, levels, section sizes) and length boxes, the cursor coordinates and the lengths read while drawing (one decimal more than the unit's, to draw to: `Viewport._len_text`; the cursor coordinates are now in the unit of the coordinates - they were in the model's). Not changed: load labels and the forms' typed fields (shown as typed), detailing lengths (ld, laps: three decimals of m).

Program QA of 2026-12-11 (tests/unit/test_qa_20261211.py, fixtures tests/data/qa20261211):
- Slab-column drift check: Vu is the slab's shear - the column axial force below less above, plus the upward force of the inclined members (braces, raking columns) at the joint; a beam in the floor plane stays in Vu; no downward slab shear in any combination: not checked. A member rising out of the floor (sine above 0.01) is not a beam of the slab. Slabs of several thicknesses at the column: the smallest d, whatever their order. A connection without a critical section (or one that fails) is "Not checked" alone.
- Envelope tables (joint reactions, shell forces): every row has the Min columns; a row whose max = min shows that value (since the combination matrix below: decided by the case, `Results.two_valued`). Tables and CSV / XLSX take the columns of every row.
- Delete Loads on Selection takes the prescribed joint displacements of the pattern too. The bars of a member (`Frame.rebar`) are design data: undo / redo of them keeps the results.
- Column splices (`column_rebar.column_splice`, ACI 318M-19): lap of two sizes = the greater of ld of the larger and the lap of the smaller (25.5.2.2); no lap above No. 36 (25.5.1.1) - the bars meet at the floor in sleeves; special frames - the lap about the middle of the clear height of the column above (18.7.4.4, the clear height taken as the member length), enclosed in the end ties' spacing; nothing above to go on with (no column, a steel one, one without bars) - hooked into the floor. Ties beyond lo: 6 db, Grade 550 5 db (18.7.5.5). Tie hooks: a 90-degree hook to No. 16 runs the greater of 6 db and 75 mm (Table 25.3.2); cross ties alternate end for end (25.3.5(e)); closed ties' hooks go round the corners; circular hoops lap 150 mm over whole bar spacings with a 90-degree hook at each end, staggered (25.7.2.4.1, 25.3.4). One tag names a column stack: only stacks that differ under one tag conflict. A lap given by hand for a bar that may not be lapped is used and the code's note kept. A plain round bar's ld / lap are said to be a deformed bar's.
- Beam bars in 3-D: each stirrup as wide as its own frame; through bars inside the narrowest frame of their run; end hooks inside the column's far-face bars (its cover + tie + bar; no column bars: the beam's cover), the bottom bars' one bar further in. A picture with more than 400,000 tie points draws its ties as lines.
- Windows left open: Rebar 3D redraws after a change of the model, its bars or its units (more than 150 members: on Refresh) and closes with its project; the joint / frame information forms show loads in the display units and follow the model (typed values kept).
- Project Settings: a length by hand must be a finite positive number; "Switch the model to these now" starts ticked only when the model is already in the project's units. Text model files: one decoding for the whole import (`io/text_decode.py`).

Load combinations as one table (2026-12-11, tests/unit/test_combination_matrix.py):
- One place reads a combination's type (`model.loads.combo_kind`: LinearAdd, Envelope, Absolute, SRSS, Range, and the names imported files write - "Linear Add", "ADD", "Absolute Add", "Range Add", "ENVE"); the results, the stress-ratio colours and Show Loads ask it. An unknown type, and a combination that holds itself (directly or through others, `combination_cycles`), are errors of Check Model (`INVALID_COMBO`, `COMBO_CYCLE`); the form does not offer a combination that already holds the one edited; results of a ring are refused (`Results._combo`), never run into.
- Two-valued cases (`Results.two_valued`): a response spectrum, a time history, a combination that is not a linear sum, and a linear sum that holds one of those have a maximum and a minimum; every other case has one value (max = min exactly). This is decided by what the case is, never by its numbers: every table of a two-valued case has a `...Min` column beside each value (Base reactions: a Max and a Min row) in every row, a one-valued case none - the frame forces of 1.2 D + 1.6 L are one curve, coloured by sign like a case's. All rows are made in one place (`results.envelope_row`); the tables are listed in `Results.TABLES` and the Results panel takes its rows from `Results.table`.
- A one-line summary or a picture of a two-valued case shows the value of larger magnitude of its maximum and minimum, with its sign (`Envelope.governing`): the largest deflection and support reaction of the Properties summary (the base reaction: a max and a min row), the deformed shape, the reaction arrows and their labels, the shell contours (maximum and minimum averaged at the nodes first). The maximum alone hid a larger sag or uplift.
- Shell forces of a response spectrum: the resultants of every signed mode and direction combined as the case says, like its frame forces (`Results._rs_shell_stack`, formed when first asked for, 4000 elements at a time). A time history keeps the shell forces of its last step only: its shell forces - and those of a combination holding it - are "not available" unless every joint of the mesh was recorded (then the extremes over the saved steps); the same for a modal case. An export of everything writes the reason under `not_available`.
- A quantity of a time history inside a combination is formed from the recorded joints it reads (`_th_history_envelope`: a joint not recorded is not-a-number, a quantity that never reads it is still formed) - the story drifts of D + TH need the model's joints recorded, not every mesh node.
- `frame_forces_at` reads the elements that carry the member's forces: a place inside a column's rigid zone gives the force at the face (as the stations of `frame_forces` start there), not the zero of the rigid piece. `point_displacement_at` (a point of a rigid diaphragm) is formed in each case / mode and then combined.
- The matrix: every table of `Results.TABLES` x LinearAdd / Envelope / Absolute / SRSS / Range x item sets (positive and negative factors, a spectrum, a time history, combinations inside combinations, one item) against the cases combined by hand in the test, and linear sums of static cases against one static case with the summed loads. A new table goes into `Results.TABLES`; a new result function taking a case is named in the test's `COVERED` / `EXEMPT`.

The 60-item list of 2026-12-12, first round (tests/unit/test_fix60_20261212.py; the reviewer's models under tests/data/fix60):
- Element loads (CA01): the moment of the loaded part of a trapezoidal load about a station is its total at the start of the part plus its first moment (`_load_resultant_left`) - never "total x centroid", which loses the moment of a load that changes sign (total zero).
- Released ends (CA02, CA03): what lies between the ends of a member follows the ELEMENT's end displacements (`FrameFormulation.element_end_displacements`: at a released DOF the internal value of the condensation) - the soil pressure of an elastic foundation and its share of the base reaction. The geometric stiffness of a member with releases is condensed with the elastic one (`cond(Ke + Kg) - cond(Ke)`), never alone: a member pinned at its end is the same member on a joint free to turn (P-Delta sway and period).
- Joints with local axes (CA04): the mass that can move is the influence vector without its part along the restrained LOCAL directions (`Assembly.without_restrained`); the reduced influence vector of such a joint is in its local components.
- Mass source (CA05): mass assigned to a frame (per length), an area (per area) or their sections is ADDITIONAL mass - it follows "Additional mass" like the mass of a joint; density x section follows "Element self mass" (`mass_added_share` of the analysis elements, `area_node_mass_added`, `inertia_correction_added`).
- Story shears (CS01): the section of a cut is the one just below its plane - a member or wall element that ends on the plane from below counts (at that end), one that starts there does not, a node on the plane is above. A joint on the plane passes its force once.
- Story drifts (CS02, R02): rows carry `Pairs` (the joints measured) and `Note`; a story with no joint above a joint of the story below has `Drift` None ("n/a" on the screen, an empty cell in a file) and the reason - never 0. The pairs are defined once (`engine/drift_pairs.py`); a time history keeps the extremes of these drifts at EVERY step (`envelope.drift_max / drift_min`), so they do not follow Save every N. What is formed from the saved steps (shell forces, other quantities inside a combination) is refused with the reason when steps were left out (`Results._th_sampled`).
- Slab-column drift check (E12-01/02/03): slabs of several concretes at a column - the smallest f'c with the smallest d, said in the row, never the first by section name; the force of a brace is taken at the joint (the end of the element), with the load on its rigid end length; a member of frame type Brace lying in the floor is no beam of the slab (its force is taken out of Vu like an inclined brace's; a Beam with released ends is still a beam).
- Pictures of an Envelope (R01, `Results.shown_displacements`): at each joint the displacement of the item that moves it most - components that occur together. A spectrum, a time history or a sum holding one: the larger of max and min of each component, an upper bound of the resultant - the legend and the summary say "upper bound".
- Rebar 3D (RD01, U01, U02): the bars of a span lie on the lines of its least width in every zone (the stirrups follow each frame's width); a change of units rescales the camera with the coordinates; while the picture waits for Refresh no bar is read from it and a separate line says it is old.
- Text files (I03): the piece read to recognise a file is decoded incrementally (`decode_start`): a character cut by the end of the piece is left out.


The 60-item list of 2026-12-12, second round - work that must not be lost, and the equilibrium page (tests/unit/test_fix60_round2.py, tests/unit/test_fix60_round2_window.py):
- Saving (CW02, `write_text_atomic`): the version before becomes `<file>.bak` only after the new file is in place; a save that fails leaves the file AND the backup of the version before it as they were, and the work in memory (Save As elsewhere).
- Two programs, one file (CW05, `save_lock`): the check "did someone else write this file" and the replace are one step under `<file>.lock` (made with O_EXCL; it holds the process and the computer; a lock of a program that died is taken over; EBUSY after `LOCK_WAIT`). The second of two programs saving at once gets FILE_CHANGED and keeps its work unsaved. A save always changes the file's time or size as the others see it (`_touch_later` on drives that keep time coarsely).
- Undo after Save As (CW04, `Document._rebase_references`): a step of the history remembers where the model file was when it was written; a model brought back names its linked drawings from there - to the SAME files. A drawing of the same name beside the new model file is another drawing; one that is gone is said to be not found.
- Object forms (U06, `model.base.identity`): a joint / frame / area has a number of its own beside its name (`_uid` in the object, kept through edits, undo / redo and a change of units, never written to a file; every object gets one when the model goes into the history). A form opened for an object does not apply to another object that has its name later.
- Unknown data (CI06): a model holding data of a newer version (`unknown_data`, `unknown_fields`) is not put in other model units (`convert_units` raises UNKNOWN_DATA: what the data measures is not known) - display units can change; `convert_dataclass` carries what an object holds beside its fields (`HIDDEN`).
- Imports (CW01): an import belongs to the document as it was when it started (`MainWindow._doc_key`: the project and its state); New / Open / Import are refused while it runs, and a result that comes back to a changed document is not opened.
- Backups (CW03): File > Open reads the program's own `.ssj.json.bak` as a new, unsaved model (`Document.open(as_copy=True)`; Save asks for a name, proposed `<name>-from-backup.ssj.json`); the backup and the project are never written by it.
- Exports (P-A, `app/file_guard.py`): no export (results JSON, tables, pictures, reports) is written over a project that is open in the program or over its backup - also by another spelling of the same file; Export Results proposes `<project>.results.json` and writes through a temporary file.
- Recovery (P-B, `app/recovery.py`): each window writes a recovery point of its unsaved work every `recovery/minutes` (5; 0 none) into the program's folder (`%LOCALAPPDATA%\StructuralStudio\recovery`): a model file, then a meta file with its SHA-256 - the point before is removed last. Saved or closed: no point is left. At start the points of programs that are gone are listed (time, project, counts) and one can be opened as an unsaved copy (`<name>-recovered.ssj.json` proposed); a damaged point is said to be damaged. Project files and backups are not touched.
- Equilibrium page (P-E, `results/equilibrium.py`, Analyze > Equilibrium Check): per static case or linear combination of static cases - the loads as they lie on the structure (members' loads from the loads themselves, not from nodal vectors), the reactions of joints and of distributed supports apart, their sum against a limit of 1e-6 of the largest sum; global axes, moments about (0, 0, 0). Spectra, time histories, modal cases, envelope / SRSS / absolute / range combinations and sums holding one are not one state: said, never summed. With P-Delta the moments are shown without a verdict. Load panels: applied = carried per panel; the moment of a load as carried against where it lies is not flagged. Mass: by source and by frames / areas / joints against the total of the mass matrix.
- Rebar 3D (U02): while the picture is older than the model a click reads no bar from it (`pick_at`); 150 members follow a change by themselves, more wait for Refresh.

The 60-item list of 2026-12-12, third round - what is read from files, units, bar sizes, and the state of the results (tests/unit/test_fix60_round3.py, tests/unit/test_fix60_round3_window.py):
- Excel tables (CI01, CI02, `io/csi_tables.py`): a cell with a formula and no stored result (or an error) stops the import - sheet, table, cell and formula are named; the formula is never worked out (`_formula_problems`, `ImportRefused`). The row after the field names is the units row only when it holds no number and nothing but "Text" under the columns that are names - the first column and the known name fields (`_units_row`); a row of a joint name and Yes / No is a record.
- Units of columns (CI03, `unit_parts`, `_COLUMN_KIND`): a column of a known name (F1-F3, M1-M3, coordinates, FOverL, UnifLoad, E1, Area, I33 ...) with a unit of another kind stops the import and names the sheet, the column and both kinds - also when the factor would be 1.
- Loads of an import (CI04, CI05, `CsiImporter._target`, `_frame_directions`, `_system_axes`): a load in a coordinate system turned about Z is converted (joint loads; X / Y of frame loads become their global components); a system that is not in the file or is turned about another axis, and a direction that is not understood, are NOT taken as global / Gravity. Every load row is counted (`counts`: source = read + skipped + rejected per kind) and every row that is not in the model is listed (`losses`: object, table, pattern). The list goes into the model (`Model.import_issues`, saved with it): `validate()` gives IMPORT_INCOMPLETE and the model is not analysed until the list is accepted (`accept_import_issues`; Run Analysis asks). The import report has "Read:" and "Not imported:".
- Bar sizes (CD03, CD04, CD06): names are changed all at once, each reference by the name it had (`rename_rebar_sizes`); the table shows numbers in the decimal sign of Options > Number Format, and a number that reads two ways there (the other sign and three digits) is refused with both spellings; a CSV row with a name, diameter, area or mass that is not a finite number > 0 stops the whole import with its line and field (`read_rebar`); `validate()` gives REBAR_SIZE for a size of an old file that is not > 0. Edit Grid shows its numbers in the same sign.
- Files are strict JSON (P04): `Model.to_json(path)` raises NONFINITE_VALUE and writes nothing when a value is infinite or NaN (the text without a path is as before); lengths given by hand that are no lengths are taken out when a file is opened and said (`drop_bad_own_lengths`). In Project Settings a number that is not written as zero and is nothing (1e-400) is a slip, not "empty": refused and said; lengths given by hand are shown as given.
- Code page (I02, `io/text_decode.py`): a text file with no mark that is not UTF-8 does not say its code page; File > Import shows its names as each code page reads them and the one chosen is used (`import_model(encoding=...)`, said in the report) - the same names on every computer. Nothing chosen: this computer's, as before, and said.
- Drawings (P-C, `cadref.source_info`, `file_fingerprint`): a reference says which file it reads - path, bytes, the first 12 digits of its SHA-256, unit, scale, size in the model; Choose File shows the file now and the new one and takes the new one only when confirmed.
- State of the results (P-D, `Document.results_status`): "current", "partial" (cases without results), "changed" (results dropped because the model changed), "none" - in a permanent label of the status bar, which messages of commands and selections do not cover.

The 60-item list of 2026-12-12, fourth round - dynamics and the seismic functions (tests/unit/test_fix60_round4.py; the reviewer's files under tests/data/fix60/dynamics):
- Rayleigh damping (CS03, `engine/nonlinear/analysis.py`): the two periods must be two (`periods_differ`: more than 1 % apart). Automatic damping takes the first mode's period and the mode the rule names - when that one has the same period (a structure alike in X and Y), the next mode with another period, else T and T / 5, the rule of a model with one mode (`rayleigh_period_pair`); what was done is said in the warnings of the analysis. Two equal periods given by hand: DAMPING_PERIODS with the reason, never "singular matrix".
- IDA (CQ01, CQ02, `seismic/ida.py`): the default EDP is the peak story drift from the diaphragms, else from the joints above each other (`Results.story_drifts`), else EdpNotAvailable - never 0 for "not measured". Every row has `status`: "ok", "collapse" (the EDP reached the limit, or the analysis stopped by instability), "after collapse" (not run), "error" (no result: the reason in `error`, `collapse` None, EDP NaN). An error does not stop the record's higher intensities and is not a collapse (`collapse_intensities`); `unusable_runs` lists them. A gravity case that is not in the model is refused before anything runs.
- Ground motion files (CQ03, P-G, `seismic/records.py`): an AT2 file must hold exactly the NPTS it states, finite values and a time step > 0 (`RecordError` with the file, the line, both numbers). Text records: two columns with a time step given are (time, acceleration) when the first column is the time axis of that step, asked (`columns=`) when it is another one - never 2 n accelerations with the times among them; a time that does not go on and values that are not finite are refused with their line. `inspect_record` gives NPTS, time steps, duration and PGA before and after each way of putting an irregular record on a constant step ("median", "finest") and the series themselves; `read_record` wants the way chosen (`resample=`) when the peak would change by more than 5 %.

The 60-item list of 12 Dec 2026, round 5 (detailing, pictures, what the user reads) and round 6 (hand-over):
- Bar sizes (CD05): a size keeps the nominal mass of its source (`RebarSize.mass`, kg/m, never converted); `rebar_mass` gives (mass, nominal?) - a size without one: area x 7850 kg/m3, shown with * in the form and "area x 7850 kg/m3" in the CSV's `mass_source` column (such a mass is not read back as nominal). A new diameter or area drops the nominal mass with the standard's name.
- Copy Beam / Column Rebar (CD07): a target whose section is not of a Concrete material is skipped before anything is written, with its material in the message (`not_concrete_reason`); nothing copied: no undo step.
- The cage of a beam (CD01): one width everywhere - `reinforcement.cage_width` (the web of a T, the width of a rectangle): the fit of the bars, the form's section, the 3-D bars and stirrups, the support a beam finds in a T girder.
- Column joints (CD02, RD02-RD04, P-I): `rebar_3d.column_bar_xy` is where a column's bars lie, `column_joint` pairs the bars of two storeys by their real places (within `JOINT_TOL` 5 mm - a drawing tolerance of the program, not of a standard). A mechanical splice: a sleeve only on a pair; bars without a partner are a problem of the splice ("detail where they end / start") in Check Model, the form and the table. A lap of one size in two concretes: the longer governs, named with whose it is (`governs`, `own`); `splice_details` gives materials, the length before rounding, the room (special frames) and the paired / lone bars. The column form works everything out on `preview_model()` - the sections and bars as they are in the window - and `section_model()` for lo; the joint's line on each tab rings the bars in both sections. Dowel / bent-bar advice (10.7.4) only for a concrete column above with bars. A lap typed by hand for a bar above No. 36 is said at the field in Project Settings.
- Forms on small screens (U07, P-J): the pages of Slab-Column Drift Check and Project Settings and the body of Column Rebar scroll; the buttons are outside the scrolling part; `fit.install(dialog, grow=False)` keeps a window on its screen. A dialog not yet placed is sized first and centred by Qt after.
- Reading a coloured deformed shape (P-F): `Results.displacement_trace(case, point / node)` - value, signed components, the chain case > item of an envelope, time and recorded steps of a history, bound or not; `scene.trace_lines` for text; a label at the largest value in the picture and the status line.
- Mesh (P-H): `mesh.geometry.divisions(length, size)` counts pieces with a margin of what the coordinates can tell (`set_coordinate_noise`, 8 steps of the floating-point grid at the largest coordinate, set for each mesh run): the same building at survey coordinates is meshed as near the origin.
- Exports (P-N, P-K): `structstudio.provenance` - `build_id()` (a hash of the program's .py files; Help > About, `python -m structstudio.app --version`, the log), `provenance()` written with results JSON (key `provenance`), tables (sheet "About" / `<file>.meta.json` beside a CSV) and the rebar table. In a table a missing value (or None) is an empty cell, a number that could not be evaluated (NaN) "n/a", zero 0. `hide_customer=True` leaves out names and paths.
- Menus (P-M): a planned entry ends with "(planned)"; Help > Feature Status (`app/feature_status.py`) lists every command as available / by context / planned; `docs/FEATURE-STATUS.md` is written from it by `scripts/feature_status.py`. Options > Auto Save Model sets the minutes between recovery points (P-B).
- Round 7 (2026-12-13), what was "in part":
  - Time history (R02): the shells' stress resultants are enveloped at every step like the frames' (`engine.results.ShellEnvelope`, within a budget of 6,000,000 shell-steps - beyond it: every saved step, or "not available" with the reason when steps were left out).
  - Imports (P-C): every text importer gives `counts` (kind -> in the file / read / skipped / rejected, which add up) and `losses` (one line per item that is not in the model) - `io/import_summary.py`; masses are counted; a file with losses is not analysed until the list is accepted (`Model.import_issues`), whichever importer read it. A line with section NONE of an .e2k file is listed, not dropped in silence.
  - Records (P-G): Define > Functions > Time History (`app/record_dialog.py`): the file as read (format, points, step, duration, peak) and as it goes into the model, with the graph of both; values in g, time from 0. Nothing is added before Add Function.
  - Tracing (P-F): `Results.frame_trace` / `shell_trace` - where a diagram or contour is largest, the value with its sign, the member or area and the place, the chain to the item of an envelope; the status line says it, and the displacement of a joint that is picked.
  - Joints (P-I): `rebar_3d.joint_marks` and `Rebar3DWindow.mark_joint` (green: a bar goes on; red: none); `splice_details` gives the room in a frame that is not special as the clear height above, said as the storey itself (no clause).
  - Tables that cannot be edited do not hold the Tab key (P-J): Tab goes on to the next field.
  - Support (P-N): Help > Support Bundle (`structstudio/support.py`) - a zip with provenance, model, machine, installation check; customer data left out by default (project information, file names, drawings, foreign data, the user's folders in texts). Bar-size CSV and saved pictures get `<file>.meta.json`.
  - Installation (P-L): `python -m structstudio.app --check` / Help > Installation Check (`structstudio/selfcheck.py`): libraries, program files, folders, both solvers on a cantilever (PL/EA, PL^3/3EI), a control PDF of one page. A check of this machine, not of a clean installation.
  - Experimental (P-M): only what the code itself calls beta (`io.importers.BETA`: the keyword-file reader of versions 6-7), noted on the command it is reached by.
  - Acceptance (P-O): `scripts/acceptance_record.py --junit run.xml` writes `docs/ACCEPTANCE-RECORD.md`; review, clean installation and rights stay "Pending" until a person fills them in.
  - Names of other programs (owner, 13 Dec 2026): only in File > Import and File > Export, where the entry must say which program the file is of; each entry also gives its file type, e.g. "ETABS Model Text File (.e2k)...". Nowhere else in the menus (`tests/unit/test_ui_batch7.py`).
  - Mesh form: sizes are lengths in the model's unit ("Default = max 0.5 m", manual size, the fine size found); the one "%" is the allowed deflection error of Find Fine Mesh, not a size. Changing it is an undo step that keeps the results.
  - Undo names: an edit made from a form is named by the form (`Document.named("Column Rebar")`); a command that names itself keeps its name.
  - Rotations in the results table: six decimals (`panels.ROTATION_PLACES`).
  - Column bars placed by hand (owner, 13 Dec 2026): `ColumnRebar.free_bars` (`FreeBar` y2, y3 from the section centre in model length units, size "" = the column's) with `pattern` on (face bars + bars by hand) or off (bars by hand only). Column Rebar > Edit Bars... places them by coordinates or by clicking (grid, snap to grid / in line / axes / ties' limit, mirrors, align, space evenly, undo). Checked: beyond the ties, clear gap max(40 mm, 1.5 db, 4/3 dagg) (ACI 318-19 25.2.3), at least 4 bars (10.7.3.1). Ties by hand (`FreeTie`: the bar centres it holds, `closed` = a tie round them, else a cross tie) are drawn in Edit Bars with Draw Tie (drag bar to bar, or click bars and the first again); each corner must be on a bar (within 2 mm); bars by hand at no tie corner are listed for their lateral support to be checked (25.7.2.3). A tie round bars has its two ends hooked 135 degrees round the first bar picked (`hoop_with_hooks`). A bar by hand of another size whose lap is longer governs the joint's lap; one that may not be lapped (25.5.1.1) makes the joint mechanical.
  - QA report Recheck-1853 (Codex, 12 Dec 2026), batch 1 (13 Dec 2026):
    - Member forces of a P-Delta case, and of any case on its stiffness (ENG01): the end forces are those of the whole stiffness (elastic + geometric), along the member's axes as drawn - they balance the joints (a free end has no moment, the shears of a storey add up to what is applied above it). The moments at the stations carry the axial force times the deflection from end I (`FrameElement.internal_forces(..., geo=P)`, `CaseResult.geo_axial`). The shear normal to the deflected axis (H + P theta) is not what is reported.
    - A member with released ends under a geometric stiffness (CA03): its span loads go to the joints through the whole stiffness (`load_vector_geometric`), as the stiffness itself is condensed.
    - Response spectrum / modal time history at a joint with local axes (CA04): the influence vector keeps the part the masses themselves leave it (`without_restrained(r, M)`): the mode's load is phi.M.r. Mass at a restrained direction is not in the reactions (as for any restrained mass).
    - Paste Assigns (WF01 / WF04 / WF05): the clipboard carries its units and is converted by `convert_dataclass` at paste; local axes, frame foundation, hinges, lateral modifiers are pasted; a joint's ground displacements go with its loads; a load panel's receivers are the frames at the same places of the area pasted to (else: every frame, with a note).
    - Reverse Frame Connectivity (WF02): a beam's bars stay at their joints (`SpanRebar.flipped`, `refer_reversed`).
    - Copy / Paste of members across projects (WF03): bar sizes and rebar steels come with the members (`DEFINITION_TABLES` has "rebar_sizes"; `rebar_refs`); the same name with other values is a conflict (use the project's or bring under new names).
  - QA report Recheck-1853, batch 2 (13 Dec 2026):
    - Check Mesh (API02): four outcomes - `converged`, `not_reached` (the finest mesh tried is kept and can be used; said so), `not_applicable` (no automatically meshed floor / wall, no linear static case, nothing moves them) and `failed` (a mesh of the check could not be made or solved; the reason is kept). Only the first two give a fine mesh; the others clear one found before (`options.fine_mesh_status`). Never "converged" or 0 % from nothing compared (`mesh_check["estimated_error"]` is None then).
    - Check Mesh sizes (API03): `check_mesh` returns sizes in the model's length units (the mesher's are metres).
    - `mesh_signature` (API04): geometry, each area's / frame's own mesh settings, sections, releases, end zones, supports, springs, diaphragms, materials and sections, mesh options, the linear static cases and their loads - in SI, rounded a hair upward so a round number does not fall either way after a change of units. A check made before this version reads "the model has changed since" once.
    - `analyze(model, cases)` (API01): `cases` is read once (an iterator works); a name that is not a load case is refused (`UNKNOWN_CASE`); None or empty: every case.
    - Picture of an Envelope of cases (R01): the deflected shape of a member is made for each item apart and every station takes the item that moves it most (`Results.shown_displacement_events`).
    - `story_drift_history` (R02): the peaks are of every step (`history["envelope"]["master_drift"]`, kept as the analysis runs); rows carry `Steps` ("all" / "saved"). `seismic.ida.peak_story_drift` refuses rows that are of the saved steps only (results of an earlier version).
    - IDA (CQ02): an EDP function that fails at its first call raises its own exception at once; a failure after a value was measured, and `EdpNotAvailable`, are "error" rows.
    - `bilinear_asce41` (QK01): the curve is cut at the target on the line between its points. `scale_to_target` (QK02) refuses a record without response or a target that is not above 0. CAV: trapezoids over the record's duration. `read_peer_at2`: the unit the header states (g, m/s2, cm/s2, gal); an unknown one is refused.
  - QA report Recheck-1853, batch 3 (13 Dec 2026):
    - Limits of a code or a rule are compared with `model.base.at_most` / `at_least` (relative 1e-9): a value that is the limit but for the last digits of a change of units is the limit (DS01, DS02, DS08).
    - Hooked development (DS01): psi_c = f'c/105 + 0.6 below 42 MPa, 1.0 from 42 MPa (ACI 318M-19 Table 25.4.3.2, read from `reference/standards/ACI318M19.pdf` on 13 Dec 2026). It was cut at 40 MPa: for 40 <= f'c < 42 MPa the length is now up to 1.9 % shorter (as the table gives it).
    - Slab-column check, several slabs at one column (E12-01): prestress counts only where every slab there is post-tensioned with fpc both ways; the smallest fpc of each direction is used; the slab named is the one of least d, then f'c, then prestress.
    - Column of another size above (DS03, 3-D bars): faces set back less than 75 mm - the bars are bent over at 1 in 6 under the floor; 75 mm or more, or larger above - the bars stop in the floor (turned inwards) and dowels on the lines of the bars above run a lap length down and to the end of the lap above; the dowels are the upper column's by name. Circular columns: not done (bars straight, as before).
    - Column ties (DS04): a space at the wider spacing never reaches into the top end's closer zone (a tie where the zone begins, or the closer spacing from the last tie within one closer space of it).
    - Column bars' fit (DS05): besides the faces' check, the least clear gap of the pattern's bars as placed (corner bars in the ties' bends) is checked against the same limit.
    - Messages "value > limit" (DS06): the fewest decimals at which the two read as different (`seismic._over`).
    - `face_setbacks` (DS07): (along local 2, along local 3) = (depth t3, width t2).
  - Review of Codex's work (Claude, 14 Dec 2026; owner's decisions):
    - Laps with bars placed by hand (RB07): ACI 318-19 25.5.2.2 for each pair of bars that meet (`column_rebar._hand_laps`, `_pair_lap`) - one size: its lap; two sizes: the greater of ld of the larger and the lap of the smaller. Pairs are the bars on one line (`rebar_3d.column_joint`, sizes alike or not); a bar with no bar in line is taken with each size on the other side (the longest). The joint's lap is the longest of these. It was each hand bar's own lap (13 Dec, `033ab4f`): DB32 to DB16 1,849.8 mm for 1,422.9 mm. Cages of the pattern only are unchanged.
    - ETABS reference files kept on the project drive and not in the public repository: `test_etabs_e2k_examples._etabs_rows` skips an example, naming the file, when a quantity the structural evidence asks for has no file in this copy; a file that is there but gives nothing to compare still fails.

* ASTM bar tables (14 Dec 2026): "ASTM A615" is the SI table of ACI CODE-318M-25 Appendix D (A615/A615M-24; #5 = 15.9 mm, 199 mm²). "ASTM A615 (inch-pound)" holds exact conversions of the inch-pound values, named "#5 (in)" so the two never share a name. Hooks recognise either by its own diameter. Review catalog size now also offers an area or mass change (old models carry #5 = 200 mm²); it changes nothing without the user's Yes. A615/A615M-26 was not available to check.

* Review of Codex 8095319 (Claude, 14 Dec 2026): Review catalog size compares diameter, area and nominal mass and marks the cell that differs (ab9e2eb); Yes keeps the size's notes (8095319). Checked: the change is confined to the sizes dialog; OK without Review leaves an old model unchanged (new test). QA-System workflow "unknown" and "cross_project" end in error because the checker does not catch the program's refusals (UNKNOWN_DATA from change_units; DEFINITION_CONFLICT, whose code is not in the message text). Rerun on its own, the program meets what the checker asks: data kept, no undo step, analysis blocked; paste refused unchanged, rename keeps both definitions. The checker was left unchanged.

* Beam bars placed by hand (15 Dec 2026, BeamBar in SpanRebar.hand_bars): a bar's centre in the section (y2 up from mid-depth, y3 across from the web's centre line, to the right seen along the frame) and its run along the beam line - placed at a section (zone): as far as that section's top bars (y2 >= 0) or bottom bars; or its own length (start / end from the middle of its span, on past a support if so long). Each end straight or hooked 90 / 180 degrees down / up / in ("" direction: towards mid-depth). A frame drawn the other way carries it mirrored (y3, start / end, zone, hooks). Its end is the outside of the bend. Checks (REBAR_HAND_BAR): size, length, past the line's ends (the end column's half width allowed), outside the stirrups of each span it runs through, clear gap to every bar at each section and at the middle of each bar by hand (ACI 318-19 25.2.1, 4/3 dagg with 20 mm assumed), a hook that does not fit in the beam where it is not in a column (standard_hook: 90 R + 12db + db/2, 180 2R + db/2). A section the same as a master takes the master's bars placed at it; changed there, it is its own (told). Copied to a span of another length: each own end kept as far from its nearer support. Not yet in any strength check (no strength design yet).
* Beam / column windows (15 Dec 2026): a span or storey shown without bars draws the concrete with "No bars" (not the form's starting values); Remove Bars gives a span / storey no bars on OK (Restore Bars: back; a change after it: bars again). Column window: the stack picture as wide as its widest line (never cut, never sideways), "Same as" any storey, the bottom storey's tab first (owner's choice).

* Beam bars by hand, editing (15 Dec 2026): a bar dragged along the strip moves whole (Ctrl: a copy; an end onto a snap near it, else the 50 mm grid) and takes its own length; in the section Ctrl + drag copies the bars selected, Copy / Paste (Ctrl+C / Ctrl+V) places copies by a click - a copy keeps size, length (section or own) and ends. Corner bars (SpanRebar.corners): off - the 2 corner bars of each section's 1st top and bottom layers taken out (the count there free), REBAR_STIRRUP_CORNER when a corner of a stirrup holds no bar (a bar's centre within 3 mm of where one of its size sits); Make Corner Bars Free: the 4 as bars by hand, support to support (the line's end: into the column less the cover, hooked; a cantilever tip: the cover off, the top hooked down).
* Project Settings > Seismic (15 Dec 2026, owner's choice): one choice None / Intermediate / Special (ACI 318-19 18.4 / 18.6, 18.7); None for a new project (ConcreteFramePrefs.seismic False); a project saved with it keeps it.
* Define > Slab / Wall Sections (15 Dec 2026): Property Modifiers... (ShellSection.modifiers - f11 .. v23, mass, weight; the object's own multiply them; negative refused).
* Model views (15 Dec 2026): a click on a selected object takes it out of the selection (the others stay); not the second click of a double-click.
* Beam Rebar > Manual Rebar... (15 Dec 2026; was Bars by Length...): stirrups placed by hand too (`BeamTie` in `SpanRebar.hand_ties`): drawn round bars in the section (a closed stirrup round 3 or more, a cross tie bar to bar), each with its size and spacing (`tie_stations`: from its start, as many as fit) and its own start / end from the span's middle (owner's choice, 15 Dec 2026: typed, or dragged in the row under the beam in the strip; Ctrl: a copy) - to start with, as far as the stirrups of the section it was drawn at (50 mm off a support's face - `tie_extent`), anywhere: face to face; one bound to a section (`zone`, kept in the model) is given its own on opening; a corner with no bar there somewhere along it is REBAR_HAND_TIE (checked at its ends and middle, a bar's centre within 3 mm). Drawn on the cards, in the elevation and in 3D; a bar moved in the section takes the stirrups' corners on it along; Same as copies the bars only.
* Section Designer (15 Dec 2026): "Rebar placed by hand" (`FrameSection.params["rebar"]`, off by default; only with concrete in it). Off: its beams and columns take no rebar (`is_concrete_frame` False, `not_concrete_reason` says why). On: bars and stirrups / ties placed by hand only (`hand_only_section`: no layers, pattern, corner bars or stirrups / ties of their own; the cards' layer fields off, "By hand only"), placed from the outline's centroid (`designer_outline`: the concrete less holes and shapes of other materials, its size b x h and its middle c2, c3 from the centroid), checked against the outline (`outline_clearance`: cover + stirrup / tie + db/2 from the nearest face). The zone-based checks of such spans (fit, legs, seismic spacing, 2h) are not run; the engineer checks the detailing.
* Section Designer composites (15 Dec 2026, a fix): the holes of an outline with shapes of other materials are holes (`designer_parts` read them as solids of none, so they were left out).
* Composite (steel-reinforced concrete) sections of the composite form (16 Dec 2026): the steel I is part of the bars' section (`composite_steel`, `section_shape(...)["steel"]`: from the middle of the concrete), drawn in the column window, the bar editor and the section cards. A bar in the steel or into it (centre less than db/2 from its edge), and a tie leg - the pattern's tie round the faces, its cross ties, the ties drawn by hand, taken bar centre to bar centre - through or touching it (closer than half the tie) are listed (`column_steel_problems`). A round one (`params["composite"] == "circle"`) is round everywhere bars are laid out (`is_round`; it was taken as a square). ACI 318-19 R10.1.1 leaves composite columns to AISC 360: the edition is that of Project Settings > Standards > Steel (owner's choice: no setting of its own; `composite_code`: AISC 360-22 - now the steel default - 360-16 or 360-10, read from the editions' text on the office drive; a steel standard that is not one of them: 360-22) and `composite_column_problems` (REBAR_COMPOSITE, also in the column window) checks: I2.1a steel core >= 1 % of the section; ties at least No. 3 (10 mm) at most 300 mm (360-10: 305) apart or No. 4 (13 mm) and larger at most 400 mm (406), and at most 0.5 x the smaller dimension; rho_sr >= 0.004 of the gross area (Eq. I2-1); 360-22 only, rho_sr at most as ACI 318 (ACI 318-19 10.6.1.1: 0.08 Ag); I2.1e(a) clear spacing from the core to each bar >= max(1.5 db, 38 mm) (with the bars' places); I2.1e(b) two or more steel shapes: interconnect them; I1.3 for strength: f'c 21-69 MPa (360-10: 70), Fy of the steel <= 525 MPa, fy of the bars <= 550 MPa (360-10: 525). Not told apart: lightweight concrete (its lower f'c limit), spirals, deformed wire / welded wire of equivalent area; all bars taken as continuous. No composite strength design yet.
* Column ties' kind (16 Dec 2026, `ColumnReinforcement.ties_kind`, the column window's Ties > Kind): "" ties / hoops; "spiral" (round sections only; @ is its pitch; drawn in 3D as one helix from the first tie's level to the last, without the 1-1/2 extra turns) - checked by ACI 318-19 25.7.3.1 (clear spacing max(25 mm, 4/3 dagg) to 75 mm), 25.7.3.2 (at least 9.5 mm), 25.7.3.3 (rho_s >= 0.45 (Ag/Ach - 1) f'c/fyt, fyt <= 690 MPa; rho_s from its definition, out to out of the spiral), REBAR_SPIRAL - not its anchorage, splices or Chapter 18's own; "wire" deformed / welded wire. In encased composite columns AISC 360 I2.1a(b) holds ties / hoops only: a spiral is not held to its sizes and spacings; wire is taken at the area of a No. 3 at its spacing (300 mm; 360-10: 305) or more per length. No. 3 / No. 4 are 9.5 / 12.7 mm (71 / 129 mm2, ACI 318M-19 Appendix B) - a 9.5 mm bar is a No. 3. Lightweight concrete (I1.3): a concrete of 1840 kg/m3 or less (its mass / volume, else unit weight / g; the editions' Glossary) - f'c 21 to 41 MPa (360-10: 42). The longitudinal bars of a column all run its full height in the model (no bar stops part-way), so all count as continuous in rho_sr.
* Define > Slab / Wall Sections... (16 Dec 2026): one item (Slab Sections... and Wall Sections... opened the same window); Assign and Select keep slab and wall apart.
* Spiral details (16 Dec 2026, the column window's Spiral... button; `spiral_end_turns`, `spiral_splice`, `spiral_lap`, `spiral_lap_hooked`, `spiral_epoxy`, `spiral_wire`): 25.7.3.4 at least 1-1/2 extra turns at each end (drawn in 3D, close - a bar's width a turn); 25.7.3.5 a lap splice only with fyt <= 420 MPa (mechanical or welded otherwise - those to develop 1.25 fy, 25.5.7.1, the product's); 25.7.3.6 a lap at least max(300 mm, Table 25.7.3.6: deformed bar or wire 48 db, epoxy-coated 72 db - 48 db with standard hooks; plain bar or wire 72 db - 48 db hooked). Chapter 18: an intermediate frame's column with a spiral to Chapter 10 needs none of 18.4.3.3's hoops (18.4.3.2); a special frame's: the spacing of 18.7.5.3 / 18.7.5.5 as for hoops, and rho_s over lo (the end pitch) at least Table 18.7.5.4 (d), (e) - (f) (Pu > 0.3 Ag f'c or f'c > 70 MPa) needs Pu: not checked, said when f'c > 70 MPa.
* Deck / precast floors (16 Dec 2026; owner's name "Deck / Precast", Define > Deck / Precast Sections..., Assign > Slab > Deck / Precast Section..., Design > Deck / Precast Floor Check...): a slab property with a product (`ShellSection.deck`, `model.deck.DeckData`): metal deck with concrete over it, hollow core, solid plank, double-T. In the analysis it is a one-way Membrane floor (span = local 1); `apply_deck` sets its thickness to the concrete over the ribs / the topping (without a topping: the units' solid depth) for the in-plane stiffness, and the rest of the product's weight (catalog weight, else sheet / unit + concrete from the geometry) as additional weight and mass; `refresh_decks` reapplies it after every edit (a concrete weight changed). Catalogs: JSON (`format: structstudio-deck-catalog`) with country, company, units, products, load tables and their source; read from $STRUCTSTUDIO_DECK_CATALOGS, `catalogs\deck` beside the program folder (the office's catalogs, kept off the public repository) and the user's folder (Import Catalog...). A section keeps a copy of its tables in model units. Panels (`design.deck_check.deck_layout`): strips of the product's width across local 2 from the start / end / centred (+ offset); cut panels drawn purple, joints dark, metal deck ribs grey. Spans between the beams crossing each strip (and the tops of walls under the floor, 16 Dec 2026); a metal deck runs on over the beams into the next floor of the same section (spans counted together, 3 or more: the 3-span table); precast units span one bay each, clear span (catalog's basis) = centres - half each beam's width t2. Check: superimposed = gravity area loads of Dead, Super Dead, Live, Reducible Live, Roof Live, Snow on the floor, unfactored, all at once; allowable = the table at the next tabulated span not shorter than the span (no interpolation; where a table rises from the span before, that smaller value); shored / unshored tables by the section's choice; shoring flags reported. A preliminary check (the catalog's own conditions and the manufacturer's design govern).
* Deck / precast, after CYPECAD's hollow core module (16 Dec 2026, owner's pointer): `DeckData.min_width` (narrowest cut panel) and `min_bearing` (precast units: the bearing is half the beam's width t2 where the floor goes on past the beam, else its whole width) - checked when the catalog or the user gives them, a span then fails (NG) with the reason; Quantities (whole / cut panels, lengths, area per section; a metal deck one panel per strip of a floor, precast one unit per span); Product Selection: per catalog section the first variant of its product line (same concrete; metal deck: lightest sheet first) that passes every span of its floors, applied on request. The section picture of Define > Deck / Precast Sections is above the form (always in sight), with the panel width and the depths; hollow cores: the number counted on the brochure's drawing, drawn round with the void of the catalog's net area. Not done yet: CYPECAD's moment / shear / deflection check from capacities with factored loads, and top bars over the supports.
* Interaction diagram (16 Dec 2026; Design > Concrete Frame Design > Interaction Diagram..., the column window's Capacity > Interaction Diagram...; `design.interaction`): ACI 318-19 strain compatibility of a rectangular or round concrete column with its bars (as placed: `_column_layout`) - 0.003, 0.85 f'c over beta1 c (Table 22.2.2.4.3), bars elastic-plastic with the displaced concrete taken off, phi by the extreme bar's net tensile strain (Table 21.2.2: 0.65 ties / 0.75 spiral to 0.90), cap phi 0.80 Po (ties) / 0.85 Po (spiral). y2 along local 2 (depth t3), y3 along local 3; M3 = sum F y2, M2 = sum F y3, compression +. Surface from 72 neutral-axis angles x 60 depths; a force's D/C is |force| / |capacity| on the ray from the origin in the meridian of its moment's direction (interpolated between the angles), the worst of the four signs of (M2, M3) unless the bars are symmetric about both axes. Forces: every load combination (none: every case), at the output stations, both values of a two-valued case; P of the analysis is tension +, taken as -P. Moment direction 0-360° (0.01° typed, wraps; owner's ask: buttons 0 / 90 / 180 / 270° = +M3 / +M2 / -M3 / -M2). Beside the diagram (owner's ask) the section with its bars (local 2 to the right, local 3 up), the compression side of the direction drawn shaded and the neutral axis' direction dashed; forces green inside (D/C <= 1), red outside. A 3D tab (owner's ask) turns the design surface as a translucent shaded shell (owner's ask: what is inside it is seen at a glance; faces and forces drawn back to front, front faces lighter; off: 24 meridians every 15 degrees and rings at round values of P), the forces as points (drag to turn, wheel to zoom, double-click: first view). Not yet: Section Designer sections, non-rectangular shapes (taken as their t3 x t2 rectangle, with a note); slenderness and composite sections: below (16 Dec 2026).
* Interaction Diagram, later the same day (owner's asks): the section picture's title names the bars ("C40x40, 4-DB20 + 4-DB16": count-size, the largest first; `bars_text`, `ColumnSection.sizes`); the menu command is for columns with bars only - a beam, brace, column without bars or floor / wall picked is left out and told in the status bar, and with none of the picked a column with bars the window does not open (said why: the diagram is a column's P-M, not a beam's or a slab's).
* Slenderness of columns (16 Dec 2026, owner's ask; `design.slenderness`, the Interaction Diagram window's group "Slenderness (ACI 318-19 6.6.4)", on by default - changed on purpose: the window shows one row per combination with the magnified moments, station "Mc"; off: the analysis' moments at the stations as before): the moment magnification method of ACI 318-19 6.6.4 with the column's data from the model. Each combination is split into its load cases (`case_sets`: a linear add sums its items' alternatives, an envelope gives one per item; SRSS / absolute / range: told, not done): cases with lateral load (wind / seismic / notional patterns, X / Y accelerations) are the sway part, a response spectrum too (no sign: added to the other part in the worse sense, Cm 1.0), the rest the nonsway part; sustained: cases loading Dead or SuperDead patterns (a mixed case taken whole - beta_dns on the high side). Nonsway (6.6.4.5): Mc = delta M2, delta = Cm / (1 - Pu / 0.75 Pc) >= 1, Cm = 0.6 - 0.4 M1/M2 (the frame's internal moments of one sign at both ends: single curvature, M1/M2 negative; loads along the column: 1.0, auto from its frame loads or typed), M2 at least M2,min = Pu (15 + 0.03 h) mm about each axis (then Cm 1.0), neglected when k lu / r <= 34 + 12 M1/M2 and <= 40 (6.2.5.1b, c). Sway or nonsway per axis (later the same day, owner's ask: auto by default - `ColumnSlenderness.sway2` / `sway3` None): from the story's stability index Q = sum Pu Delta_o / (Vus lc) <= 0.05 nonsway (6.6.4.3b), per combination - sum Pu: the story's axial force of the combination (columns and walls, the story tables) or, without stories, the sum over the columns whose top is at this one's level; Delta_o / (Vus lc): the largest over the lateral load cases (static wind / seismic / notional, else the response spectra) of the story's drift ratio over its shear in X and in Y (`story_flexibility`: the story tables - the largest drift of the story's joints, the shear of its columns and walls; without stories: the columns' largest end drift over their height, the sum of their shears), weighted dx^2 / dy^2 by the sway direction (local 2 for M3, local 3 for M2); no lateral load in a direction the sway has a share of: sway, on the safe side, told. Or set nonsway / sway by the user (6.6.4.1). The window's group says what each row is (owner's ask): M3 and M2 (owner's ask: the labels plain "M3" / "M2", what they are in their tooltips - M3 bending about local axis 3 across the depth t3, the story swaying along local 2; M2 about axis 2 across t2, swaying along 3); Frame sway: Auto by Q (Q <= 0.05: nonsway) / Nonsway (braced) / Sway (unbraced); the Note column gives each combination's Q and what it decided. Sway (6.6.4.6): ends Mns + delta_s Ms, delta_s = 1 / (1 - sum Pu / 0.75 sum Pc) >= 1 over the columns whose top is at this one's level (6.6.4.6.2b; beta_ds 0), or 1 when every lateral case is solved with a P-Delta case's stiffness (6.6.4.6.2c), then 6.6.4.5 along the length with k 1.0 and those ends (6.6.4.6.4); neglected when k lu / r <= 22 (6.2.5.1a). Pc = pi^2 (EI)eff / (k lu)^2, (EI)eff 6.6.4.4.4(a) 0.4 Ec Ig / (1 + beta_dns) or (b) (0.2 Ec Ig + Es Ise) / (1 + beta_dns) (Ise of the bars about the middle), Ec the material's E. r: 0.30 h, 0.25 D (6.2.5.2). k: typed, else nonsway 1.0 (6.6.4.4.3), sway the alignment chart's equation (Fig. R6.2.5.1b) with psi = sum 0.70 Ec Ig / lc of the columns over sum 0.35 Ec Ig / l of the beams at each end (Table 6.6.3.1.1a; beams weighted by cos^2 of their angle to the sway; rotations held: psi 0; nothing framing in: infinite). lu: typed, else the length less the deepest beam at the top joint. Mc over 1.4 x the first-order moment (at least M2,min) is told (6.2.5.3); Pu >= 0.75 Pc (or sum): unstable, D/C "unstable". The design point: (Pu, Mc2, Mc3) at the largest Pu of the two ends. The window's data (sway, k, lu, (EI)eff, loads along the column) per column, kept in the model's design data on closing (`SlendernessPrefs`, `ColumnSlenderness`; `Document.edit_design` - the results kept; schema unchanged: new fields with defaults). Not done: Q of 6.6.4.4.1 (the user decides sway), second-order analysis of 6.7 / 6.8, columns that are not vertical.
* Composite (encased) columns' P-M (16 Dec 2026, owner's ask; `design.composite`, the same window): AISC 360 of Project Settings > Standards > Steel (`composite_code`: 360-22, 360-16, 360-10). Nominal strength by the plastic stress distribution (I1.2a): the steel shapes of the composite form at their Fy, the bars at Fysr, each in tension or compression by the side of the plastic neutral axis, the concrete 0.85 f'c over the whole compression side less the steel and bars in it, its tension neglected; 72 angles x 60 depths (`psd_point`). Pno = Fy As + Fysr Asr + 0.85 f'c Ac, tension Fy As + Fysr Asr (I2.1b, I2.1c). Length effects (I5 by I2): lambda = Pn / Pno with Pn of (I2-2) / (I2-3), Pe = pi^2 (EI)eff / (k lu)^2 the smaller of the two axes; (EI)eff = Es Is + Es Isr + C1 Ec Ic, C1 = 0.25 + 3 (As + Asr) / Ag <= 0.7 (360-22, 360-16), 360-10: Es Is + 0.5 Es Isr + C1 Ec Ic, C1 = 0.1 + 2 As / (Ac + As) <= 0.3; Es 200 GPa; Ec = 0.043 wc^1.5 sqrt(f'c) from the concrete's mass (outside 1500 - 2500 kg/m3: the material's E, told); k and lu from the slenderness data (auto: 1.0 / the alignment chart, length less the beam). Design curve: Commentary I5 Method 2 simplified - compression points x lambda x phi_c 0.75, moments x phi_b 0.90, from B'' (no axial load) straight up at B'''s moment to C'' (the compression whose nominal moment is B's: Fig. C-I5.3, so no design moment exceeds the section's own at the same load), tension x phi_t 0.90 (I2.1c). Not doubly symmetric: told (I2.1b and Method 2 are for doubly symmetric sections), the four signs of the moments tried. Slenderness of a composite column: Appendix 8 (LRFD, alpha 1.0) - Mr = B1 Mnt + B2 Mlt, Pr = Pnt + B2 Plt; B1 = Cm / (1 - Pr / Pe1) >= 1, Pe1 = pi^2 (EI)eff / (k lu)^2 (k 1.0 unless typed), Cm as A-8-4 (1.0 with loads along the column); sway ticked: B2 = 1 / (1 - P_story / Pe_story) with Pe_story the sum of the story's columns' pi^2 EI / (K lu)^2 (K sway from the alignment chart; concrete columns 0.4 Ec Ig) - an estimate of the story's sidesway buckling, not A-8-7 - or 1 with P-Delta lateral cases; nonsway: every moment is Mnt; no minimum moment (AISC has none). The section's picture draws the steel (blue). Not done: filled composite (HSS), the elastic / strain-compatibility methods, H1.1 interaction equations (Method 1), I1.3 limits (checked by Check Model already: REBAR_COMPOSITE).
* Floors on walls (16 Dec 2026, owner's ask "ทำเลย"): a membrane floor (deck / precast included) and a load panel without a receivers list rest on the top edges of the walls in their plane as on beams (`panel_loads.wall_tops`: an edge at the wall's highest level, the wall reaching below it; a wall standing on the floor carries nothing; `load_ends_with_walls` = the frames + "@wall:<area>:<k>"). One-way strips that reach a wall's top end there; a two-way floor gives the wall its tributary part. The load on the edge (`WALL_LOADS`) goes to the mesh nodes along it, each node the line load integrated against its hat function (resultant and moment kept); none found: a warning. A part cantilevering past a wall gives the wall its force; its moment is not followed. Deck / precast: a wall's top is a support (clear span less half the wall's thickness; shown as "wall W1"). Before this the walls took nothing from a membrane floor (its load went to the beams only, or was reported not carried).
* Deck / precast strength and deflection (16 Dec 2026, owner agreed to the combinations proposed): `DeckData.phi_mn` (per metre, force), `phi_vn` (per metre, force/length), `unit_E`, `unit_I` (one panel; the catalog's I when it gives one), `defl_total` (240 or 480) - typed, 0 / None: not checked. A unit simply supported over its span (a metal deck only on a single span; a continuous one: its tables): Mu = wu l^2 / 8, l = clear + h at most the centres (ACI 318-19 6.2.5.2); Vu = wu (clear / 2 - h / 2) (h / 2 from the face, 9.4.3.2 / 7.4.3.2); wu the largest of the strength combinations - those ticked in the check's Combinations tab (`DesignPreferences.deck_combos`), none ticked: all the model's, the model has none: ACI 318-19 5.3.1 (a)-(c) from the patterns' types - with the floor's own weight (product + concrete) in the patterns with a self weight multiplier; envelopes: each item on its own. Deflection 5 w l^4 / (384 E I / width): live (live, roof live, snow) <= l / 360; (1 + 2.0) x sustained (own weight, dead, superimposed dead) + live <= l / 240 or 480 (Table 24.2.2, 24.2.4.1; camber of prestressed units not counted - on the safe side). Over 1: the span fails (NG) with the reason. Top bars over the supports: below.
* Later the same evening (owner's asks): the arrangement options are drawn (`LayoutSketch`, in Deck / Precast Sections and in Assign > Slab > Deck / Precast Layout: a floor seen from above, full panels grey, cut ones purple, start / end of local 2, the first joint's distance for Manual); the crack-control result is green (passes) or red (fails); Define > Slab / Wall Sections leaves the deck / precast sections out (their own window) and offers Slab / Wall only in "Used for" - the deck sections kept as they are when it is closed with OK, their names not taken by a new one.
* Deck / precast sections redone (16 Dec 2026, later, owner's asks; CYPECAD's hollow-core module read for comparison - a library sheet of geometry and resistance, panels placed by direction, checks at the spans drawn): two ways only. **Catalog** - the product, strands / deck and topping picked; every value shown read-only; the capacity is the manufacturer's load table at each span drawn (the table shown read-only for the construction chosen; a catalog without one: not designed here, told). **Manual** - starts from the product picked (its values kept, now editable; its tables dropped); a precast unit (hollow core, solid plank, double-T) is designed from what is typed - f'c of the units, strands per panel, area and diameter of one, cover to their centre, fpu, gamma_p of Table 20.3.2.3.1, fpi / fpu (0.70 default), total losses (20 % default; the owner's choice of typing them) - by `design.precast` (ACI 318-19: fps (20.3.2.3.1), the compression block over the actual section with each concrete's f'c, phi by Table 21.2.2 with eps_ty 0.002 (21.2.2.2); Vc of Table 22.5.6.2 with d >= 0.8h, sqrt(f'c) <= 8.3 MPa, no stirrups; composite I with the topping transformed by Ec ratio, Ec = 4700 sqrt(f'c); the camber and the class (24.5.2.1) told) and its table of spans (allowable live load, 1.2D + 1.6L with D its own weight, moment / shear at h/2 / live deflection L/360) shown; the check of each span drawn (`_precast`): Mu / phi Mn, Vu / phi Vc at h/2 from the face with that section's Vu dp / Mu, deflection live <= L/360 and (1 + 2.0) x superimposed dead + live <= L/240 or L/480 (the unit's and topping's weights come with the camber, before the partitions), D/C the largest; a typed metal deck: not designed here (told). **Not designed** (`DeckData.design` False): the floor only carries its weight (from its geometry) and loads; the check says so, no top bars. Removed from the form: the sheet / unit weight (computed; only a typed metal deck's steel weight asked), the tables' span basis (the catalog's), the typed allowable load, the strength / stiffness fields (computed now), the joint offset, the narrowest cut panel and minimum bearing (the catalog's values still used). The fields are named by the letters drawn on the section (b, h, t, n, D, hr, tc, ...), the strands drawn in the webs at their cover. Crack control in the topping: none / welded wire mesh (wire diameter) / bars (size) at a spacing; needed 0.0018 x t per metre each way (24.4.3.2), spacing <= min(5t, 450 mm) (24.4.3.3), D/C and the spacing at which the size does. Laying: full panels from the start / from the end, centred with equal remainders, or Manual (the first joint at a distance). Assign > Slab > Deck / Precast Layout (new command, 563 commands): for the selected deck floors the span direction - global X, Y, an angle from X, or along a beam (a selected beam offered) - set as the floor's local-axes angle (`deck_angle`: local 1 along it; the one-way load follows), and the floor's own arrangement (`Area.deck_layout` / `deck_offset`, None: the section's). Tests changed on purpose: test_deck_precast_20261216 (catalog values read-only, Manual to edit; the table not picked from), test_unit_conversion (strand_gamma_p, strand_fpi, losses dimensionless), test_fix60_round5_window / round7_window (563 commands).
* Deck / precast capacity chosen (16 Dec 2026, owner's asks): the section form no longer writes out the catalog's source and notes (the data are in the program; they are in the tooltip), only a warning when its values were changed by hand. Weight and capacity: Capacity "From the load table at each span" (as before; the allowable typed is used only where no table reaches) or "Chosen" (`DeckData.capacity`): the product's load table is in the form (the rows of the construction chosen, shored / unshored; shaded cells: shoring while poured) and a cell clicked takes its load and span as the allowable load up to that span (or both typed); the check then gives D/C = the superimposed load / that load for every span up to it, a longer span NG ("span over that of the capacity chosen"). The check's column is called D/C (was Ratio).
* Deck / precast top bars over the supports (16 Dec 2026, owner's ask; the check's Top Bars tab, `design.deck_check.deck_top_bars`): precast units with a topping (a metal deck, or units without a topping: none) whose spans run on over a beam or a wall top into the next span - the next piece of the strip, or the next floor of the same section with the span the same way within half a panel (`_precast_runs`). Per metre of width the run is a continuous beam on pin supports at the supports' centres, spans centre to centre, one EI (`three_moment`), for the loads put on after the topping has set: the floor's area loads by pattern (its own weight - units + topping - too when shored); the strength combinations of the Combinations tab (as Mu / Vu), live / reducible live / roof live / snow on all spans and on the two spans next to the support (ACI 318-19 6.4.2(c)), the rest on all spans; Mu- the largest at the support's centre (not reduced to the face - on the safe side). As: a section 1 m wide, d = unit depth + topping - the slab cover (to the bars' centre, Project Settings), f'c of the section's concrete, phi 0.90 with eps_t >= 0.005 checked (else NG), at least 0.0018 x topping x 1 m (24.4.3.2); the bar of the tab (auto: 12 mm or the nearest size) of the material chosen (auto: the project's rebar; `DesignPreferences.deck_top_bar` / `deck_top_material`, design data), spacing rounded down to 5 mm, at most min(3h, 450 mm) (7.7.2.3); closer than max(2 db, 50 mm): NG, a larger bar. Each way past the support's centre: the farthest point of inflection of the patterns + max(d, 12 db, ln / 16) (7.7.3.8.4 asks it of one-third of the bars: taken for all), at least half the support's width + ld (25.4.2.1: Table 25.4.2.3, spacing >= 2 db and cover >= db else "other cases", psi_t 1.3 with more than 300 mm cast below, psi_e 1.0, psi_g by fy, lambda 1.0, sqrt(f'c) <= 8.3 MPa, at least 300 mm), rounded up to 50 mm. One row per support and pair of floors (the strip with the largest Mu-). Not checked: the units' own capacity for negative moment (prestressed units' top fibre), the bond between unit and topping (16.4), crack control of a metal deck over its supports, the units' end restraint.
* Deck / precast sections, 17 Dec 2026 (owner's asks): the section drawing dimensions every field (b over the panel; h / t or hr / tc at the right; c and ds of the strands; D and n of a hollow core's cores; p, bt, bb, ts of a metal deck; a metal deck one sheet, a precast unit wider than 5 x its depth 1.3 panels with a break line); the group is "Section" (no note on the letters); fields shown but not edited (catalog values, the name) are grey (`READ_ONLY_STYLE`). "Capacity check": Check / No check (one of two; `DeckData.design` kept as the field; the check's status "Not checked"); "Shored until the topping sets" with what it means in its tooltip (the weight of the panels and topping then carried by the composite section; the catalog's shored table). Manual precast: a span range (from / to / step) and Calculate for the computed table (live load, what governs, phi Vc at h/2). Typical starting values per kind (`D.TYPICAL`, `typical_deck`, each with its source in `TYPICAL_SOURCES`): solid plank 350 x 50 + 50 mm, 5 wires of 4 mm (CPAC Smart Structure Plank leaflet), wires of TIS 95-2540 Table 2 (12.6 mm2, 1670 N/mm2, proof / strength 0.85: gamma_p 0.40), pulled to 70 %, f'c 350 ksc, wire mesh 4 mm @ 200; hollow core CPAC HC 120 x 600 (5 cores sized from its area), 6 wires of 5 mm; metal deck Lysaght W-Deck 2W 0.90 mm, slab 100 mm (the sheet's weight from its profile); the strands' height and the 20 % losses assumed (said). A Manual kind change starts from that kind's values; Catalog -> Manual fills only the strands and f'c the catalog does not give. With no deck section the window starts with PLANK (Manual, typical: 50 + 50 mm; the short name the owner chose, 17 Dec 2026). Crack control: the wires' fy and the bars' fy are their own fields (`mesh_fy`, `bar_fy`; bars start from the project's rebar fy); 0.0018 holds for every fy (ACI 318-19 24.4.3.2, R24.4.3.2) and fy over 690 MPa is NG (Table 20.2.2.4(a)). The double-T is no longer offered (`DECK_KINDS`); files and catalogs with one still read (`LEGACY_KINDS`), its products left out of the list. Define > Deck / Precast Sections has a menu icon (`deck_sections`). Enter never presses a window's OK (`app/enter_guard.py`, installed at start and by the main window): an Enter no field used is taken at the dialog; a focused push button still takes its own Enter; message and file dialogs are left as they are; the Assign window's Enter = OK removed. Catalog (office, off the repository): CPAC Smart Structure Plank (350 x 50, 4 - 8 wires of 4 mm, topping 50 mm, shored / unshored, clear spans 2.00 - 4.50 m) from the leaflet's table image. Tests changed on purpose: test_deck_precast_20261216 (Check / No check, Not checked, the strands filled in Manual, 3 table rows), test_fix60_round5_window (Enter in the drift window no longer runs it).
* Deck / precast, 20 Dec 2026. (1) A reviewer's finding: a catalog whose tables are all of the other way of building (shored tables, an unshored floor) gave that table's value and could show OK. Now `D.tables_for(d)` keeps only the tables of the floor's way (and those that say neither); with none, `allowable_load` returns None, "no table for unshored construction (the catalog's: shored)", the check's status is No capacity and nothing turns it to OK; the form says it in red and shows no table. (2) The owner's ask: the strands of a typed precast unit are checked (`precast.strand_check`, ACI 318-19): clear cover 20 mm to the bottom, the unit's top and the panel's sides (Table 20.5.1.3.3, plant precast, not exposed, slabs, strands <= 40 mm), the same 20 mm taken to the cores (ACI gives no figure for an inner void: our reading, on the safe side; a strand cutting into a core fails), centre spacing >= 5 db for wires (25.2.5), 4 db for 7-wire strands (Table 25.2.4, its value for f'ci < 28 MPa as f'ci is not asked), and (4/3) dagg + db when the aggregate's size is given (`DeckData.strand_form`, `dagg`). Strands are taken one per web, inner webs first, then the edge webs; more than the webs: a second (third, ...) one in the webs, the middle inner webs first, spread evenly across each web - never in or under a core (the owner, 20 Dec 2026; before: the rest under the cores' centres, drawn inside them) (`strand_positions`); the cores now have webs of one width between them and at the edges (`core_centres`; area and inertia unchanged). The form shows the result red / green and rings the failing strands in the drawing; the check adds "strands: ..." problems (NG). The typical hollow core now has 4 wires (one per inner web: what round cores leave room for; CPAC's 6 and 8 need its shaped cores). Tests changed on purpose: test_deck_precast_20261216 (the manual hollow core of the strength test: 5 strands, not 8 - one of the 8 sat inside a core; the typical hollow core's 4 wires), test_deck_ui_20261217 (4 wires).

## Frame nonlinear hinges (manual and Auto, DPT 1303-57)

- Define > Nonlinear Hinges > Frame Hinges: hinge properties typed by hand - DOF, Force SF,
  Deformation SF, backbone B-C-D-E (plastic deformation / SF, force / SF), IO / LS / CP, its own
  negative side (Wall Hinges: planned). Define holds the properties; Assign puts them on members.
  Source: User-defined (typed) or a standard's table (owner, 20 Dec 2026: ready values) - DPT
  1303-57 Table 7.3-1 (concrete beams: flexure by (rho - rho')/rho_bal, C / NC, V / (bw d sqrt f'c);
  shear by stirrups <= d/2) or Table 7.3-2 (concrete columns: P / (Ag f'c), rho = Av / (bw s),
  V / (bw d sqrt f'c); shear rows; hoops above 0.7), primary / secondary; a, b, c and IO / LS / CP
  from the table (shown, not typed), B-C flat, the curve in My (typed). Other standards are offered
  once read from their source documents (`hinges_dpt1303.TABLE_STANDARDS`). An Auto hinge shows
  Source "Auto (from the member)". No Auto button in Define or in Assign > Hinges.
- Compact windows (owner, 22 Dec 2026: "too much room, too much to fill - make it like ETABS"; laid
  out after ETABS 21's Define Frame/Wall Hinge Properties, Hinge Property Data and Hinge Property
  Data for ... windows, seen 22 Dec 2026). Define > Frame Hinges (and Assign's Define...) opens a
  short list (`HingeListDialog`: Name / DOF / Kind; Add New..., Add Copy..., Modify/Show...,
  Delete, Generated...). Modify/Show opens one property alone (`HingePropertiesDialog(edit=name)`,
  about 860 x 470): Name / DOF / hysteresis, Source and Ductile / Brittle on two rows, the scale
  factors on one row, the curve tables beside the plot, the standard's table in a second tab
  (hidden for PMM), the long source note on one line (whole text in its tooltip). Cancel of the
  property keeps it as it was; Add New / Add Copy cancelled adds nothing; Delete refuses a property
  that is assigned; nothing reaches the model before the list's OK (one undo step). Assign > Hinges
  (500 x 380) and Auto Hinges (about 630 x 290) put their fields side by side.
- ETABS parity of Define (seen in ETABS 21's Frame Hinge Property Data, 20 Dec 2026):
  - DOF P, V2, V3, T, M2, M3. V2 / V3 hinges act on the end shear (the row of B^T plus the span
    loads' simply supported shear), their slip in series with the member (ElasticHingeFrame: each
    hinge a row b of the basic forces, force b.q + c, deformation adding b^T h); T on the twist.
  - Deformation controlled (ductile) or force controlled (brittle): rigid up to the maximum force
    (a ratio of the yield force Force SF, or a force; + and -), then all lost ("loses all its force at
    the maximum": state >E, performance >CP) or elastic; IO / LS / CP as force / maximum.
  - Extra points between B-C and C-D (`point_labels`); the state is read at B, C, D, E.
  - Beyond E: drops to a part of E's force, or extrapolated (`drop_after_e` False).
  - Scale factors of the negative side (`force_sf_neg`, `deformation_sf_neg`, 0: as the positive).
    The Kinematic hysteresis is symmetric (built on the positive side): the builder warns when an
    unsymmetric hinge uses it.
  - Table hinges: "Yield force from the member (its bars)" (`yield_from_member`, ETABS's "Use Yield
    Force"): My+ / My- of each member end it is assigned to, worked out when the analysis model is
    built (`hinges_dpt1303.member_yield`: beams at P 0, columns at the table row's P / (Ag f'c));
    Define > Generated... lists them by frame + H + number (ETABS's generated names); a member without
    bars says why.
  Assign > Frame > Hinges: a property, where (both ends, start, end, At), Add; the list is what
  the frames get (the frames with different hinges: added unless Replace is ticked); a sketch of
  the member shows the hinges.
- Hinge workflow after Codex's check of ETABS Ultimate 21.1.0 (22 Dec 2026, report
  Codex-ETABS-Hinge-UI; the ETABS files and pictures stay on G:, none in the repository):
  - Place (`FrameHingeAssignment.location`, `distance`; `engine.nonlinear.hinge_place`): At is
    "Relative to clear length" (0 the face at I, 1 the face at J; the clear length is between the
    end offsets), "Distance from I-end offset" or "Distance from J-end offset" (a length, in the
    unit shown). What was typed is kept, with the relative place it gave on each frame. The
    analysis recomputes the place from the distance (end offsets may change) and, as before, puts
    the hinge at the nearest element end, warning beyond 2 % of the clear length. Changed on purpose:
    a relative place between the ends was along the whole length (joint to joint), now along the
    clear length (as ETABS); 0 and 1 are where they were (the member's end elements). Reversing a
    frame swaps from I / from J; cutting a frame makes its hinges relative (where they were).
  - Assign's Check tab, before OK: every hinge each frame will have - generated name (frame + H +
    number in its list, as ETABS's B10H1), property, as given, relative place, distance from the
    I joint and clear length (unit in the header) - and the count of frames and hinges; a place
    beyond a frame's clear length is red and OK refuses it (which frame, which hinge).
  - Generated Hinges (Define > Frame Hinges > Generated...; read only): every hinge the analysis
    builds, traced to frame, end, DOF, property and source, with where it falls; the hinge picked
    shows the curve (plastic deformation, force: + and -), Force SF, Deformation SF, the yield
    force at B and IO / LS / CP (plastic, and / SF; DL / SD / NC for EN 1998-3; force / maximum
    for a brittle hinge) the analysis builds it with (`NonlinearBuilder.hinge(...).used`; a hinge
    from its member: that member end's My). Nothing there is edited: change the property.
  - Hinge Results: State (part of the curve, A-B ... >E) and Status (acceptance, <IO ... >CP;
    was "Range") in their own columns; Name (generated) and From I (unit) per hinge; filters by
    frame and hinge; This step or All steps (each hinge's steps together); Colours: Status or State
    for the graph's mark and the model window; "Same in model window" (the window opened from the
    menu stays beside the model window, which shows the case, step and colours picked) so view,
    graph and table are of one case and step. The graph's title names the case, step, State and
    Status of the mark. The summary counts hinges and, when fewer, the places (member ends) they
    are at; the 3D legend says "Hinge status (IO, LS, CP)" or "Hinge state (B, C, D, E)", "number
    of hinges", the step of how many, and "N yielded hinges at M places: one dot per place".
  - Keyboard: Enter in a field never presses OK (the program's guard; Add / Define / Remove /
    Performance Check are not default buttons); Tab goes in reading order (property, Define, Where,
    the place, Add, the lists, Remove, OK).
- Hinges from the documents Codex gathered (22 Dec 2026, standards-copy/Claude-Hinge-20261222,
  read from the page images; the PDFs stay on G:, none in the repository; each edition with its own
  equations and the AISC it cites):
  - Steel I beams (M3) and columns (M3, M2), `design.hinges_steel41`: ASCE 41-13 Table 9-6 with
    Eq. 9-1 to 9-4 (PCL by AISC 360-10 E3, phi 1, FyLB = fy, K given; a slender element by Table
    B4.1a, E7, is refused; P/PCL > 0.5 force controlled) and ASCE 41-17 Table 9-7.1 as corrected by
    its Errata 1 (the acceptance criteria are 0.25a, a, b ...), Eq. 9-1, 9-2, 9-4 (eta), 9-5 (tau_b),
    9-6, 9-7; PG/Pye > 0.6 or a = 0: elastic for flexure (refused); a member shorter than 2.6
    MCE/VCE (Eq. 9-33, shear yielding) refused. Fye = fy x the factor given (Table 9-3: 1.10 for a
    material not listed). Interpolation "the lower value" for each parameter. B-C flat; hysteresis
    Kinematic; the gravity axial force (not followed while pushed). Other standards skip steel
    members saying why (DPT 1303-57: no table; ASCE 41-06: needs AISC LRFD 1999 / 341-02; EN
    1998-3 Annex B: not in the set). Box (rectangular HSS) columns by note a of the column rows
    (b/t; 41-13: 110 and 190; 41-17: 0.55 and 1.12; b and h the clear widths less the inside corner
    radii, AISC 360 B4.1b(d); box PCL by Table B4.1a case 6); box beams refused (the tables give HSS
    for columns only). E4 does not apply (torsional unbraced length = lateral); E7 not done.
    Performance Check, steel shear against the expected strength: ASCE 41-13 Eq. 9-7 (0.6 Fye d tw,
    I web with h/tw <= 418/sqrt(Fy), else AISC 341: not checked, said); ASCE 41-17 by AISC 360-16
    Chapter G with Fye: G2.1(b) (kv 5.34, Cv1), G6 (minor axis, two flanges, kv 1.2, Cv2), G4 (box,
    Aw = 2ht, kv 5); tension field (G2.2) not counted.
  - Steel braces (frames of type Brace, steel; not EBF), one axial P hinge at end I: ASCE 41-13 Table 9-7
    (with AISC 341-10, 360-10) / 41-17 Table 9-8 (AISC 341-16, 360-16) - the same rows, transcribed apart.
    Tension: Pye = Ag Fye, Delta_T = Pye L/(EA); compression: PCE by AISC 360 E3 with Fye, phi 1, KL = the K
    given x the frame length (9.5.2.3.2 rules in the tooltip), Delta_c = PCE L/(EA); slender (KL/r >= 4.2
    sqrt(E/Fy)) / stocky (<= 2.1) / interpolated after the modifiers: note d compactness (1.0 highly ductile by
    AISC 341 D1.1 - 341-10: 0.30, 1.49, 0.55 sqrt(E/Fy); 341-16: 0.32, 1.57, 0.65 sqrt(E/(Ry Fy)) - 0.5 at the
    B4.1a limit, linear between; on the stocky row), note b / g (connections not to F2.6: x 0.8; tension
    except IO), note f (tension-only: tension acceptance / 2). W/I and rectangular HSS only (pipes, angles,
    2L, 2C refused). BRB (option): QCE = A Fy Ry (9.5.4.3.2), C at omega QCE (tension) and beta omega QCE
    (compression) with beta, omega from qualification tests (no hinge without them), Delta_y = QCE L/(EA),
    note j (not tested: x 0.7), note i (core strain 2.5 %: a, b, LS, CP capped).
  - Engine: the hinge material's Kinematic hysteresis is symmetric (built on the + side); a steel hinge
    whose - side differs (braces, BRBs) gets Takeda so its compression backbone is used (a braced frame
    pushed: the brace holds -PCE on B-C and falls to c PCE past C - tested).
  - ASCE 41-17 concrete: Table 10-7 (beams; its own transcription, the same numbers as 41-13's);
    Table 10-8 (10-9 for circular columns with spirals) by its equations with VyE (shear at
    flexural yielding) / VCol0E (Eq. 10-3.si, alpha_Col, k_nl 1, expected strengths), NUD the gravity
    force of Eq. 7-3 (Eq. 7-34 with the lateral forces not worked out), notes a (b to 0 at 0.7), b (n
    not below 0.1 for LS / CP), rho_t <= 0.0175 (0.0075 when ties are not anchored: details other
    than 135-degree hooks), rho_t < 0.0005 refused, VyE/VCol0E >= 0.2. rho_t = Av/(bw s) as the
    words of its definition (p. 66 also prints Av/(bd): flagged for review). Gravity of the 41-17
    Auto: Eq. 7-3, QD + QL + QS (QL 25 % of the unreduced live load); other standards unchanged.
  - Convert to User Prop (Generated Hinges opened from Define > Frame Hinges): a user property with
    the values the hinge is built with (force / force at B, deformations in model units, absolute
    acceptance criteria; brittle: its maximum force); that frame's hinge uses it on the list's OK
    (one undo step). No longer from a table, the member or P-M (said in `source_info`); the
    pushover is unchanged (tested).
- Assign > Frame > Auto Hinges (the frames picked, or all) makes RC hinges from the
  bars the members carry:
  - beams: M3 at both ends, Mn+ and Mn- of the section (phi 1, 7.2.2.2) at specified strength x the
    factors given (default 1.0); parameters a, b, c and IO / LS / CP from Table 7.3-1 by
    (rho - rho')/rho_bal, stirrups C / NC (s <= d/3 and Vs >= 0.75 V), V / (bw d sqrt f'c) in MPa,
    linear between rows; shear-controlled (V = V gravity + (Mn+ + Mn-) / clear span > Vn) rows by
    s <= d/2;
  - columns: M2 and M3 at both ends at the gravity axial force; Table 7.3-2 - the lower of the
    flexure and flexure-shear rows; shear rows when Vp = (Mn top + Mn bottom) / lu > Vn of Eq.
    7.3-1 (k 1, M/Vd 2 to 4, d 0.8h); P / (Ag f'c) > 0.7 with hoops not as the note asks: no plastic
    rotation;
  - gravity forces: QG = 1.1 (D + 0.25 L) (Eq. 5.2-4), a linear analysis of a copy of the model;
  - backbone: B at My, B-C flat, C to D down to c My, E at b; Takeda; names frame-DOF-I/J, marked
    as made by Auto (an edited one says "Edited from:").
- Auto cases: Modal (if none), NLGRAV (QG, load control), PUSH+X / -X / +Y / -Y (mode 0 of the
  modal case: the mode of the largest mass ratio in the pushed direction, signed to push the
  positive way; from NLGRAV; displacement control at the roof joint nearest the roof centre to a
  drift given, default 4 % of H), NLTH-X if a time history function is chosen.
- Not done by Auto (to check by the user): slab flanges, the target displacement of Eq. 5.3-8, the effective stiffness of
  Table 7.2-1, steel members, development / splice and joint rows. A preliminary model: not a
  certified assessment.
- Display > Static Pushover Curve (base shear against the control displacement, hinge counts per
  state and range per step) and Display > Hinge Results (state and performance per hinge per step;
  the picked hinge's force against its deformation, step by step, the step shown marked - as
  ETABS's hinge plot).
- Target displacement, DPT 1303-57 (`design.target_dpt1303`, in the pushover window): the idealised
  curve of Figure 5.3-1 (first line through the curve at 0.6 Vy, Vy by equal areas up to Dd = the
  peak or dt, the lower - iterated), Te = Ti sqrt(Ki / Ke) (Eq. 5.3-7, Ti of the push's mode, Ki the
  curve's first slope), R = Sa / (Vy / W) Cm (Eq. 5.3-9, W = the mass in the direction x g, Cm the
  mode's effective mass ratio or typed, 1 when Te > 1 s), C1, C2 (soil a = 130 / 90 / 60), C0 =
  Gamma_1 phi at the control joint (method 1) or typed, Sa typed or from a spectrum function at Te;
  dt = C0 C1 C2 Sa Te^2 / (4 pi^2) g (Eq. 5.3-8).
  Tables 5.3-1 and 5.3-2 are not transcribed (Cm, C0 from the modal analysis or typed).
- (21 Dec 2026, QA review of build 96afb02c9a82) the target displacement window:
  - any input changed (soil, Sa source, Sa, C0, Cm, the R < 1 choice) clears the result, the
    idealised line and the dt mark at once ("Inputs changed: press Calculate."); a Calculate
    that fails leaves no result;
  - refused, with the reason: C0, Cm, W or Ti not above 0 or not a number, Sa not above 0 or
    not a number at Te, a spectrum with no value at Te, a curve with no shear or with values
    that are not numbers, a soil class not A to F;
  - said: a push mode that is not the mode of the largest mass ratio in the direction, a C0
    typed unlike the mode's, an analysis stopped early, a curve short of 1.5 dt (5.3.3.2.1: the
    curve from 0 to 1.5 dt), dt beyond the curve;
  - R < 1: the standard (and FEMA 440 5.2.1) gives no rule. "C1, C2 by the equations" (default:
    as written, C1 may be below 1) or "C1 = C2 = 1 (elastic)"; the other value is shown beside;
  - the hinges "at dt" are those of real steps: the first step at or past dt (its displacement
    and how far past) and the step before; states are not interpolated. "New Case to dt..."
    makes a copy of the push that stops at dt (its last step is the state at dt);
  - the result steps: the case's steps and the sub-steps the analysis added (strength-drop
    releases at a held displacement) told apart.
- Control joint (DPT 1303-57 5.3.3.2.3: the centre of mass of the roof level): the roof joint
  nearest the centre of the lumped masses of the analysis nodes at that level (the model's mass
  source); the joints' centre when no mass is found there. Ties: the nearest, then the smallest x,
  then y, then the name - never the order of a set (QA H02: it changed with PYTHONHASHSEED). Auto
  Hinges shows the joint, why, the joints as near, and keeps the joint of existing pushes; it can
  be chosen. With a penthouse: choose a joint of the main roof.
- Define > Load Cases: Add asks the type (Linear Static, Modal, Nonlinear Static gravity /
  pushover); a nonlinear static case shows its modal loads (modal case, mode - 0 = the
  fundamental in the control direction -, scale factor), checked on OK and by Check Model (a
  modal case not defined, a mode beyond its modes, a push with no load); control, DOF,
  geometric nonlinearity, start case chosen from lists.
- Hinge colours (`app.hinge_colours`, one table for the model window, Hinge Results and the
  pushover table), one scheme at a time (Display > Deformed Shape, "Hinges"): by performance
  (the Status - was "Range": No IO/LS/CP, B to IO, IO to LS, LS to CP, >CP) or by state (B to C, C to D, D to E,
  >E); A to B (elastic) not drawn, grey in the tables; no yellow. The legend at the top left
  counts hinges (not dots). Each dot inside its own member (owner, 20 Dec 2026: the column's
  hinge under the beam, the beam's beside the column - not one dot at the joint): 10 % of the
  flexible span from its end, at most 2.5 % of the model's size, on the deformed chord; one dot
  per member end (M2 and M3 there: the most severe). The shape is the case's last step, or the
  step typed in Display > Deformed Shape ("Step of a pushover", 0 the last; 21 Dec 2026): the
  dots and the legend are that step's.
- EN 1998-3 Annex A hinges (21 Dec 2026, read from BS EN 1998-3:2005 + AC1): Auto (Standard "EN
  1998-3") and Define > Frame Hinges (Source "EN 1998-3 Annex A (from each member)": the values of
  each member end, worked out for the analysis; Generated... lists them). Per end and direction:
  My of the section and bars (phi 1, strengths times the factors - mean / confidence factor, 3.5);
  theta_y by (A.10a) with av (default 1; Auto, 22 Dec 2026: 1 when My > Lv VR,c, VR,c of EN 1992-1-1
  6.2.2(1) (6.2a/b) with C = 0.18 (gamma_c 1: a resistance) and the strength given) and z = d - d';
  the NC capacity by (A.3) - its plastic part, gamma_el 1.8 / 1.0 (default; the NOTE of A.3.2.2:
  suits analyses in plastic rotations) - or by (A.1) less theta_y (gamma_el 1.5 / 1.0); without
  detailing for earthquake resistance / 1.2 (A.3.2.2(3)); alpha by (A.2) (the bars restrained: the
  corners and one per tie leg), rho_sx = legs parallel to the load x leg area / (b sh), rho_d = 0;
  SD = 3/4 theta_u (A.3.2.3), DL = theta_y (A.3.2.4) - kept as IO, LS, CP and named DL, SD, NC in
  Hinge Results and the 3D legend when the hinge is of EN 1998-3 (plastic: 0,
  3/4 theta_u - theta_y, theta_pl). The curve: B at My, flat to NC, then all strength lost (the
  standard gives no residual). Not from the standard (said in the notes): phi_y of a cracked
  elastic section at the first tension bar's yield; w, w' on b d (only w'/w and the 0.01 floors
  enter); Lv = 0.5 x the clear length (A.3.2.4(5)); the compression layer of bars for w', the
  rest (tension and web) for w. Shear (A.3.3.1): in the Performance Check (below). Not made: lap
  splices (A.3.2.2(4), A.3.2.4(3)),
  smooth bars, walls (A.11), FRP / jackets (A.4).
- P-M hinges (21 Dec 2026): an M2 / M3 hinge of a concrete column may follow its axial force
  (`HingeProperty.pm_interaction`; Define > Frame Hinges, "P-M interaction"): the curve's moments
  times Mn(P) / Mn(P of the curve), Mn of the member's section and bars (the ACI stress block, phi
  1, the strengths times `pm_strength`), P the element's axial force at each iteration (the
  tangent includes dMn/dP); isotropic (the same curve scaled, as ETABS's P-M hinges), the
  deformations and IO / LS / CP not scaled. P of the curve: a table hinge's P/(Ag f'c) x Ag f'c,
  else `pm_p_ref` (compression +). The ratio is kept above 0.02; past the curve's ends (the axial
  capacity in compression or tension) the result says "axial limit". Hinge Results shows P
  (tension +) and My/My curve. Auto makes the columns' hinges so (option "Columns: My follows
  the axial force", on), P of the curve = the gravity P, the expected strengths; a, b, c and
  IO / LS / CP stay those of the gravity P/(Ag f'c).
- Fiber P-M2-M3 hinge from the member (`fiber_from_member`; Define > Frame Hinges, DOF "PMM",
  Section "From the member"): the column's own outline cut into about 24 x 24 fibers less the
  bars' area, a fiber at each bar; the concrete's and the bars' nonlinear curves when their
  materials have one, else unconfined concrete (Kent-Park: f'c at 2 f'c / E, 0.2 f'c at 0.005) and
  Menegotto-Pinto steel (b = 0.01), said in the warnings - the core's confinement is not counted;
  over the hinge length (0: half the depth) at the member end (force-based element, plastic-hinge
  integration, as the fiber hinges before). The hinge's state is B to C once it has plastic
  rotation; IO / LS / CP as plastic rotations typed.
  Hinge length rule (22 Dec 2026, `hinge_length_rule`, "From the member" only), from the largest
  longitudinal bar (db) and its material's fy (fu): Paulay & Priestley 1992 Eq. 3.60, lp = 0.08 l +
  0.022 db fy (MPa); or Priestley, Calvi & Kowalsky 2007 Eq. 4.30-4.31, LSP = 0.022 fye dbl, Lp = k LC
  + LSP >= 2 LSP, k = 0.2 (fu/fy - 1) <= 0.08 - the two kept apart. LC = `lc_ratio` x the member
  length (0.5 double curvature, 1.0 a cantilever: the user's), fye = `fye_ratio` x fy (the user's;
  1.0 by default, i.e. nominal - said). No bars, no fu (PCK): refused. Hinge results give HingeLength.
- Fiber wall hinges (22 Dec 2026, `WallHinge.kind` "Fiber", the default; wall.WallFrame) - as the
  vertical shear wall hinge with an auto fiber P-M3 hinge of the other program (its technical note
  "Wall Hinge Models", Feb 2022, kept on G:): the wall object (rectangular, upright, no opening) is
  one shell element in every case (the mesher's explicit 1 x 1; nodes of other meshes on its edges
  are tied to it - it is always the master side). In nonlinear cases its in-plane vertical and
  shear behaviour is an equivalent frame from the middle of the bottom edge to the middle of the top
  edge (the edge's mean translations, rotation (w2 - w1)/L: the edges stay straight); the shell keeps
  s11, plate bending, transverse shear and a drilling tie of 1e-4 of its own. The frame is a
  force-based fiber member (WallFiberMember) with the wall's shear flexibility 1/(G t lw f12) added
  (also in its compatibility), fiber sections of the whole wall (concrete strips <= 0.1 m in two rows
  through the thickness, the bars smeared over the strips) over a plastic hinge length lp at each end
  (HingeRadau) and the elastic wall (Ec Ig f22) between; lp = the given hinge length, else ASCE 41-17
  10.7.2.2 0.5 lw not over the height; if 8 lp > 0.9 H, fiber sections along the whole height
  (Lobatto 5). Difference from the other program's mid-height hinge: the critical section is the
  wall's end (base) - a better place for the base demand; said in the reports. Shell forces F22, F12
  of these elements come from the frame (P/lw, 12 M y/lw^3 at each Gauss point's height, V/lw in the
  shell's sign - tested against the linear shell). Results per wall: P (compression +), M bottom /
  top, V, the hinge regions' rotations, plastic rotation = rotation beyond that at the first yield
  of the end section (bars past fy/Es or concrete past epsc0), extreme strains, and ASCE 41-17 Table
  10-19 (i) (design/hinges_walls41.py: values read from the page; bilinear between the listed ratios,
  held outside; "Partial" boundary = 80 % of the confined values, note b) - ((As - A's) fy + P)/(tw lw
  f'c) with As / A's the bars in tension / compression at the end section, V/(tw lw sqrt f'c) in lb,
  in., psi; Status of the larger plastic rotation now and PeakStatus of the largest reached.
- P-M3 wall hinges (22 Dec 2026, `WallHinge.kind` "PM3"; wall.WallPMFrame) - the same one-element
  wall and equivalent frame as the fiber kind, but the frame is elastic (the wall section's stiffness
  with its modifiers f22, f12 - said when f22 > 0.5: Table 10-5 gives 0.35 Ec Ig for cracked walls) with
  a rigid-plastic M3 hinge at each end (ElasticHingeFrame, builder.hinge): ASCE 41-17 Fig. 10-1(a),
  B-C flat (10.3.1.2.2 allows 0 to 10 % of the initial slope), C-D drop to c, E at b, then lost; a, b,
  c and IO, LS, CP of Table 10-19 (i); hysteresis Takeda. My = Mn(P) of the wall section with its
  own bars smeared in strips (ACI 318 block, eps_cu 0.003, phi 1, f'c and fy times the hinge's
  expected / specified factors), following the axial force (pm, normalised at the P the hinge was
  made for). The table's ratios: P = the wall's axial force when a case that continues from another
  starts (the gravity case before a push; domain.start_case), 0 with no case before (said in the
  results); As / A's = the bars in tension / compression at Mn(P); V = 2 Mn(P) / the height of the
  wall stack above the section (ASCE 41-17 10.7.2.4.1: the lateral force, uniform over the height,
  that develops Mn - a reading for the table's V, said). Made again at the start of such a case
  unless already yielded. Results: P, M, V, plastic rotations at the bottom and top hinges, the
  worst state (A to B ... >E) and ranges now and at peak, the ratios and criteria used.
- Shear hinge of P-M3 walls (22 Dec 2026, `WallHinge.shear` "Table 10-20"): a rigid-plastic V2 hinge in
  series on the equivalent frame (ElasticHingeFrame). Vn = ACI 318-19 18.10.4.1 (alpha_c by hw/lw of the
  wall stack - 18.10.4.2 the greater of the stack's and the object's - lambda 1, rho_t of the wall's
  horizontal bars, f'c and fy times the expected / specified factors), not over 0.83 sqrt(f'c) Acw
  (18.10.4.4; the 0.66 limit for walls sharing a lateral force is not applied - said). Curve ASCE 41-17
  Fig. 10-1(b) (10.7.2.2 allows it; Fig. 10-1(c) needs the drift of D, which Table 10-20 does not give -
  pending its source, Elwood et al. 2007): B-C flat, C at the total drift d, drop to c, E at e, then
  lost; Table 10-20 (i) by the axial ratio <= 0.05 / > 0.05 (the same ratio as Table 10-19's, at the
  start of the case). The hinge's slip = the table's drift x H less the wall object's own elastic drift
  at Vn (H/(G t lw f12) + H^3/(12 Ec Ig f22), ends held from turning - a reading). Acceptance IO / LS /
  CP on the wall object's story drift (Fig. 10-5: the top edge's mean displacement along the wall less
  the bottom's, over H). P over 0.15 Ag f'cE (note b): "Force-controlled", V / Vn shown. Fiber walls
  keep an elastic shear (said).
- Walls' own bars (2026-12-22, Detailing > Add/Edit Wall Rebar, `Area.wall_rebar` =
  model.wall_rebar.WallRebar): vertical and horizontal web bars in 1 or 2 curtains; at each end no
  boundary element, boundary bars with ties, or a special boundary element (bars over a length,
  ties / hoops, legs across the thickness, cover - 0: the project's column cover). Wall hinges use
  these bars (the bars given in a wall hinge of a file of 22 Dec 2026 before are still read: their
  end bars were more bars on top of the web's; the walls' own boundary bars replace the web's over
  the boundary). Detailing checks (Check Model, and the first one in the status line after Apply),
  ACI 318-19 only (another detailing code: said not checked) - read from the page images: Table
  11.6.1, 11.7.2.1, 11.7.2.3, 11.7.3.1; with the project's seismic detailing Special (a special
  structural wall): 18.10.2.1, 18.10.2.2 (hw/lw of the wall stack), 18.10.6.5(b) (edge ratio over
  2.8/fy without ties; ties' spacing by Table 18.10.6.5(b) - the critical-section row for walls
  starting less than lw above the stack's base), 18.10.6.4(b) (hu = the story height), (e), (f)
  (every boundary bar taken as held), (g) Table 18.10.6.4(g) (Ag = lbe b, Ach = bc1 bc2, bc1 = lbe -
  cover, bc2 = b - 2 cover). The rules that need the forces (Vu triggers, whether special boundary
  elements are required, c) are said as notes, not decided. The ACI 318-19 errata were not on hand.
- Rebar commands (2026-12-22, owner): Add/Edit Beam / Column / Wall Rebar, Copy, Remove, Show Rebar
  Labels / in 3D and More Rebar Commands are in the Detailing menu (same command ids); Design >
  Concrete Frame Design keeps the design commands and the Interaction Diagram.
- Layered wall hinges (22 Dec 2026, Assign > Wall > Wall Hinge, `Area.wall_hinge` = model.nonlinear.WallHinge,
  kind "Layered"; engine/nonlinear/wall.py NLWallShell). In nonlinear cases each four-node element of a wall with a
  wall hinge replaces the linear shell: a layered membrane with directional components (the
  layered-shell "practical shear-wall" model of the reference analysis manual, kept on G:) - s22
  (vertical) by the concrete's curve over the thickness plus the vertical bars smeared (curtains x
  bar area / spacing, plus end-zone bars spread over their zone), s11 = Ec e11 and s12 = Ec/2 g12
  (linear, uncoupled, nu = 0); plate bending, transverse shear and the drilling tie linear as the
  linear shell. Sampled at the 2 x 2 Gauss points; membrane = bilinear + the two QM6 incompatible
  modes (amplitudes solved per element, condensed; a 1e-8 fraction of their elastic stiffness keeps
  them determined when every point is at zero tangent). Linear limit = the linear shell exactly
  (tested). Concrete curve: the material's nonlinear curve, else unconfined concrete without
  tension (said); bars: their curve, else Menegotto-Pinto b = 0.01 (said). Elements over an aspect
  ratio of 4 are warned (a 0.25 x 2.5 m mesh over-estimated the strength by 7 %; 0.25 x 0.5 m was
  within 2 % of the hand plastic moment). Triangles and elements not upright stay linear (said).
  Shell forces F11 F22 F12 of these elements are the element's own. Hinge Results lists each wall:
  vertical strains now and peaks, state "Bars yielded" (past fy/Es of the bar curve) / "Concrete
  past peak" (past epsc0) / "Elastic". No acceptance level for walls yet (ASCE 41-17 Table 10-19
  gives plastic hinge rotations: the conversion is pending a decision).
- Performance Check (21 Dec 2026; Hinge Results > Performance Check..., Static Pushover Curve >
  Check at dt...): the members with hinges at a step of a pushover against a level (IO / LS / CP;
  EN 1998-3: DL / SD / NC). Flexure: the worst range of the member's hinges within the level.
  Shear, for members whose hinges Auto made (`HingeProperty.source_info` keeps the standard, the
  member kind and the factors): the demand |V2| (M3) or |V3| (M2) at the end face at the step
  (`Results.frame_end_forces_at`: the element end forces saved with each step when Save Steps is
  Multiple, the case's member loads at their final scale; N compression +); the capacity by
  EN 1998-3 (A.12) with Vw of (A.13) - mu_pl = the hinge's plastic rotation / theta_y, x the
  compression depth at Mn(N), rho_tot on b h, Ac = bw d, gamma_el 1.15 primary / 1.0 - and for
  columns with Lv/h <= 2 the lower of it and (A.16); or as DPT Auto works out shear control
  (columns: Eq. 7.3-1 with k = 1 - ASCE 41-06 Eq. 6-4 / 41-13 Eq. 10-3 the same - ; beams: Vc + Vs).
  EN 1998-3 primary members (22 Dec 2026, EN 1998-1:2004 5.2.4 and EN 1992-1-1:2004 Table 2.1N read):
  fc / gamma_c and fyw / gamma_s in (A.12)-(A.16) (A.3.3.1(1), (6); Table 4.3: brittle capacity = mean
  / CF / partial factor; the hinges' f'c, fy factors carry mean / CF) - 5.2.4(2) persistent 1.5 /
  1.15 (the recommended choice), (3) accidental 1.2 / 1.0, or typed (National Annex); and the lower
  of that and EN 1992-1-1 (A.3.3.1(4)): with stirrups the lower of VRd,s (6.8) and VRd,max (6.9) at
  the cot(theta) within 1 to 2.5 giving the most, z = 0.9 d, nu1 = 0.6 (1 - fck/250), alpha_cw
  (6.11aN-cN); without, VRd,c (6.2a/b). A member is OK when flexure and every shear check are.
  Joints (A.3.4.1, for columns with EN 1998-3 hinges): demand of EN 1998-1 5.5.2.3 (5.22) / (5.23),
  gamma_Rd 1.2, As in the most adverse sense, fy of the beam bars (mean: Table 4.3 demand), Vc the
  shear of the column above at the step (0 at the roof); capacity 5.5.3.3 (5.33) (exterior x 0.8),
  eta = 0.6 (1 - fck/250), fcd = fc / gamma_c, nu_d of the column above, bj (5.34a/b), hjc the
  column's extreme bar layers; joint hoops (5.35)-(5.37) not checked.
  At dt: the first step at or past dt (states not interpolated). A tool for the engineer, not a
  certified assessment.
- FEMA 440 (21 Dec 2026, read from FEMA 440 (2005)): in Static Pushover Curve, Method "FEMA 440
  equivalent linearization (Ch. 6)" - Procedure A (6.4, 6.6: the next trial is the average of the
  last trial and its result): capacity spectrum Sd = D / C0, Sa = V / (Cm W); the bilinear of
  ATC-40 8.2.2.1 (22 Dec 2026, read from the scan: Figure 8-9 - the initial stiffness, then a line
  back from the trial point with areas A1 = A2; until then the secant at 0.6 ay); beta_eff (6-4 to 6-6), Teff / T0
  (6-10 to 6-12), B (6-17) on the 5 % spectrum (a spectrum function is needed; a typed Sa is
  refused); notes when T0 is outside 0.2 to 2.0 s, mu > 10 or the point is past the curve. The
  1.5 dt rule of DPT 5.3.3.2.1 is not applied to this method. Both methods add the strength limit
  of 4.4: alpha_e = alpha_P-Delta + lambda (alpha_2 - alpha_P-Delta) (4-1; lambda 0.2 / 0.8 typed,
  alpha_P-Delta typed, default 0), alpha_2 the slope from the peak to 0.6 Vy (Figure 4-3; to the
  curve's end when it does not fall so far: a bound), R_max (4-2, 4-3) against R.
- Target displacement, more methods (22 Dec 2026, read from the standards): ASCE 41-06
  3.3.3.3.2 (Eq. 3-14, R of 3-15) and ASCE 41-13 7.4.3.3.2 (Eq. 7-28, mu_strength of 7-31) - the same
  equations as DPT 1303-57's (C1, C2, a = 130 / 90 / 60), Cm = 1 when the fundamental period Ti
  > 1 s, C0 from the mode or from Table 3-2 / 7-5 (the same values; stories interpolated, 10+), R
  against R_max / mu_strength against mu_max (Eq. 3-16 / 7-32: the NSP is not permitted above it);
  EN 1998-1 Annex B (N2): Phi_i = F_i / m_i of the push per level (the push's joint loads and the
  lumped masses in its direction, saved with the result as `push_pattern`), normalised at the
  control level; m* (B.2), Gamma (B.3), F* = Fb / Gamma, d* = dn / Gamma (B.4, B.5); elastic-perfectly
  plastic with d_y* = 2 (d_m* - E_m*/Fy*) (B.6), d_m* at the peak base shear (the program's
  reading of "the formation of the plastic mechanism"), at the last point, or iterated with d_t*
  (B.5, optional); T* (B.7), d_et* (B.8), (B.9)-(B.12) with Tc typed, d_t* not above 3 d_et* (AC1,
  can be off); dt = Gamma d_t* (B.13); the curve to 1.5 dt (4.3.3.4.2.3).
- Auto hinges by ASCE 41-06 (Tables 6-7, 6-8, as published: Supplement 1 and the 41-06 errata not
  read) and ASCE 41-13 (Tables 10-7, 10-8, 10-11; errata of 2018: nothing in these tables), each
  edition its own values: beams by (rho - rho')/rho_bal, C / NC, V/(bw d sqrt f'c) in psi units
  (3, 6; MPa x 12.04), shear control as DPT's Auto; 41-06 columns by P/(Ag f'c), C / NC, V index
  (shear-controlled: no modelling parameters - force-controlled, a = b = 0; above 0.70 Po row iv);
  41-13 columns by the condition of Table 10-11 (Vp/Vo, Vo of Eq. 10-3 with k = 1, the hoop details
  chosen; note a), then Table 10-8 i / ii / iii (P/(Ag f'c), rho = Av/(bw s), V index), note c above
  0.7 Ag f'c. Development / splice / embedment conditions are not detected; steel members are not
  made (ASCE 41 Tables 5-6 / 9-6 need P_CL of AISC 360, not in the documents read).
- Hinge Results: the units in the headers (Rotation (rad), Moment (kN-m) ...; a Units column
  when the DOFs are mixed), the force of P / V hinges in force units, numbers with significant
  digits (never -0.00000), the graph titled Frame / Hinge / DOF / End with Moment-Rotation (or
  the DOF's own words); the plot's title and legend in a strip above it, the mark's text kept
  inside.
- Bending rotations of a hinge, two ways (22 Dec 2026, `design/hinge_limits.py`): a parametric P-M2-M3 hinge, a
  single M2 / M3 hinge and an interacting hinge take C, E, D / B and IO, LS, CP typed, from a table or from the member's
  own section. New properties start from the table (owner, 22 Dec 2026); a file without the choice is typed, as before; Generated Hinges > Compare lists every
  bending hinge's values as used, by the table and by the section. Both at the gravity axial force: QD + 0.25 QL + QS
  (ASCE 41-17 Eq. 7-3) of a linear analysis, the end with more compression, or typed.
  Table - steel AISC 342-22 Table C3.6 (columns, braces) and C2.2 (beams with |P| under 0.1 Pye), slenderness limits of
  AISC 341-22 Table D1.1b, Lv the joint-to-joint length, eta 0, MCE (lateral-torsional buckling at Lb, F2 of AISC 360-22 without the bound Mp;
  local buckling F3, F6) and psi of Eq. C2-4; psi 0: no hinge, said. Lb / L 1 for new properties, 0 = braced. Under
  gravity tension a column gets no more than at P = 0; concrete
  ASCE 41-17 by the Auto Hinges routine with the materials' own strengths. The moment drops at C (D / C = 1) to c x the
  moment at the same P; the axial strength is kept (D / B axial 1) until E: steel AISC 342-22 Table C3.3 in tension (7 dT),
  C3.4 in compression (given for braces), concrete ASCE 41-17 Table 10-17 (total strain 0.03 / 0.01, given for chords of
  infilled frames) - the nearest documents, not rules for columns. A parametric hinge has one set of values for
  both directions and one IO, LS, CP for both axes: the smaller, through the axis 2 / axis 3 ratio.
  Section - moment - curvature by Priestley, Calvi and Kowalsky (2007) 4.2, 4.3 (`design/section_capacity.py`): bars with
  strain hardening (eps_sh 0.008, eps_su 0.09 - the book's typical values, not the material's), Mander core (Ke 0.75
  rectangular, 0.95 circular; the smaller of two confining stresses), cover to 0.004 then to 0 at 0.006 (0.006: the
  program's choice), no tension in concrete; the limit strain 0.004 + 1.4 rho_v fyh eps_su / f'cc at the core's edge or
  0.6 eps_su in a bar; steel sections elastic - plastic at Fye to 0.02 in compression. theta_p = (phi_u - phi_y) Lp, Lp
  of Eq. 4.30 / 4.31 (steel: k LC). CP = theta_p, LS = 0.75 CP, IO = 0.67 LS and not over the serviceability limit: the
  factors of ASCE 41-17 7.6.3, which gives them for test curves with peer review - used here by analogy, not a claim of
  compliance. Bars also stop at
  0.05 in tension and 0.02 in compression (ASCE 41-17 10.3.3.1), and the extreme fibre at 0.005 when the ties are wider
  than 4.2.5(c) allows. Shear ends it earlier when M / LC with bars at 1.3 fy meets the modified UCSD strength (4.7.3,
  assessment values, gamma falling with curvature ductility); met at yield: no plastic rotation. Then held to the table
  (`cap_table`): C, IO, LS, CP not over the table's, E and the residual the table's; no table row: all strength lost at C,
  with a warning. Lap splices and loss in cycles are not in it.
- Hinges ready with the first choices (22 Dec 2026, owner: usable without knowing hinges; `hinge_limits.recommended`):
  concrete ASCE 41-17, steel AISC 342-22. Beams M3; concrete columns P-M2-M3 on the ACI 318 surface (phi 1); steel
  columns parametric P-M2-M3 on Eq. C3-4; braces ASCE 41-17 (Auto Hinges only). Values by the table, on the safe side of what is
  not known: Lb = L; a free end bends in one curvature (LC = L, Cb 1). Gravity case QD + 0.25 QL + QS. Strengths are the
  materials' own (steel without Fye: 1.10 fy). Check Model, before each run: HINGE_VALUES (error: what a member lacks) and
  NO_HINGE (warning: members left elastic in the push).
- Define makes properties, Assign puts them on members (owner). Define > Frame Hinges > Add New Property: the material,
  its standard, the member, the type (beams M3, columns P-M2-M3 first), the name - OK and it is in the list, ready; Adjust
  the values, or Modify/Show later. A material shows its own standards only. DPT
  1303-57, ATC-40 and FEMA 273 there are one row for every member, and the window says so. Assign > Frame > Hinges: a
  property, or Auto (Auto Hinges for the frames picked). Auto Hinges: a standard for concrete and one for steel. With the
  first of each and no input changed the hinges are shared properties that follow the model (`AutoOptions.is_plain`); else
  one for each member end. A property the user has changed is kept: the new one gets a number.
- A fiber hinge is its fibers at the member's end over the hinge length alone (HingeRadau's end point, weight lp; the
  second Radau point elastic, as forceBeamColumn HingeRadau), frame hinges, HingeRadau members and fiber wall hinges alike
  (22 Dec 2026, Codex P1-01; before: over 4 lp - too soft). The critical section is the end (face), not the middle of the
  hinge length. The ACI surface of interacting hinges (`pmm_hinge._aci_surface`): 32 directions of the neutral axis in the
  section's proportions, each with the depths its curve needs - about 1 % at most under the section's strength (before:
  up to 3.5 %, 9 % near Po); worked out once for a section and its bars.
- No hinge is left out (24 Dec 2026, Codex P0-01, P0-02; before: a fiber hinge took the place of the other hinges of its
  element, of end releases, and a tension / compression limit was not applied with hinges - warnings nobody had to read). In
  series with fibers: V2, V3, T, and bending where the member has no fibers (`elements.SeriesHingeFrame`: f_h(h) = b q_core(v -
  b^T h) + c); limits with M, V, T hinges (`LimitedHingeFrame`). What has no model stops the run: `hinge_place.conflicts`, one
  rule for Assign, Check Model (HINGE_CONFLICT), Generated Hinges and the solver. Generated Hinges > Status: used, used but not
  as given (`changes`: given, used, why), or stops the run.
- First choices of a new concrete hinge (24 Dec 2026, owner: the best for use, nothing to set): strengths expected - 1.50 f'c,
  1.25 fy (ASCE 41-17 7.5.1.3, Table 10-1), table input "strength"; a member with a free end told by itself ("ends": "auto" -
  LC = L, Cb 1; an LC typed goes before); columns P-M2-M3 with Takeda's energy in their loops (`par["loops"]`): the unloading
  stiffness My / ((1 - e) th_p), e = (mu - mu^0.5) / (2 (mu - 1)) of the e-p-p loop (Takeda, Sozen, Nielsen 1970; alpha 0.5, beta
  0: Priestley et al. 2007), mu = 1 + th_p / th_y, th_y = My LC / (3 EI). A push one way is the same. Properties made before
  have none of the three and keep their results.
- The curve of a hinge counts x - q / kh, its deformation less its first elastic part (`CoupledHinge.plastic`), whatever its
  unloading stiffness is by then (24 Dec 2026: parametric hinges with energy degradation looked for C at x - q / kd - a one-way
  push lost its strength at 0.046 rad in place of 0.030).
- Model windows are made when first opened (24 Dec 2026: each starts the graphics driver again); what they will show is kept
  in `ViewportArea.waiting`. structstudio.log says where the time of a start went.
- A hinge acts where it is put (22 Dec 2026, Codex P0-01; before: at the nearest element end). Within the clear length the
  mesher gives the member a joint of the hinge's own (`mesher._hinge_cuts`: joined to nothing else, in no diaphragm, no
  restraint); at a face, or nearer than 2 % of the member to a joint or a face, it is a row of the element's section forces
  at its place (`ElasticHingeFrame`, `FrameHinge.xi`: exact with span loads). Relative 0 / 1 is the face of the end offset
  also when that offset is not all rigid. Models with such hinges give other results than before; a hinge at the end of a
  member without offsets, or with rigid ones, does not. A relative hinge length (curvature, strain, parametric, fiber) is of
  the clear length of the member (`builder._clear_length`; before: joint to joint), Use Yield Rotation of the whole member,
  both however many analysis elements it has.
- Define sets the starting values, all of them, Assign what is of the member (owner, 22 Dec 2026). A property by a standard
  shows no member's number; every value of it is the standard's (empty) or typed for all: C, E, D / B, IO, LS, CP and the
  strength at C (+ and - alike or apart), factors on My and on the rotations (`table["set"]` / `par["set"]`:
  `hinge_limits.as_set`, `with_set`), and its table's inputs (`table["inputs"]` / `par["inputs"]`). Order: the assignment's
  ("auto": the program's again), the property's, the program's. P, NUD, V also of a linear static case or a linear sum of
  them ("case:NAME", `hinge_limits.case_force`). Assign > Frame > Hinges > Values: the curve on each frame picked
  (`hinge_limits.member_curve`: the one the analysis builds, tested against it) and what goes into its table row, the
  program's or typed for the frames picked - kept in `FrameHingeAssignment.inputs` (`hinge_limits.INPUTS`: P for all; V, rho,
  stirrups, condition of beams; NUD, VyE / VCol0E, rho_t, s / d, hoops, development of columns; K, Lb of steel; LC), never in
  the property; every reader takes the property through `hinge_limits.assigned`. Edit as User-defined there: a new property
  with that curve as typed points, My still the member's.
- Hinge windows (22 Dec 2026, Codex P2): larger than the screen, the content scrolls and the buttons stay in sight
  (`app/fit.py`: FitsScreen); a fiber hinge shows the fibers and the hinge length on an example member. Values: an input
  that leaves the curve as it was says "no change ... not what governs". Edit as User-defined and Convert keep the
  member's strengths, buckling and lateral-torsional buckling in them. Tests start with the program's own style and number
  format (`main.start_look`), whatever the machine's.
- FNA with frame hinges (23 Dec 2026; Analyze > Analysis Model for Nonlinear Hinges, `AnalysisOptions.hinges_in_fna`, files
  before schema 2.17 that have hinges: linear as before): the domain of the direct integration (hinges, fiber members, P-Delta as the case
  says), started from any load-controlled nonlinear case; basis: eigenvectors, static responses to a unit deformation of every
  hinge and link, to the load patterns and the ground inertia, all of it kept - vectors with (almost) no mass follow their load
  statically. Steps that do not converge are halved. Against direct integration without damping: within 1 % (tests). With
  Rayleigh damping the two differ: the static vectors have no damping, K0-proportional damping acts in yielded hinges there.
- Damping of direct integration with hinges: `hinge_damping` "tangent" (new models; K0 restrains a yielded hinge - an axial one
  hardly slipped with it), "" as each case (files before schema 2.17 that have hinges), K0, or F0 K0 + (1 - F0) KT.
- After E without a drop the last segment goes on at its slope, down to no force (single and interacting; before 23 Dec 2026:
  flat; Hinge Overwrites "never lose strength": flat). Files before schema 2.17 with such hinges say so when opened.
- Typed surfaces: `par["surf_symmetry"]` "double" / "circular" (36 corners) and `par["surf_sf"]` (P, M2, M3); curves:
  `par["symmetry"]` "double" / "circular" (the first angle's for all). 3D drawings: `app/plot3d.py` (painted, no OpenGL).
- Auto hinges of BRBs take the core's area alone (a plate too); C in compression beta omega QCE also when B is equal; Kinematic.
- What a standard gives (23 Dec 2026, owner; `hinge_dialogs.standard_types`): New Hinge Property lists under a standard only
  the types it has values for here; torsion, fiber and the rest are User Defined (before: a typed starting curve under the
  standard's name). P, V2, V3 under ASCE 41-17 / AISC 342-22: force controlled (ASCE 41-17 Table C7-1) at the lower-bound
  strength (`HingeProperty.lower_bound`: the specified f'c and fy, never Fye), all lost there, limits 1.0. Steel: AISC 342-22
  C2.3b.2, C3.3b (AISC 360 G2.1, E3 with K, D2). Concrete: P As fy in tension, Pn,max (0.80 / 0.85 Po) in compression; V of
  columns ASCE 41-17 Eq. 10-3 with k_nl 0.7 and the gravity N; of beams Vc + Vs with the ties' share of 10.3.4 (low ductility
  demand: with a plastic hinge at the same place Vc may be less - ACI 318 Chapter 18 - to be checked by hand).
- Force-controlled hinges have no loops: rigid until the strength whatever the hysteresis stored (23 Dec 2026; before, with
  Isotropic or Takeda they lost their force in the first step, with Pivot at half the strength; files before schema 2.16 with
  such hinges say so when opened). Broken is broken both ways and for good (`materials._FusePoint`, `CoupledHinge.broken`):
  static cases release the force in stages, time histories at once, with a limiting negative stiffness down that slope.
  Its state: A to B until strength is lost (before: >E, >CP and demand / capacity 1 from the first step on), then >E.
- Time histories report the worst state, performance level and demand / capacity of the record (23 Dec 2026; before, those at
  its end); the force and the deformation are the last ones, with the largest and smallest deformation beside them. Interacting ones: the surface x the capacity factor;
  Demand / capacity: the share of it with all components grown together; lost: every component.
- Surfaces "ASCE 41-17 Eq 9-7" (about each axis; straight between the axes at each P, Eq. 9-10 and 9-11 with m 1) and "By
  material" (concrete ACI 318 phi 1, steel AISC 342-22 C3-4, each member's own strengths).
- A fiber hinge from the member: a steel member's section too (24 x 24 cells, its Fye when given; 23 Dec 2026).  A hinge
  past E is >CP whatever its rotation.
- Four things told apart in every window, table and export (23 Dec 2026, Codex P1-02): **State** the point reached on the
  backbone curve; **Status** the performance level by IO, LS, CP; **D/C** the share of the yield surface or of the strength;
  **Strength** of a force-controlled hinge "Holds" / "Exceeded, carries" (over its capacity factor x strength, not told to
  lose it) / "Lost". A hinge over CP is never shown elastic, whatever its State. A case that did not reach what it was asked is
  "Stopped early" (run window, pushover, summary) with its kind: collapse (physical), no convergence (numerical) ...
  (`engine/nonlinear/monitor.KINDS`); Display > Nonlinear Case Summary (`results/nonlinear_summary.py`).
- Pushovers let a hinge's strength go where it drops, found to 1e-5 of its deformation whatever the steps (schema 2.19, 2.21; files before are told when opened). The first yield is found as well: Nonlinear Case Summary > First yield.
- Displacement control finds the load and the displacements together where the stiffness has no inverse along the push (a member at
  its tension / compression limit, a hinge that flows: `analysis._held_solve`, 24 Dec 2026; before, such a run stopped at the first
  step that began there). Members in line all at their limits share the movement as their elastic stiffness does, and it is
  told. Past the limit there is no answer under load control: stopped, with the member named.
- `Results.partial(case or combination)` and `Results.reached(case)`: a run that stopped before its end, and how far it came. Said
  in the model window, the summary, the exports' "partial" and - for a combination that holds one - the problems list. A case does
  not go on from one that stopped.
- Hinges at one place are one dot in the colour of the most severe, "x n" beside it; the pointer lists them all, a right click
  opens one in Hinge Results, and the row picked there is marked in the model window.
- Generated Hinges > Export: "Given" and "Reason" where the analysis takes another value than the one given; "Used" always.
- A fiber hinge is at most as long as the piece of the member it is on (`hinge_place.conflicts`, HINGE_LENGTH): the same answer in
  Assign, Check Model, Generated Hinges and the run.
- A push that goes on to its target with no load left on it is "Collapsed on the way" in the summary, and warned.
- Until schema 2.19 an interacting hinge beside a hinge of one component on the same element read the signs of other rows
  (`ElasticHingeFrame.csgn`): files before are told which members.
- Peaks of a time history are of every step and sub-step, with their time; beside each the largest of the steps kept, which is
  all a series exported can show (`nonlinear_summary.series`: ground, base force of structure and damping, energies, the
  highest joint). Structure + damping = minus the inertia force.
- FNA tells the forces its vectors leave out of balance, of the largest force (warned over 5 %): the mass share alone does not
  see a hinge without a vector of its own.
- Generated Hinges shows what the solver takes for each hinge: place, stiffness, strength, factors; for a fiber hinge its length,
  area and each material's curve, "tension none" where its concrete has none. Hinge Results > Export Fibers: each fiber's
  strain and stress at the case's end. Concrete's tension is its nonlinear curve's; without a curve it has none.
- `DisplayUnits.factor` is from the model's units to those shown; `si_factor` from SI. (Export Fibers divided by the unit's SI value
  as well: kN/m² 1000 times too small, 24 Dec 2026.) Tests of an export turn the display units on, as the main window does.
- The energies of a series are summed over every sub-step; the base force times the displacement of the saved steps differs from
  them by the sampling (0.04 % at 0.0025 s).
- The run window is amber, with where the strength ended beside Finish, when a push collapsed on the way.
- Command line: the first word that is no option is the file to open (`main.file_asked`). The threads started with the program end
  before it does (`main.shut_down`).
- Fibers pasted: 1,234 alone (a decimal comma or a thousand?) is asked about; rows not read are named with their number and why;
  over 200 rows are shown first; those already in the list are asked about; one paste is one Undo.
- A window opens as large and where it was left (while the program runs, `fit.ScreenGuard`).
- A circular surface is the typed M3 curve turned, then scaled by its factors: unlike factors on M2 and M3 give an ellipse.
- Typed curves are checked before the run: yield force over 0, deformations not going back, factors over 0 (`hinges.curve_problem`).
- Numbers in the hinge windows are shown with a point and read either way (0,25 and 0.25; 1,234.5); a pasted sheet with
  decimal commas is recognised by one number that can be nothing else (23 Dec 2026; before, commas were dropped).
- Every window opened by the program is kept on its screen (`fit.ScreenGuard`): larger, its content scrolls.
- Typed fibers (`HingeProperty.fibers`: coordinate 2, coordinate 3, area, material; from the member's axis): the materials'
  nonlinear curves, else as a fiber hinge from the member. `engine/nonlinear/fiber_fill.py` cuts any outline by a grid, each
  fiber its exact area at its centroid.
- The type can be changed in every hinge window (`edit_property`, `retyped`): by the same standard when it has that type, else
  User Defined with the curve and limits where the two share them. Typed P values and angles are set on leaving the field and
  on OK.
- Interacting hinges with typed curves (22 Dec 2026): Moment - Rotation or Moment - Curvature (x the hinge length); Use
  Yield Rotation, steel: Z Fye L / (6 E I) about each axis, between the axes as an ellipse (ours), the shape
  interpolated between the angles typed and scaled at the hinge's own angle; the strength follows the plastic work along
  the curve itself, whatever the step - a fall faster than the member unloads is passed in one step, and told; points BC, CD (not
  states); doubly symmetric: curves of 0 to 90 deg for all quadrants. M2-M3: the surface cut at a typed P, with each
  member's own values at its gravity P (before: at P = 0).
- Hinge Overwrites (Assign > Frame, 22 Dec 2026; `Frame.hinge_no_drop`, `hinge_negative_stiffness`): the backbone held
  up at what it reached, no drop after E (not fiber hinges); the limiting negative stiffness ratio: no
  loss steeper than that part of the element's 4 E I / L (E A / L ...), in every kind of case, interacting hinges too, at
  most 0.5 (blank: drops as defined in static cases - vertical ones released at a held displacement, falls the element can
  follow as typed -, 0.1 in time histories). The state shown is of the curve the case follows. A fiber
  hinge's length: typed, a part of the clear length, or by a rule. A property renamed in its window keeps its frames.
- Auto Hinges > Advanced (22 Dec 2026, owner: no less detail than ETABS's Auto Hinge Assignment Data;
  `app/auto_hinge_options.py`, `hinges_dpt1303.AutoOptions`; each opens on the program's value and is kept with the hinges,
  so the window shows it again): place (ends, distance from the face), C / B, after E, V of beams and P, V of columns from
  the program, a case or combination of the last run (its extremes) or typed; NUD with the lateral forces and VyE / VCol0E
  (41-17); (rho - rho') / rho bal, Av / (bw s), s / d; conforming or not; conditions iii, iv of Table 10-7 and i to iv of
  Table 10-8 (41-13), development or splicing of 41-17 Table 10-8 (never over the other rows); hysteresis and its
  parameters; a steel column beyond the table's axial limit left out, or force controlled at its strength. The row chosen is
  used as it is; what the program finds itself is said in the notes.
- Columns by Auto, a type for concrete and one for steel (first: P-M2-M3, parametric P-M2-M3): M2 and M3 apart; P-M2-M3 (concrete: ACI 318 surface, phi 1; steel: AISC 342-22 Eq. C3-4) and M2-M3 (the
  strengths at the chosen P, held) follow each axis' curve by the plastic rotation; P-M2, P-M3; parametric.
- A member's two interacting hinges are solved together (`elements._solve_together`): the closest point on both yield
  surfaces in the metric of member and hinges in series. Under displacement control such models start with Newton and a real
  line search (the correction halved until the unbalance falls). The convergence test is the same.
- An interacting hinge with each member's own rotations follows its curve by the largest plastic rotation reached; the
  others by plastic work as before (the axial force's work brings C and E forward there).
- Performance Check, Member column: steel AISC 342-22 C3-9 to C3-11 with m = 1. Shear of ASCE 41-17 concrete columns:
  Eq. 10-3 with alpha_Col and k_nl (1.0; 0.7 once yielded - its lowest); before 22 Dec 2026 DPT 1303-57's Eq. 7.3-1.
## Hinge properties, 25 Dec 2026 (Codex's Windows check of build 4fdcaf891edb)

- A concrete beam's row of ASCE 41-17 Table 10-7: V = Vgravity (QD + 0.25 QL + QS, Eq. 7-3) + (Mn+ + Mn-) / clear span, with the bars,
  the stirrups and the gravity shear of the hinge's own end. Before schema 2.24 a property left the gravity part out and took the
  bars of end I at both ends (Auto Hinges did neither); files of before that hold such hinges are told to be analysed again.
- One rule for what a property is for (`design/hinge_limits.property_material`, `property_use`, `members_of`). The grey values come
  from members of that material and use only - none: said, no number. A hinge on a member of the other material is a warning
  (Check Model, the run).
- `Results.completion(case)`: state, cause, share, reached and asked; every window, the status bar and the exports read it. A share
  that is not known is not made up, and one short of all is never "100 %".
- A hinge property's window keeps its size: room is kept for changed fields, for the parameters of the hysteresis models (Degrading's
  last ones scroll in their box) and for the rows of the other member. A changed field never asks for more room than it had.
- The row of DPT 1303-57 can be typed over (C, D, E, IO, LS, CP): typed is what differs from the row; the rest follows the row picked.
- A window put in a scroll area (`fit._wrap`) keeps its parts "shown on purpose": else the next setVisible(True) of one in sight
  showed it anew and a number being typed was written over.
- The peak of a pushover that loses strength may be over the exact one by what the frame gains over 2 x DROP_NEAR of the hinge's way
  to its drop (frame-4x3: 1e-6 of the peak); `tests/verification/test_drop_location_20261225.py` holds the exact answer.
  Accuracy asked (owner, 25 Dec 2026): the peak at any two numbers of steps within 1e-5 of itself (0.001 %). It is a criterion for
  judging runs, not a setting of the solver; the tests hold frame-4x3 to a closer 3e-6 between 1 and 100 steps.
## Windows and files, 25 Dec 2026 (Codex's Windows check of build 87613a70f162)

- A part of a window is given its window (a parent, or a layout that has one) before `setVisible` / `show`. Without one it is a window
  of its own for a moment: Windows gives it the keyboard, the number box being typed in writes its number out whole (0 -> 0.000) and
  refuses the rest. `tests/unit/test_shown_in_its_window_20261225.py` reads the source for it; `tests/unit/_as_windows.py` does in the
  tests what Windows does.
- null in a model file is "not given" where the program never holds none: the field's default (`restraints` null: a free joint, as the
  analysis always took it), told once on opening; a coordinate or a needed field that is null is refused. `Point` never keeps None for
  supports, springs or masses. `BadFileError` names the object; joints of members and shells have to be in the file.
- A model takes a document's place in `Document._taking_over`: whatever fails on the way, document, selection and windows are put back
  (`keep_with`), and the fault goes on to the caller. New, Open, Import, New Model and recovery points all go through it.
- The hinge windows keep their size with every surface, either kind of curve and both sides, with larger text too; what a choice can
  show has its room from the start (`InteractingHingeDialog._room`).
- A script of one's own that opens the program's windows ends with `main.shut_down(app, [...])`, as the program does. Left to the
  interpreter's end, PySide deletes the widgets in no set order (3741 of them in a short run of check_round.py), which on Windows
  ended the process with 0xC0000409 or abort now and then.
- ASCE 41-17 Table 10-7 (p. 150) uses f'cE and the V of the analysis; where V is over the beam's own shear strength it is condition ii.
  V of the property takes the larger Mn+ and the larger Mn- of the two ends together: never less than either way of swaying gives.
