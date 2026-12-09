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
| Concrete frame reinforcement (Design > Concrete Frame Design) | design data, not a section property. **Beams (2026-12-09): a beam's bars are a property of the beam, span by span - no beam rebar sets.** A span is the part of a beam line between two supports, a cantilever the part beyond the last; each frame of a span carries the bars of the whole span (`Frame.rebar`, `SpanRebar`), kept along the frame's own direction (start: the support at its I end; a frame drawn the other way carries it mirrored, `read_span` / `write_span` give it along the line), so copies, divides and replicates keep them. A span has three zones - start support, midspan, end support (a cantilever one, its whole length) - each a `BeamZone`; materials, cover, aggregate, corner bars, reaches, status (locked: given; unlocked: to be designed, kept aside) and tag are the span's. What each end is comes from the structure (`end_info`, the reason shown): the beam's end released for M3 (no spring) - pinned; the beam going on over the support into the next span or a cantilever (that end not released) - takes moment; built into a column or wall - takes moment; a restraint holding the rotation the line bends about - takes moment, else pinned; resting on a girder (a beam support) - pinned (its torsion not counted on); a cantilever's support always takes moment, its tip is free; the user may set moment / pinned (kept, the model's answer said). Top bars reach (`zone_layout`): end_zone x L (L/4) from a support at the end of the line or a pinned end, support_zone (L/3) x the longer span (at most L/2) where the beam goes on, max(L/3, the cantilever) at a cantilever's support, shared in proportion where they meet. Add/Edit Beam Rebar (as Assign: select, or pick then Enter / right-click): the spans of the selected concrete beams, along one beam line, one after the other (else told why: `pick_spans`); a tab per span with its two ends (changeable), tag and cards; over a support that takes moment the top bars of the two spans shown are one set (edited on one side, the other follows) and, on OK, the span beyond the selection takes them too (a box, on by default); the section of the beams shown and New Section... as in the column window; one undo step (a section change: a model change, the analysis run again). The closer stirrups at the supports have zones of their own, apart from the top bars' reach (`stirrup_zone`, `stirrup_layout`): 2h from the support's face by default (ACI 318-19 18.6.4.1; h the span's depth, the face from the support's width along the line), or L/4, L/5, L/3 from the support, or as far as the top bars reach (the beam rebar sets turned into spans keep this, as they were drawn); each card's stirrups are over its stirrup zone, drawn and dimensioned on a line of their own under the spans. The window (reworked 2026-12-09, `beam_rebar_dialog`, `beam_elevation`): a span drawn in pieces is one span - all its pieces selected, else told (`pick_spans`); what the spans shown share above (materials, cover, aggregate, status); a tab per span (made when first opened: the window opens quickly) with its section (+ New Section...), tag, its ends as the model gives them (shown, not set here: change the model's releases / restraints / supports), how far its top bars reach from each support (typical, L/4, 0.3L, L/3, L/5 or a length of your own from the support's centre line: `start_reach` / `end_reach`), where the midspan's extra bottom bars stop (L/8 by default, 0.15L, L/5, L/10, where the top bars stop, or a length: `bottom_cut`, `bottom_layout` - apart from the top bars), how far the closer stirrups go (`stirrup_zone`, or a length from the face), and a card per section numbered along the spans shown (1, 2, 3 | 4, 5, 6 ...); the 2 corner bars of each card's 1st layers always there, of any size (the count fixed: `lock_count`). Over a support that takes moment the top bars of the two sides are one set: edited on one side the other follows (a tab not opened too), and a span beyond the ones shown takes them on OK whenever they differ (told) - so the two sides never differ. The elevation (`build_drawing`, `SpanElevationView`): the spans shown and up to 2.5 m (45 % of a shorter one) of the ones beyond, cut with break lines, to one scale both ways as large as the height allows (scrolled sideways; an overview with a box when they do not fit; Fit all in the width); a column below and / or above as it is, a wall, a girder cut, a restraint, a column standing on the beam (a load: not a support - `_support_kinds` counts a column's upper end only); the grid lines crossing (`grid_crossings`); the span picked shaded (a click picks one); the corner bars through each span, the top bars over a support reaching their own length into each side, the midspan's bottom bars between their cut-offs, hooks into the far face (less the cover) at the end supports and at a cantilever's tip; the stirrups at their spacing over their own zones; numbered cuts; chains of the top bars, spans, bottom bars and stirrup zones. A column smaller above (ACI 318-19 10.7.4, `offset_notes`, drawn in the stack): a face set back less than 75 mm - the bars bent over at no more than 1 in 6 below the floor, ties within 150 mm of the bends (10.7.4.1, 10.7.6.4); 75 mm or more - the bars stop at the floor (hooked in) and separate dowels lap with those above (10.7.4.2); larger above - dowels. The project's rebar cover (later 2026-12-09): Design > Concrete Frame Design > View/Revise Preferences (`ConcreteFramePrefs`: beams to the stirrups, 30 mm by default; columns to the ties, 40 mm); a span's or column's bars follow it unless overridden in its Rebar window (`cover_own`; `follow_project_cover` when it changes); schema 2.9 - files before: a cover other than the default is the member's own (`mark_own_covers`). The elevation's overview (with the grid lines) only when the spans picked do not all fit in the view, else they are scrolled into view; a straight bar that stops in a span simply ends (no tick); the windows' wording kept short. Copy Beam Rebar to Other Beams: the selected beam's span (one, with bars) to the beams picked next - only those of the same section size (shape and dimensions); mirrored when the ends match that way; ends that differ and the spans skipped are told (`copy_to_spans`). Remove Rebar from Selection takes a beam's bars off its whole span. Check Model (`span_problems`): REBAR_SPAN_MISMATCH (a span's frames carry different bars or some none), REBAR_SUPPORT_MISMATCH (the top bars either side of a support that takes moment differ), REBAR_BOTTOM_INTO_SUPPORT (bottom bars at a support less than 1/3 of the midspan's into a pinned support, 1/4 into one that takes moment, ACI 318-19 9.7.3.8.1), REBAR_BARS_DONT_FIT, REBAR_SET_INCOMPLETE, REBAR_MARK_SIZE, REBAR_SET_NOT_CONCRETE / REBAR_NOT_BEAM / REBAR_NO_SPAN, REBAR_TAG_CONFLICT (one tag on spans of different details). Auto Tag Beams and Columns: the spans with the same details (one section size, the same ends, the same bars - either way round) share a tag (`auto_tag_spans`), locked tags kept. The Rebar Table has a row per span (span, ends, the three zones). Show Rebar in Windows: a beam's tag (or "rebar"), N.A without bars. Beam rebar sets of earlier versions are turned into the spans' bars when a file is opened (`convert_beam_sets`, told; no bar changed: a span's start / end take the set's section at that support, its midspan the set's midspan, a cantilever the set's section 4), and by Add/Edit Beam Rebar for one still in memory (undoable). Schema 2.8 (`Frame.rebar`). **Columns (2026-12-09): a column's bars are a property of the column - no column rebar sets.** Each column (one storey of a stack) carries its own bars and ties (`Frame.rebar`, `ColumnRebar`: the fields of a column set without a name). Add/Edit Column Rebar (as Assign): the selected concrete columns, one above the other in one stack (else told why: `pick_columns`); the whole stack drawn beside (the columns shown strong, the others with their tag or N.A; a click picks a tab); a tab per column with its section (changeable, New Section...), bars, ties - closer at the ends over a length, lo of ACI 318-19 18.7.5.1 (the larger of the section's larger side, 1/6 of the clear height - the length less the deepest beam at its top - and 450 mm) at a click and told when shorter -, tag, Same bars as the column below, and a note where the bar size changes at a floor (a lap of two sizes: the larger of ld of the larger bar and the lap of the smaller, ACI 318-19 25.5.1.4); a column without bars starts from the one below; one undo step. Copy Column Rebar to Other Columns: the same section size only (`copy_to_columns`); Remove Rebar from Selection takes them off. Check Model (`column_problems`): incomplete, undefined sizes, bars that do not fit, bars on a member that is not a concrete column; REBAR_TAG_CONFLICT. Auto Tag gives the columns with the same section size and bars one tag (`auto_tag_columns`). The column rebar sets of earlier versions become each column's bars on open (`convert_column_sets`, told) and by Add/Edit Column Rebar for ones still in memory (undoable). (The rebar set text below is the earlier way, kept to read older files: its windows, Assign and Renumber are off the menus.) rebar sets (code: marks; `model.design.beam_reinforcement`, `column_reinforcement`) assigned to frames (`Frame.reinforcement`). A rebar set is the bars of one place - a run of whole spans (and cantilevers) one after the other along one beam line, or a run of columns one above the other in one column stack; bars like another place's are copied, not shared (Assign ... Rebar Set > Bars of a new set; Bars like the set > Copy its bars here). Assign Beam / Column Rebar Set: a new set for each place (whole line / whole spans / picked beams; whole stack / picked columns), a set of the schedule (a further place gets a copy, the set keeps its own place; a run cut in two copies the set to the second part), or none. Locked: the bars given are the frames' bars (to be checked by the concrete design); unlocked or none: to be designed (the bars kept aside) - neither is a strength check: the concrete frame design is not available yet, said with the state in the windows, the table (Strength check: not run) and the export; Lock / Unlock All Rebar Sets, and those of the selection. The set's own name runs BS# / CS# as sets are made (`auto_name`); Renumber Rebar Sets renames those by place (story from the bottom, y, x), keeping the names the user gave. The tag (`label`: the name in the drawings and reports) is apart from the set's name and from the analysis and design: optional, typed (then locked) or given by Auto Tag Rebar Sets - one tag for the sets with the same details (section sizes and bars), from the smallest section up (then the least steel, then the place), optionally a run per floor with its number in front (2B1: levels numbered from the base), locked tags (`tag_locked`) kept and given to the same details; a tag shared by sets whose bars differ is told when the drawings and reports are made (`label_conflicts`), not by Check Model. A beam set has the sections of the typical beam details only (2026-12-08): 1 midspan of an end span or a simple beam (`mid`), 2 interior support (`interior`), 3 midspan of an interior span (`mid_int`), 4 a cantilever with its support (`cant_supp`, top bars reaching the greater of L/3 of the span and the cantilever's length), 5 end support (`end`) - those its beams have, never more, whatever their sizes (`set_zone_keys`); the bars are checked in every size. Files before schema 2.7 (`migrate_beam_sections`, on open, told): bars kept by size (`position|section`) - the sizes with the same bars stay one set, each size with other bars gets a set of its own with them; a `cantilever` section whose bars differ from its support's - the cantilever gets a set of its own with them as its section 4; no bar is changed (`mid_int` falls back to `mid`). A layer is groups of bars of any sizes (`BarLayer` count / size, extra / extra_size, `more`: 4-DB20 + 1-DB16 = 2 DB20 corners + 2 DB20 + 1 DB16), each group laid half at each side inward in turn, an odd one in the middle; its fit counts each size (`layer_fit`) with the clear gaps all the same - the drawing lays the bars the same way (`layer_xs`); written with the groups of a layer joined by + and the layers by / (4-DB20 + 1-DB16 / 2-DB16). The elevation draws every layer at its depth (the next a clear gap max(db, 25 mm) in - the gap the depth check uses, `layer_gap`; the bars of each span at its own set's cover) and the bars beside the corners as a line just inside the corner bars over their part, redrawn as the schedule is edited. The 2 top and 2 bottom corner bars are the set's (`corner_top`, `corner_bottom`), the same at every section: each 1st layer is the corners + bars between (older sets take the commonest 1st-layer size, the bar count kept: `apply_corners`; a section that differs is REBAR_CORNER_BARS). A beam set is of one depth: a span of another depth is another place (assigning gives it a set of its own; a set over depths is REBAR_SET_SHARED). Top and bottom bars take any number of layers (`top_more`, `bottom_more` beyond the 2nd), clear gaps between layers max(db, 25 mm) (ACI 318 25.2.2), at most the layers that fit the depth with the other side's (`max_layers`; beyond: REBAR_BARS_DONT_FIT). A set stays one place through edits of the model: frames copied, pasted or replicated with their set, or a set cut in two by a deleted span, get copies of the set (`keep_sets_apart` in `Document.edit`, told in the messages); a set that loses its place to another assignment is removed (told, undoable); a set no frame carries is noted (REBAR_SET_UNUSED, shown "(no place)" in the list). A renamed frame section keeps a set's sections of that size (`rename_section_in_sets`). Details compare by the bars however the groups are split (`signature`) and only in the sections a set's place has (`used_zone_keys`). In the schedule each section is a card with its fixed number 1-5 (the elevation's cut marks the same); "Same bars as section N" copies another section's bars (the two stay two sections). A position kept by size only falls back to the first size's bars (`zone_for`). The rebar sets windows never exceed the screen (the sections and the body scroll); the elevation writes every part's bars, a line for each layer when a part is narrow. Schema 2.7 (2.6: layers in groups, corner bars, tags; 2.7: sections 1-5 only, earlier ones moved as above). Rebar sets are for concrete members (a section of a Concrete material) only: Assign and the right-click menu leave other members as they are - before and after the spread along spans / lines / stacks (told); a set on another member is REBAR_SET_NOT_CONCRETE (and none takes it off). Design > Concrete Frame Design (2026-12-09): Add/Edit Beam Rebar / Add/Edit Column Rebar work as Assign - the members selected first, or picked after (Enter / right-click) - then the window opens on their bars: members with no set get a new one (Add); just one set's members open it (Edit); part of one set - asked: the set as a whole, or a set of their own from its bars (`add_rebar`, `_rebar_choice`); members of several sets, or some with none - a window lists every set with how many of its members are selected: edit the one chosen as a whole, or a set of their own for the selected (they leave their sets) from the bars of the set chosen or the usual starting bars, the set most of them carry the first guess (`RebarChoiceDialog`, `sets_in_selection`); Remove Rebar from Selection takes the set off the selected beams (whole spans) and columns - to be designed, a set left with no member deleted (`remove_rebar`); the right-click menu has both; Manage Beam / Column Rebar Sets look through and edit all; Assign, beam lines, Auto Tag, Renumber and Lock / Unlock are under More Rebar Set Commands. Add and Copy in the rebar sets windows work as Assign (2026-12-08): the edits so far are applied, the window closes, the beam spans (whole spans) / columns are picked in the model, Enter or right-click makes a new set on them (Copy: with the bars of the set shown) and opens the window on it (`new_rebar_set_for`); without a model window (a bare dialog) Add makes an unplaced set as before. The section of the members is shown and changed in the windows (2026-12-09): the beam window names the section of the set's beams (several: named, one may be given to all) and gives another to all of them; the column window names each storey's (picked in the stack) and gives that storey another; a change is applied on OK as a change of the model (the analysis is run again; `section_changes`, drawn at once); New Section... makes a frame section the project lacks from a form started from the one shown (named by its sizes), stores it at once (its own undo step, kept if the window is cancelled) and gives it (`new_section_like`). No section is chosen: each section card draws the section of the set's own beams at its position (the narrowest where they differ; `_position_sections`), the column window the picked storey's. A set lacking its rebar grade or bar sizes is REBAR_SET_INCOMPLETE (its members named) and a new one is left unlocked until complete (`missing_data`); one tag on sets with different bars is REBAR_TAG_CONFLICT, marked in the table and asked before an export (`label_conflicts`); a set made with the bars of another does not take its tag. Tags keep letters of any script with their marks (Thai too), digits and . _ - (`clean_tag`, the Tag field and Auto Tag alike; a prefix that would change is shown before Auto Tag runs); Auto Tag's base floor number 0 is 0. A circular column's steel (Auto Tag order) is its bars around. The section draws the stirrup's inner legs (legs - 2, at the top layer's inner bars or evenly) and says the legs; the elevation writes nL- when not 2. The layer limit counts the layers as they are and more of the smallest (`max_layers`). The table: the beam lines once per table; Excel keeps names and tags as text (only the member count a number). Bar sizes are read by Options > Number Format, the text typed kept when refused. An Assign whose set is not in the project (deleted since, or the form was of another project) assigns nothing (UNKNOWN_REBAR_SET); an Assign form of a project another replaced assigns nothing (PROJECT_CHANGED). A bar size renamed in Define > Reinforcing Bar Sizes is renamed in every set (`rename_rebar_size`); a size a set names that the project lacks is shown by its name, marked, and kept - never replaced by another size; diameters and areas are finite and > 0 (a decimal comma read). Show in Model (the rebar sets) selects the set's members: plan windows go to their story, elevation windows to the elevation holding them (on a grid line when one is there, turned to the other direction when needed; `ModelViewport.go_to_objects`), 3-D windows keep their view. Right-click on selected concrete beams / columns: Rebar Set - a new set for them (beams: whole spans), assign, edit, lock / unlock; Assign with nothing selected waits for the selection (Enter / right-click). A set at more than one place is REBAR_SET_SHARED. Files before schema 2.5: a tag given to several places is split into a set for each place (copies BS# / CS#, the old name as their tag). Column stacks are chains (`column_stacks`): at a joint a column joins the one going on from it within 10 degrees - at a fork only the clearly straightest, none when the branches are as straight; columns side by side are never one stack. Beam lines: straight chains of Beam frames (within 10 degrees) joined end to end; supports = columns, walls, restrained or vertically sprung joints (also through rigid links), the beam a line frames into at its end, a deeper beam crossing it; spans between supports, cantilevers beyond the last. Schedule sections 1-5 as above; support bars reach 0.25 L from an end support, L/3 of the longer adjacent span from an interior support and max(L/3 of the span, cantilever length) from a cantilever's support (changeable per set: L/5, L/4, 0.3 L, L/3). A beam line may take several sets, changing only at a support (a set changing inside a span is a Check Model warning, REBAR_TAG_IN_SPAN). Only the sections a set's beams have are asked (all five while it is not assigned; the others are kept). The elevation is drawn to scale, the same in both directions (each span at its own depth with the tops level, column widths along the line, bars with hooks at the end supports, stirrups along each span from 50 mm off a support's real face along the line - a wall's thickness or a girder's width over the sine of their angle - to 50 mm off the other, each step the spacing of the part it starts in so no gap exceeds it at a junction, the last one 50 mm off the face, a scale bar); the spans with another set are drawn faded with its name; a long line keeps at least 55 px per metre and scrolls sideways unless Fit whole line. The bars are checked to fit in every section size the set's frames have (REBAR_BARS_DONT_FIT); a set on several sizes (REBAR_TAG_SIZES) or on spans whose longest is over 1.5 times the shortest (REBAR_TAG_SPANS) is noted (info). The beam schedule offers no section used only by columns (and the reverse). The schedules are filled with choices only (bar count and size from the project's sizes, lengths in boxes with their unit and range) and draw each section and the beam line; a layer of bars that does not fit is flagged under its section, the rule named: a beam layer max(25 mm, db, 4/3 dagg) (ACI 318-19 25.2.1), column bars max(40 mm, 1.5 db, 4/3 dagg) (25.2.3), a circular column by the straight gap between neighbouring bars (the chord); dagg the set's Max aggregate (`aggregate`, 0 = 20 mm assumed) (`clear_need`, `clear_rule`); tie legs beyond the bars they hold are told in the window and by Check Model. A length kept in a set is kept to the last digit when its window is opened and OK'd (`LengthBox`: the decimals it needs, a value outside the usual range kept and marked), whatever the units shown. The column rebar sets window draws the whole column stack from its base to its top (2026-12-08; `ColumnStackView`): each storey at its own width, its set (tag), bars, ties (closer at the ends) and the bars running on through the floor above; a storey picked can take another column size (a change of the model on OK - the analysis is run again), bars of its own (a new set from the bars shown), the set of the storey below / above, or none; a run cut in two keeps a set for each part (`keep_sets_apart`); a storey of another set picked shows that set. Development and lap lengths of a set's longitudinal bars (not its stirrups / ties) are shown as a guide, not a check (`development`, `set_lengths`, `lengths_text`): ACI 318-19 25.4.2.3 simplified when the clear cover and clear gap are at least db (the minimum stirrups taken as met, said), else 25.4.2.4 with Ktr = 0 (the reason said); top bars x 1.3; ld at least 300 mm; class B lap = max(1.3 ld as computed, 300 mm) (25.5.2.1); no tension lap for bars larger than No. 36 (25.5.1.1: said, ld still given); for each concrete of the set's members, the controlling one (longest) named - the same whatever the sections are called; the conditions go into the table and its export. Rebar Sets Table: every set with its tag, status, strength check, place, sizes, beam sections 1-5 / column bars (layout on each face, tie legs, spacings and end zone, cover, grades, unit) and the development / lap lengths with their conditions (the beam lines worked out once for the table); Export to .xlsx (openpyxl) or .csv (`rebar_set_rows`, `export_rebar_table`); double-click opens the set. Show Rebar Sets in Windows (Display Options > Labels > Rebar sets): each concrete beam / column has its set (tag) written at a third of its length, locked blue, unlocked orange with [u], one with no set N.A in grey (2026-12-09; `build_rebar_set_labels`); members of another material none. The check / design of the sections is not implemented yet | `model/reinforcement.py`, `model/beam_lines.py`, `app/reinforcement_dialogs.py` | beam schedule practice of the drawings |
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
