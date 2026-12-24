"""Pure-VTK scene builders (no Qt) for the desktop viewport.

Everything here takes a :class:`~structstudio.model.Model` (and optionally
results) and returns VTK actors, so it can be rendered off-screen in tests.
Coordinates are the model's own length units.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from . import vtk_lite as vtk
from vtkmodules.util import numpy_support

from ..mesh import openings as opn
from ..mesh import polygon2d as pg
from ..model import Model, ModelError

# Active display colours (RGB 0..1).  Filled from the active theme
# (structstudio.app.theme.apply); the dark theme is the default.
from .theme import DEFAULTS as _THEME_DEFAULTS  # noqa: E402

COLORS = dict(_THEME_DEFAULTS["light"])
# colour objects by "object" type, "section" or "material"
DISPLAY = {"color_by": "object", "theme": "light", "opacity": {}}

# selection highlight: dashed lines so the highlight colour is never mistaken for an
# object's own colour (the colour itself is set with Options > Graphics Colors).
# The OpenGL2 backend ignores line stipple, so the dashes are real geometry: every
# highlighted segment is cut into dashes of DASH_FRACTION x the model extent.
# line weights (pixels) and symbol sizes of the model window, set with Options >
# Graphics Sizes (theme.SIZE_ITEMS): heavy members over light area edges, the CAD
# hierarchy of ETABS / CYPE 3D (columns heaviest, null lines thin)
from .theme import SIZE_DEFAULTS as _SIZE_DEFAULTS  # noqa: E402
_FRAME_WIDTH_KEY = {"Beam": "frame_width", "Brace": "frame_width", "Column": "column_width", "Null": "null_width", "Rigid": "rigid_width"}


def gsize(key: str) -> float:
    """Active graphics size (line width in px, text size in pt or a symbol scale)."""
    return float(DISPLAY.get("sizes", {}).get(key, _SIZE_DEFAULTS[key]))


def gopacity(key: str) -> float:
    """Active opacity (0..1) of an item of theme.OPACITY_ITEMS."""
    from .theme import OPACITY_DEFAULTS
    return float(DISPLAY.get("opacity", {}).get(key, OPACITY_DEFAULTS[key]))


def goption(key: str) -> bool:
    """Active on / off drawing option of theme.OPTION_ITEMS."""
    from .theme import OPTION_DEFAULTS
    return bool(DISPLAY.get("options", {}).get(key, OPTION_DEFAULTS[key]))


def gchoice(key: str) -> str:
    """Active pick-one drawing setting of theme.CHOICE_ITEMS."""
    from .theme import CHOICE_DEFAULTS
    return str(DISPLAY.get("choices", {}).get(key, CHOICE_DEFAULTS[key]))


def _text_pt(offset: int = 0) -> int:
    """Font size of object labels / grid text: the user's size + ``offset`` pt."""
    return max(6, int(round(gsize("label_text"))) + offset)

# lines and points drawn exactly on a filled area (beam on a slab edge, area edges)
# are pulled in front of the fill instead of z-fighting with it
vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
try:
    vtk.vtkMapper.SetResolveCoincidentTopologyLineOffsetParameters(0.0, -4.0)
    vtk.vtkMapper.SetResolveCoincidentTopologyPolygonOffsetParameters(1.0, 1.0)
except AttributeError:  # older VTK
    pass

DASH_FRACTION = 0.03
DASH_GAP = 0.6  # gap as a fraction of the dash length


def dashed_segments(coords: np.ndarray, dash: float) -> Tuple[np.ndarray, vtk.vtkCellArray]:
    """Cut the line segments coords[2k] -> coords[2k+1] into dashes (vtk cells)."""
    out = []
    lines = vtk.vtkCellArray()
    period = dash * (1.0 + DASH_GAP)
    for k in range(len(coords) // 2):
        a, b = np.asarray(coords[2 * k], float), np.asarray(coords[2 * k + 1], float)
        L = float(np.linalg.norm(b - a))
        if L <= 0:
            continue
        n = max(1, int(L / period))
        # centre the pattern: whole dashes, the end stubs symmetrical
        start = 0.5 * (L - n * period) + 0.5 * dash * DASH_GAP
        for i in range(n):
            s0 = max(0.0, start + i * period)
            s1 = min(L, s0 + dash)
            if s1 <= s0:
                continue
            lines.InsertNextCell(2)
            lines.InsertCellPoint(len(out))
            out.append(a + (b - a) * s0 / L)
            lines.InsertCellPoint(len(out))
            out.append(a + (b - a) * s1 / L)
        if n == 1 and L < dash:  # very short segment: draw it whole
            lines.InsertNextCell(2)
            lines.InsertCellPoint(len(out))
            out.append(a)
            lines.InsertCellPoint(len(out))
            out.append(b)
    return (np.array(out) if out else np.zeros((0, 3))), lines


# screen dashes: DASH_PX on, GAP_PX off, the same on the screen whatever the zoom and
# the length of the line (a repeating texture along each segment; the window scales
# it to its pixel size before every frame - see ModelViewport._screen_dashes)
DASH_PX = 9
GAP_PX = 5
SCREEN_DASH = "screen_dash"


def _dash_texture() -> vtk.vtkTexture:
    from vtkmodules.util import numpy_support as ns
    img = vtk.vtkImageData()
    img.SetDimensions(DASH_PX + GAP_PX, 1, 1)
    img.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 4)
    a = ns.vtk_to_numpy(img.GetPointData().GetScalars())
    a[:] = 255
    a[DASH_PX:, 3] = 0  # the gap: transparent
    tex = vtk.vtkTexture()
    tex.SetInputData(img)
    tex.InterpolateOff()
    tex.RepeatOn()
    tex.SetObjectName(SCREEN_DASH)
    tex.SetTransform(vtk.vtkTransform())
    return tex


def set_dash_scale(tex: vtk.vtkTexture, world_per_px: float):
    """Make one texture period (DASH_PX + GAP_PX pixels) that many world units."""
    period = max(world_per_px, 1e-12) * (DASH_PX + GAP_PX)
    tr = tex.GetTransform() or vtk.vtkTransform()
    tr.Identity()
    tr.Scale(1.0 / period, 1.0, 1.0)
    tex.SetTransform(tr)


def _dashed_lines_actor(model: Model, coords, color, width: float) -> vtk.vtkActor:
    """Dashed lines (selection, openings, reference lines): one line per segment with
    its length along it as the texture coordinate - the dashes stay as dense on the
    screen however long the line is or however far it is zoomed."""
    from vtkmodules.util import numpy_support as ns
    C = np.asarray(coords, float).reshape(-1, 3)
    n = len(C) // 2
    poly = vtk.vtkPolyData()
    if n == 0:
        return _actor_from_polydata(poly, color, width, lighting=False)
    C = C[:2 * n]
    L = np.linalg.norm(C[1::2] - C[0::2], axis=1)
    tc = np.zeros((2 * n, 2))
    tc[1::2, 0] = L
    poly.SetPoints(_points(C))
    poly.SetLines(_cells(np.arange(0, 2 * n + 1, 2), np.arange(2 * n)))
    poly.GetPointData().SetTCoords(ns.numpy_to_vtk(tc, deep=True))
    act = _actor_from_polydata(poly, color, width, lighting=False)
    tex = _dash_texture()
    set_dash_scale(tex, max(model_extent(model), 1.0) / 800.0)  # until the window sets its own
    act.SetTexture(tex)
    return act


def _group_color(model: Model, obj, kind: str, default_key: str):
    """(group key, colour) of a frame / area under the active colour-by option."""
    from .theme import object_color

    by = DISPLAY.get("color_by", "object")
    if by == "object":
        if kind == "frame" and default_key in ("beam", "column", "brace") and "steel" in COLORS:
            sec = model.frame_sections.get(obj.section or "")
            mat = model.materials.get(sec.material) if sec is not None else None
            if mat is not None and str(getattr(mat, "type", "")).lower().startswith("steel"):
                return "steel", COLORS["steel"]  # structural steel: green, concrete keeps its colours
        return default_key, COLORS[default_key]
    table = model.frame_sections if kind == "frame" else model.shell_sections
    sec = table.get(obj.section or "")
    if sec is None:
        return default_key, COLORS[default_key]
    if by == "material":
        mat = model.materials.get(sec.material)
        idx = list(model.materials).index(sec.material) if mat is not None else None
        return "mat:" + sec.material, object_color(sec.material, getattr(mat, "color", None), DISPLAY.get("theme"), idx)
    # frame and shell sections share one hue sequence so a slab never matches a beam
    idx = list(table).index(sec.name) + (len(model.frame_sections) if kind != "frame" else 0)
    return "sec:" + sec.name, object_color(sec.name, sec.color, DISPLAY.get("theme"), idx)


def _actor_from_polydata(poly: vtk.vtkPolyData, color, line_width: float = 1.0, opacity: float = 1.0,
                         lighting: bool = True) -> vtk.vtkActor:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetLineWidth(line_width)
    actor.GetProperty().SetOpacity(opacity)
    if not lighting:
        actor.GetProperty().LightingOff()
    else:  # lit solids (floors, supports, extruded members): no muddy dark sides in either mode
        actor.GetProperty().SetAmbient(0.35)
        actor.GetProperty().SetDiffuse(0.75)
    return actor


def _points(coords: np.ndarray) -> vtk.vtkPoints:
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(coords, dtype=float), deep=True))
    return pts


@dataclass
class SceneActors:
    actors: Dict[str, vtk.vtkProp] = field(default_factory=dict)
    frame_ids: List[str] = field(default_factory=list)  # cell index -> frame name (for picking)
    area_ids: List[str] = field(default_factory=list)
    point_ids: List[str] = field(default_factory=list)

    def all(self) -> List[vtk.vtkProp]:
        return list(self.actors.values())


# ----------------------------------------------------------------------------
# Undeformed model
# ----------------------------------------------------------------------------
def _visible(obj, story: Optional[str]) -> bool:
    return story is None or obj.story == story


def opening_cross(P) -> list:
    """The two diagonals (4 end points) of an opening: corner to opposite corner for a
    quadrilateral, else the diagonals of its bounding rectangle in its plane."""
    P = np.asarray(P, float)
    if len(P) == 4:
        return [P[0], P[2], P[1], P[3]]
    from ..mesh import polygon2d as pg
    try:
        fr = pg.plane_frame(P)
    except ValueError:
        return []
    Q = pg.to_2d(P, fr)
    (u0, v0), (u1, v1) = Q.min(0), Q.max(0)
    C = pg.to_3d([(u0, v0), (u1, v1), (u1, v0), (u0, v1)], fr)
    return [C[0], C[1], C[2], C[3]]


def inset_polygon(P: np.ndarray, model: Model) -> np.ndarray:
    """``P`` moved inward in its plane by a small distance (each edge parallel to
    itself): the dashed highlight of a selected floor / wall then sits inside the
    area, clear of the beams along its edges.  The distance is a few % of the
    area's smaller span, at most ~3 % of a typical member length."""
    from ..mesh import polygon2d as pg
    try:
        fr = pg.plane_frame(P)
    except ValueError:
        return P
    Q = pg.to_2d(P, fr)
    if pg.signed_area(Q) < 0:
        Q, P, flip = Q[::-1], P[::-1], True
    else:
        flip = False
    span = float(min(np.ptp(Q[:, 0]), np.ptp(Q[:, 1])))
    if span <= 0:
        return P
    d = 0.24 * span  # well inside: clear of the beams along the edges, even with many selected
    typ = typical_member_length(model)
    if typ > 0:
        d = min(d, 0.21 * typ)
    n = len(Q)
    out = []
    for i in range(n):
        a0, a1 = Q[i - 1], Q[i]
        b0, b1 = Q[i], Q[(i + 1) % n]
        ea, eb = a1 - a0, b1 - b0
        if np.linalg.norm(ea) < 1e-12 or np.linalg.norm(eb) < 1e-12:
            out.append(Q[i])
            continue
        na = np.array([-ea[1], ea[0]]) / np.linalg.norm(ea)  # inward (CCW polygon: left)
        nb = np.array([-eb[1], eb[0]]) / np.linalg.norm(eb)
        p, q = a0 + na * d, b0 + nb * d
        den = ea[0] * eb[1] - ea[1] * eb[0]
        if abs(den) < 1e-12:
            out.append(Q[i] + na * d)
            continue
        t = ((q - p)[0] * eb[1] - (q - p)[1] * eb[0]) / den
        c = p + ea * t
        if np.linalg.norm(c - Q[i]) > 4 * d:  # a sharp corner: do not spike out
            c = Q[i] + (na + nb) * 0.5 * d
        out.append(c)
    R = pg.to_3d(np.array(out), fr)
    return R[::-1] if flip else R


def wall_footprint(model: Model, area) -> Optional[List[Tuple[float, float]]]:
    """Plan footprint of a wall: the rectangle (4 corners x, y) of its horizontal
    extent and its section thickness, centred on the wall plane.  None for a wall
    that is not vertical or has no thickness."""
    sec = model.shell_sections.get(area.section or "")
    t = float(sec.thickness) if sec is not None and sec.thickness else 0.0
    if t <= 0 or len(area.points) < 3:
        return None
    P = np.array([model.points[p].xyz for p in area.points], float)
    xy = P[:, :2]
    c = xy.mean(axis=0)
    # direction of the wall in plan: the longest horizontal spread of its corners
    d = xy - c
    _u, _s, vt = np.linalg.svd(d, full_matrices=False)
    u = vt[0]
    if not np.isfinite(u).all() or np.linalg.norm(u) < 1e-12:
        return None
    s = d @ u
    if float(s.max() - s.min()) <= 1e-9 or float(np.abs(d @ np.array([-u[1], u[0]])).max()) > max(t, 1e-6) * 2:
        return None  # a point in plan, or not a vertical wall
    n = np.array([-u[1], u[0]]) * (0.5 * t)
    a, b = c + u * s.min(), c + u * s.max()
    return [tuple(a - n), tuple(b - n), tuple(b + n), tuple(a + n)]


def tower_sets(model: Model, tower: str):
    """(frames, areas, points) of one tower: the objects on its stories (and the joints
    they use - a tower's columns on a podium show their podium joints)."""
    frames = {n for n in model.frames if model.tower_of_object("frame", n) == tower}
    areas = {n for n in model.areas if model.tower_of_object("area", n) == tower}
    points = set()
    for n in frames:
        f = model.frames[n]
        points |= {f.point_i, f.point_j}
    for n in areas:
        points |= set(model.areas[n].points)
    used = {q for f in model.frames.values() for q in (f.point_i, f.point_j)}
    used |= {q for a in model.areas.values() for q in a.points}
    for n, p in model.points.items():
        if n not in used and model.tower_of_point(n) == tower:
            points.add(n)  # free joints of the tower
    return frames, areas, points


def plan_stories(model: Model, story: Optional[str], same_level: bool = True) -> set:
    """The stories a plan of ``story`` shows: it, and with several towers (``same_level``)
    the other towers' stories at its elevation - a podium and the towers on it are
    worked on as one floor."""
    if story is None:
        return set()
    return set(model.same_level_stories(story)) if same_level else {story}


def visible_sets(model: Model, story: Optional[str] = None, plane: Optional[Tuple[str, float]] = None,
                 tol: Optional[float] = None, tower: Optional[str] = None, same_level: bool = True):
    """Objects shown by a filtered window: ``story`` (plan view of one story)
    or ``plane`` = ("x"|"y", ordinate) (elevation on a grid line); ``tower`` (several
    towers): only that tower's objects.
    Returns (frames, areas, points) name sets, or None when unfiltered."""
    if tower is not None and model.multi_tower and story is None:
        tf, ta, tp = tower_sets(model, tower)
        base = visible_sets(model, None, plane, tol)
        if base is None:
            return tf, ta, tp
        return base[0] & tf, base[1] & ta, base[2] & tp
    if story is None and plane is None:
        return None
    pts = model.points
    if plane is not None:
        axis, value = plane
        k = {"x": 0, "y": 1, "z": 2}[axis]
        if tol is None:
            from .tools import plane_band
            tol = plane_band(model)  # the same band the snaps use (D05)
        on = {n for n, p in pts.items() if abs(p.xyz[k] - value) <= tol}
        frames = {f.name for f in model.frames.values() if f.point_i in on and f.point_j in on}
        areas = {a.name for a in model.areas.values() if all(p in on for p in a.points)}
        if axis == "z":  # a free plan (SAP2000 X-Y plane at any Z): columns crossing the plane too
            for f in model.frames.values():
                za, zb = pts[f.point_i].z, pts[f.point_j].z
                if min(za, zb) < value - tol < max(za, zb) or (f.point_j in on and za < value - tol) \
                        or (f.point_i in on and zb < value - tol):
                    frames.add(f.name)
        return frames, areas, on
    ss = plan_stories(model, story, same_level)
    frames = {f.name for f in model.frames.values() if f.story in ss}
    areas = {a.name for a in model.areas.values() if a.story in ss}
    points = {p.name for p in pts.values() if p.story in ss}
    for f in model.frames.values():
        if f.name in frames:
            points |= {f.point_i, f.point_j} if model.frames[f.name].type != "Column" else {
                f.point_j if pts[f.point_j].z >= pts[f.point_i].z else f.point_i}
    return frames, areas, points


def make_visibility(model: Model, story: Optional[str] = None, plane: Optional[Tuple[str, float]] = None,
                    tower: Optional[str] = None, same_level: bool = True):
    """Predicate obj -> bool (frames and areas) for the objects a window shows."""
    vis = visible_sets(model, story, plane, tower=tower, same_level=same_level)
    if vis is None:
        return lambda obj: True
    frames, areas, _ = vis
    return lambda obj: obj.name in (frames if hasattr(obj, "point_i") else areas)


def build_elevation_grid(model: Model, plane: Tuple[str, float]) -> List[vtk.vtkProp]:
    """Elevation grid: vertical grid lines in the plane and story level lines, with labels."""
    axis, value = plane
    k = 0 if axis == "x" else 1          # coordinate that is constant in the plane
    along = "Y" if axis == "x" else "X"   # grid lines crossing the plane
    from ..model.grids import global_ordinate
    crossing = [(g, global_ordinate(model, g)) for g in model.grid_lines if g.direction == along]
    crossing = [(g, v) for g, v in crossing if v is not None]  # (systems along the axes)
    ords = sorted({v for _, v in crossing})
    stories = model.stories_bottom_up()
    if not stories:
        return []
    z0, z1 = stories[0].elevation, stories[-1].elevation
    if not ords:
        return []
    o0, o1 = ords[0], ords[-1]
    ext = max(o1 - o0, z1 - z0, 1.0) * 0.06

    def P(o, z):
        return (value, o, z) if axis == "x" else (o, value, z)

    coords, lines = [], vtk.vtkCellArray()

    def seg(a, b):
        n = len(coords)
        coords.extend([a, b])
        lines.InsertNextCell(2)
        lines.InsertCellPoint(n)
        lines.InsertCellPoint(n + 1)

    for o in ords:
        seg(P(o, z0 - ext), P(o, z1 + ext))
    for st in stories:
        seg(P(o0 - ext, st.elevation), P(o1 + ext, st.elevation))
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(np.array(coords, float)))
    poly.SetLines(lines)
    grid = _actor_from_polydata(poly, COLORS["grid"], gsize("grid_width"), opacity=gopacity("grid_lines"),
                                lighting=False)
    pts = vtk.vtkPoints()
    texts = vtk.vtkStringArray()
    texts.SetName("labels")
    r = _bubble_radius(model)
    off = r * (1.0 + 0.6 * gsize("bubble_gap"))
    items = [(P(v, z1 + ext + off), g.name, P(v, z1 + ext)) for g, v in crossing]
    e1 = (0, 1, 0) if axis == "x" else (1, 0, 0)
    bubbles = bubble_actor(items, e1, (0, 0, 1), r, COLORS["grid_text"])
    for st in stories:
        pts.InsertNextPoint(*P(o0 - 2.5 * ext, st.elevation))
        texts.InsertNextValue(st.name)
    out = [grid, _text_labels(pts, texts, COLORS["grid_text"], _text_pt(2))]
    if bubbles is not None:
        out.append(bubbles)
    return out


MODEL_LAYERS = ("base", "selection", "labels")
SELECTION_KEYS_END = ("_sel", "_sel_lines", "_sel_tubes")


def model_layer_of(key: str) -> str:
    """The layer an actor key of :func:`build_model_actors` belongs to."""
    if key.endswith(SELECTION_KEYS_END) or key in ("joints", "areas_sel", "points_sel"):
        return "selection"
    # (2026-12-11: "rebar_none" too - the N.A labels stayed when Show Rebar Labels was turned off)
    if key in ("labels", "joint_labels", "area_labels", "rebar_locked", "rebar_unlocked", "rebar_none"):
        return "labels"
    return "base"


def build_model_actors(model: Model, show_labels: bool = False, extruded: bool = False,
                       selection: Optional[set] = None, story: Optional[str] = None,
                       selected_areas: Optional[set] = None, selected_points: Optional[set] = None,
                       plane: Optional[Tuple[str, float]] = None, options=None,
                       hidden: Optional[Tuple[set, set, set]] = None,
                       layers: Sequence[str] = MODEL_LAYERS, tower: Optional[str] = None,
                       same_level: bool = True, clip=None) -> SceneActors:
    """Actors for the model.  ``story`` limits the display to one story (plan
    view), ``plane`` to one elevation; ``selection``/``selected_areas``/
    ``selected_points`` are highlighted.  ``options`` (:class:`~.display.DisplayOptions`)
    decides what is shown; without it ``show_labels`` / ``extruded`` apply.

    ``layers`` picks the parts to build: "base" (objects, supports, grids ... -
    independent of the selection), "selection" (the highlights and the joint
    marks, which leave out the selected joints) and "labels" (text).  A window
    rebuilds only the layer a change touches.

    ``clip`` (a 3-D window with a 3D Cut: :class:`~.view_limits.CutClip`): the labels of the
    members across the cut stand at the middle of the part that is seen."""
    from .display import DisplayOptions

    base_on, sel_on, labels_on = "base" in layers, "selection" in layers, "labels" in layers
    opts = options if options is not None else DisplayOptions(frame_labels=show_labels, extrude=extruded)
    extruded = opts.extrude
    out = SceneActors()
    selection = selection or set()
    selected_areas = selected_areas or set()
    selected_points = selected_points or set()
    pts = model.points
    vis = visible_sets(model, story, plane, tower=tower, same_level=same_level)
    plan_ss = plan_stories(model, story, same_level)
    if hidden is not None and any(hidden):  # View > Make Selected Objects Invisible / Show Selected Only
        base = vis or (set(model.frames), set(model.areas), set(model.points))
        hf, ha, hp = hidden
        frames = set(base[0]) - set(hf)
        areas = set(base[1]) - set(ha)
        vis = (frames, areas, set(base[2]) - set(hp))
    vis_f = vis[0] if vis else None
    vis_a = vis[1] if vis else None
    vis_p = vis[2] if vis else None
    # the colour group of an object follows its section (and the colour-by option, the
    # same for the whole build): worked out once per section, not once per object
    color_memo: Dict[tuple, tuple] = {}

    def group_color(obj, kind: str, default_key: str):
        k = (kind, obj.section, default_key)
        got = color_memo.get(k)
        if got is None:
            got = color_memo[k] = _group_color(model, obj, kind, default_key)
        return got
    # ---- frames (lines, coloured by type / section / material) --------------
    for ftype, color_key in (("Beam", "beam"), ("Column", "column"), ("Brace", "brace"), ("Null", "null_line"), ("Rigid", "rigid_link")):
        groups: Dict[str, Tuple[tuple, List[str]]] = {}
        if not opts.shows_frame_type(ftype):
            continue
        for f in model.frames.values():
            if f.type == ftype and (vis_f is None or f.name in vis_f):
                gkey, color = group_color(f, "frame", color_key) if ftype not in ("Null", "Rigid") else (color_key, COLORS[color_key])
                groups.setdefault(gkey, (color, []))[1].append(f.name)
        for gkey, (color, names) in groups.items():
            key = f"frames_{ftype}" if gkey == color_key else f"frames_{ftype}_{gkey}"
            out.frame_ids += names
            sel = [n for n in names if n in selection] if sel_on else []
            if extruded and ftype not in ("Null", "Rigid"):
                # real cross-sections (ETABS "Extrude"); selected members as solids in the selection colour
                from .extrude import frame_solids
                if sel:
                    ssolid, smissing = frame_solids(model, sel)
                    if ssolid is not None:
                        # translucent solid in the highlight colour over the member (drawn in
                        # front of the coincident faces) plus a dashed centre line
                        sa = _actor_from_polydata(ssolid, COLORS["selection"], opacity=0.55)
                        sa.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -2.0)
                        out.actors[key + "_sel"] = sa
                    if smissing:
                        out.actors[key + "_sel_tubes"] = _tube_actor(model, smissing, COLORS["selection"])
                    out.actors[key + "_sel_lines"] = _frame_lines_actor(model, sel, COLORS["selection"], 3.0, dashed=True)
                if not base_on:
                    continue
                solid, missing = frame_solids(model, names)
                if solid is not None:
                    out.actors[key] = _actor_from_polydata(solid, color)
                    out.actors[key]._cut_solid = True  # (the view limits fill its cut faces)
                if solid is not None and opts.edges:
                    fe = vtk.vtkFeatureEdges()
                    fe.SetInputData(solid)
                    fe.BoundaryEdgesOff()
                    fe.FeatureEdgesOn()
                    fe.SetFeatureAngle(40.0)
                    fe.ManifoldEdgesOff()
                    fe.NonManifoldEdgesOff()
                    fe.Update()
                    out.actors[key + "_edges"] = _actor_from_polydata(fe.GetOutput(), COLORS["area_edge"], 1.0,
                                                                      lighting=False)
                if missing:
                    out.actors[key + "_tubes"] = _tube_actor(model, missing, color)
                continue
            width = gsize(_FRAME_WIDTH_KEY.get(ftype, "frame_width"))
            if not base_on:
                if sel:
                    out.actors[key + "_sel"] = _frame_lines_actor(model, sel, COLORS["selection"], width + 2.5,
                                                                  dashed=True)
                continue
            coords = []
            lines = vtk.vtkCellArray()
            for k, n in enumerate(names):
                f = model.frames[n]
                a, b = pts[f.point_i], pts[f.point_j]
                coords.append(a.xyz)
                coords.append(b.xyz)
                lines.InsertNextCell(2)
                lines.InsertCellPoint(2 * k)
                lines.InsertCellPoint(2 * k + 1)
            poly = vtk.vtkPolyData()
            poly.SetPoints(_points(np.array(coords)))
            poly.SetLines(lines)
            out.actors[key] = _actor_from_polydata(
                poly, color, line_width=width, lighting=False,
                opacity=gopacity("column_lines") if ftype == "Column" else 1.0)
            # selected frames highlighted
            if sel:
                out.actors[key + "_sel"] = _frame_lines_actor(model, sel, COLORS["selection"], width + 2.5,
                                                              dashed=True)
    # ---- areas (polygons) ------------------------------------------------------
    openings = None
    tol = max(float(model.options.merge_tolerance or 1e-3), 1e-6)
    for atype, color_key, opacity in (("Floor", "floor", gopacity("floor_fill")), ("Wall", "wall", gopacity("wall_fill")),
                                      ("Ramp", "floor", gopacity("floor_fill")),
                                      ("Opening", "opening", 0.15), ("Null", "opening", 0.15)):
        groups: Dict[str, Tuple[tuple, list]] = {}
        if not base_on or not opts.shows_area_type(atype):
            continue
        for a in model.areas.values():
            if a.type == atype and (vis_a is None or a.name in vis_a):
                gkey, color = (group_color(a, "area", color_key) if color_key != "opening"
                               else (color_key, COLORS[color_key]))
                groups.setdefault(gkey, (color, []))[1].append(a)
        for gkey, (color, areas) in groups.items():
            coords = []
            polys = vtk.vtkCellArray()
            fcoords = []  # fill: openings cut out, non-convex outlines triangulated
            fpolys = vtk.vtkCellArray()
            for a in areas:
                start = len(coords)
                for p in a.points:
                    coords.append(pts[p].xyz)
                polys.InsertNextCell(len(a.points))
                for k in range(len(a.points)):
                    polys.InsertCellPoint(start + k)
                P = np.array([pts[p].xyz for p in a.points], float)
                if color_key == "opening":
                    pieces = [P]
                else:
                    if openings is None:
                        openings = opn.OpeningIndex(model)
                    holes = []
                    if openings:  # (no openings in the model: no plane to work out for them)
                        try:
                            fr = pg.plane_frame(P)
                            holes = openings.holes(P, fr, tol, exclude=(a.name,))
                        except ValueError:
                            holes = []
                    pieces = opn.fill_polygons(P, holes, tol)
                for Pc in pieces:
                    s0 = len(fcoords)
                    fcoords.extend(Pc)
                    fpolys.InsertNextCell(len(Pc))
                    for k in range(len(Pc)):
                        fpolys.InsertCellPoint(s0 + k)
                    out.area_ids.append(a.name)
            poly = vtk.vtkPolyData()
            poly.SetPoints(_points(np.array(coords)))
            poly.SetPolys(polys)
            fill = vtk.vtkPolyData()
            fill.SetPoints(_points(np.array(fcoords)))
            fill.SetPolys(fpolys)
            key = f"areas_{atype}" if gkey == color_key else f"areas_{atype}_{gkey}"
            if extruded and color_key != "opening":
                from .extrude import area_solids
                solid = area_solids(model, areas)
                if solid is not None:
                    if opts.fill_areas:
                        out.actors[key + "_solid"] = _actor_from_polydata(
                            solid, color, opacity=min(1.0, opacity + 0.25) * (0.6 if story else 1.0))
                        out.actors[key + "_solid"]._cut_solid = True  # (the view limits fill its cut faces)
                    if not (opts.edges or not opts.fill_areas):
                        continue
                    sedges = vtk.vtkFeatureEdges()
                    sedges.SetInputData(solid)
                    sedges.BoundaryEdgesOff()
                    sedges.FeatureEdgesOn()
                    sedges.SetFeatureAngle(30.0)
                    sedges.ManifoldEdgesOff()
                    sedges.NonManifoldEdgesOff()
                    sedges.Update()
                    out.actors[key + "_solid_edges"] = _actor_from_polydata(sedges.GetOutput(), COLORS["area_edge"],
                                                                            1.0, lighting=False)
                    continue
            # an opening is a hole: no fill of its own (the floor / wall around it is cut),
            # only its outline - so it reads as open, extruded or not
            if opts.fill_areas and color_key != "opening":
                out.actors[key] = _actor_from_polydata(fill, color, opacity=opacity * (0.6 if story else 1.0))
            if not (opts.edges or not opts.fill_areas):
                continue
            edges = vtk.vtkFeatureEdges()
            edges.SetInputData(poly)
            edges.BoundaryEdgesOn()
            edges.FeatureEdgesOff()
            edges.ManifoldEdgesOn()
            edges.Update()
            out.actors[key + "_edges"] = _actor_from_polydata(edges.GetOutput(), COLORS["area_edge"],
                                                              gsize("area_edge_width"), lighting=False)
            if color_key == "opening" and (story is not None or plane is not None):
                # the drawing symbol of an opening in plans / elevations: a dashed cross
                seg = []
                for a in areas:
                    seg += opening_cross([pts[p].xyz for p in a.points])
                if seg:
                    out.actors[key + "_cross"] = _dashed_lines_actor(model, seg, COLORS["area_edge"],
                                                                     max(1.0, gsize("area_edge_width") * 0.75))
    # ---- plan-view column markers (section outline at the story level) -------
    if base_on and story is not None and not extruded and opts.columns:
        cols = [f for f in model.frames.values() if f.type == "Column" and f.story in plan_ss
                and (vis_f is None or f.name in vis_f)]  # hidden columns (Show only / Make invisible) too
        groups: Dict[str, Tuple[tuple, list]] = {}
        for f in cols:
            gkey, color = _group_color(model, f, "frame", "column")
            groups.setdefault(gkey, (color, []))[1].append(f)
        z = model.stories[story].elevation if story in model.stories else 0.0
        dz = _tube_radius(model) * 0.5
        for gkey, (color, gcols) in groups.items():
            coords, polys = [], vtk.vtkCellArray()
            for f in gcols:
                top = pts[f.point_j] if pts[f.point_j].z >= pts[f.point_i].z else pts[f.point_i]
                sec = model.frame_sections.get(f.section)
                b = (getattr(sec, "t2", None) or 0.0) if sec else 0.0
                d = (getattr(sec, "t3", None) or 0.0) if sec else 0.0
                if b <= 0 or d <= 0:
                    b = d = _tube_radius(model) * 3.0
                ang = math.radians(f.angle or 0.0)
                c, sn = math.cos(ang), math.sin(ang)
                start = len(coords)
                for ex, ey in ((d / 2, b / 2), (-d / 2, b / 2), (-d / 2, -b / 2), (d / 2, -b / 2)):
                    # local 2 = +X for columns (CSI), rotated by the member angle
                    coords.append((top.x + ex * c - ey * sn, top.y + ex * sn + ey * c, z + dz))
                polys.InsertNextCell(4)
                for k in range(4):
                    polys.InsertCellPoint(start + k)
            poly = vtk.vtkPolyData()
            poly.SetPoints(_points(np.array(coords, float)))
            poly.SetPolys(polys)
            key = "column_markers" if gkey == "column" else f"column_markers_{gkey}"
            # a little see-through: the joints, line and area ends under it stay visible
            # (is the beam really snapped to the column?)
            out.actors[key] = _actor_from_polydata(poly, color, opacity=gopacity("column_plan"), lighting=False)
    # ---- plan-view walls with their thickness (like the column outlines) ------
    # a wall is an edge-on line in plan; its footprint rectangle (length x thickness)
    # is drawn at the story level.  Only in plan windows: elevations / 3-D keep the
    # wall as its mid-plane (Extrude shows the real solid everywhere).
    if base_on and story is not None and not extruded and opts.shows_area_type("Wall"):
        walls = [a for a in model.areas.values() if a.type == "Wall" and (vis_a is None or a.name in vis_a)]
        z = model.stories[story].elevation if story in model.stories else 0.0
        dz = _tube_radius(model) * 0.5
        groups = {}
        for a in walls:
            fp = wall_footprint(model, a)
            if fp is None:
                continue
            gkey, color = _group_color(model, a, "area", "wall")
            groups.setdefault(gkey, (color, []))[1].append(fp)
        for gkey, (color, fps) in groups.items():
            coords, polys = [], vtk.vtkCellArray()
            for fp in fps:
                start = len(coords)
                coords += [(x, y, z + dz) for x, y in fp]
                polys.InsertNextCell(4)
                for k in range(4):
                    polys.InsertCellPoint(start + k)
            poly = vtk.vtkPolyData()
            poly.SetPoints(_points(np.array(coords, float)))
            poly.SetPolys(polys)
            key = "wall_plan" if gkey == "wall" else f"wall_plan_{gkey}"
            out.actors[key] = _actor_from_polydata(poly, color, opacity=gopacity("wall_plan"), lighting=False)
            edges = vtk.vtkFeatureEdges()
            edges.SetInputData(poly)
            edges.BoundaryEdgesOn()
            edges.FeatureEdgesOff()
            edges.ManifoldEdgesOff()
            edges.NonManifoldEdgesOff()
            edges.Update()
            out.actors[key + "_edges"] = _actor_from_polydata(edges.GetOutput(), color,
                                                              gsize("area_edge_width"), lighting=False)
    # ---- selected areas / points --------------------------------------------
    sel_areas = [model.areas[n] for n in selected_areas if n in model.areas] if sel_on else []
    if sel_areas:
        seg = []
        for a in sel_areas:
            if story is not None and a.type == "Wall":
                # a wall is edge-on in plan: its footprint (thickness) outlined, dashed, at the story
                fp = wall_footprint(model, a)
                zs = model.stories[story].elevation if story in model.stories else 0.0
                if fp is not None:
                    C = [(x, y, zs + _tube_radius(model) * 0.6) for x, y in fp]
                    for k in range(4):
                        seg += [C[k], C[(k + 1) % 4]]
                    continue
            P = inset_polygon(np.array([pts[p].xyz for p in a.points], float), model)
            n = len(P)
            for k in range(n):
                seg += [P[k], P[(k + 1) % n]]
        out.actors["areas_sel"] = _dashed_lines_actor(model, seg, COLORS["selection"], 4.0)
    sel_pts = [pts[n] for n in selected_points if n in pts] if sel_on else []
    if sel_pts:
        # a large square in the selection colour over everything (lines, extruded solids, slabs),
        # with a contrasting core so it stands out from a selected (same colour) member
        # (a square frame with a dot in it - round marks are the pin symbols)
        out.actors["points_sel"] = _front_marks([p.xyz for p in sel_pts], COLORS["selection"], 15.0,
                                                "square", 2.0, inner=5.0)
    # ---- supports -----------------------------------------------------------
    # a plan shows the supports of its own level only (ETABS): the base supports
    # under the columns of an upper story are not drawn through the column squares
    sup = [p for p in pts.values() if any(p.restraints) and (vis_p is None or p.name in vis_p)] if base_on else []
    if base_on and sup and opts.supports:
        from .supports import support_polydata
        size = _tube_radius(model) * 4 * gsize("support_size")
        append = vtk.vtkAppendPolyData()
        n = 0
        for p in sup:
            poly = support_polydata(p.restraints, p.xyz, size, p.local_axes)
            if poly is not None:
                append.AddInputData(poly)
                n += 1
        if n:
            append.Update()
            out.actors["supports"] = _actor_from_polydata(append.GetOutput(), COLORS["support"])
    # ---- joints, springs, releases, local axes ---------------------------------
    shown_pts = [p for p in pts.values() if vis_p is None or p.name in vis_p]
    # selected: the round mark only; a joint with a support / spring symbol: the symbol
    # marks it (a joint square on the tip of a pin cone only clutters it)
    on_sym = {p.name for p in shown_pts if any(p.restraints)} if opts.supports else set()
    if opts.springs:
        on_sym |= {p.name for p in shown_pts if any(p.springs) or any(p.rotational_springs) or p.spring_property}
    plain_pts = [p for p in shown_pts if p.name not in selected_points and p.name not in on_sym]
    if sel_on and opts.joints and plain_pts:
        out.actors["joints"] = _joint_dots(plain_pts, _tube_radius(model) * 1.2 * gsize("joint_size"))
    if base_on and opts.springs:
        sp = [p for p in shown_pts if any(p.springs) or any(p.rotational_springs)]
        if sp:
            out.actors["springs"] = _spring_symbols(model, sp)
    vis_frames = [f for f in model.frames.values() if (vis_f is None or f.name in vis_f)
                  and opts.shows_frame_type(f.type)]
    if base_on and opts.springs:  # the spring properties, each in its colour
        marks = spring_marks(model, [p for p in shown_pts if p.spring_property], [f for f in vis_frames if f.spring_property],
                             [a for a in model.areas.values() if a.spring_property and (vis_a is None or a.name in vis_a)
                              and opts.shows_area_type(a.type)])
        for k, (hexa, pts_) in enumerate(marks.items()):
            rgb = tuple(int(hexa[i:i + 2], 16) / 255.0 for i in (1, 3, 5)) if len(hexa) == 7 else None
            out.actors[f"spring_property_{k}"] = _spring_symbols(model, pts_, rgb)
    if base_on and opts.releases:
        a = _release_dots(model, vis_frames)
        if a is not None:
            out.actors["releases"] = a
    ax_frames = vis_frames if opts.local_axes else []
    ax_areas = ([a for a in model.areas.values() if (vis_a is None or a.name in vis_a)
                 and a.type not in ("Opening", "Null") and opts.shows_area_type(a.type)]
                if getattr(opts, "area_local_axes", False) else [])
    if base_on and (ax_frames or ax_areas):
        for k, a in enumerate(_local_axes_actors(model, ax_frames, ax_areas)):
            out.actors[f"local_axes_{k}"] = a
    arrows_on, gaps_on = getattr(opts, "one_way_span", True), getattr(opts, "membrane_gaps", True)
    if base_on and (arrows_on or gaps_on):
        ow = [a for a in model.areas.values() if (vis_a is None or a.name in vis_a)
              and a.type in ("Floor", "Ramp") and opts.shows_area_type(a.type)]
        a = _one_way_span_actor(model, ow) if arrows_on else None
        if a is not None:
            out.actors["one_way_span"] = a
        for k, a in enumerate(_one_way_band_actors(model, ow, arrows=arrows_on, gaps=gaps_on)):
            out.actors[f"one_way_band_{k}"] = a
    if base_on and getattr(opts, "deck_panels", True):
        dk = [a for a in model.areas.values() if (vis_a is None or a.name in vis_a)
              and a.type in ("Floor", "Ramp") and opts.shows_area_type(a.type)]
        for k, a in enumerate(_deck_panel_actors(model, dk)):
            out.actors[f"deck_panels_{k}"] = a
    if base_on and getattr(opts, "frame_ends", False) and vis_frames:
        ends_of = vis_frames
        in_plan = (story is not None and plane is None) or (plane is not None and plane[0] == "z")
        if in_plan:  # a plan (of a story or at a free Z): a column is seen end-on - no i / j for it
            ends_of = [f for f in vis_frames if not _is_vertical(model, f)]
        view = "z" if in_plan else (plane[0] if plane is not None and plane[0] in ("x", "y") else None)
        letters = getattr(opts, "frame_end_letters", True)
        for k, a in enumerate(_frame_end_actors(model, ends_of, view, letters=letters)):
            out.actors[f"frame_ends_{k}"] = a
    # ---- grids ----------------------------------------------------------------
    # the grid names (bubbles) belong to the grid lines: hiding the lines hides them too
    bubbles_on = opts.grid_bubbles and opts.grid_lines
    # several towers: each tower's grids at its own levels (a plan: its story's tower; a
    # window showing one tower: that tower's)
    # (a plan: also the grids of the other towers with a story at its level)
    if model.multi_tower:
        if story is not None and story in model.stories:
            # (the plan's own tower first: its grid actors carry no "@k" suffix)
            grid_models = sorted([(model.view(model.tower_of_story(st)), st)
                                  for st in model.same_level_stories(story) if st in plan_ss or st == story],
                                 key=lambda t: t[1] != story)
        elif tower is not None:
            grid_models = [(model.view(tower), story)]
        else:
            grid_models = [(model.view(t), story) for t in model.tower_names()]
    else:
        grid_models = [(model, story)]
    for gi, (gm, story_g) in enumerate(grid_models):
        sfx = "" if gi == 0 else f"@{gi}"
        if not base_on:
            pass
        elif plane is not None and plane[0] == "z":  # free plan: the plan grid at that elevation
            if opts.grid_lines:
                g = build_grid_actor(gm, None, levels=[float(plane[1])])
                if g is not None:
                    out.actors["grids" + sfx] = g
            if bubbles_on and gm.grid_lines and gm.stories:
                out.actors["grid_bubbles" + sfx] = build_grid_bubbles(gm, None, z=float(plane[1]))
            if getattr(opts, "grid_dimensions", False) and opts.grid_lines and gi == 0:
                for k, a in enumerate(build_grid_dimensions(gm, float(plane[1]), opts.grid_dim_x, opts.grid_dim_y)):
                    out.actors[f"grid_dims_{k}"] = a
        elif plane is not None:
            if opts.grid_lines:
                elev = build_elevation_grid(gm, plane)
                for k, a in enumerate(elev):
                    if (k == 0 and opts.grid_lines) or (k > 0 and bubbles_on):
                        out.actors[f"elev_grid_{k}" + sfx] = a
        else:
            levels = None if story is not None else grid_levels(gm, opts.grid_3d)
            if opts.grid_lines:
                if story is None and levels and len(levels) > 1:
                    # 3D, every level: the base grid is the reference (strong), the stories above fainter
                    base = build_grid_actor(gm, None, levels=levels[:1])
                    upper = build_grid_actor(gm, None, levels=levels[1:])
                    if base is not None:
                        base.GetProperty().SetOpacity(0.85)
                        base.GetProperty().SetLineWidth(1.4)
                        out.actors["grids" + sfx] = base
                    if upper is not None:
                        upper.GetProperty().SetOpacity(0.6)
                        out.actors["grids_upper" + sfx] = upper
                    if bubbles_on:
                        lab = build_story_labels_3d(gm, levels)
                        if lab is not None:
                            out.actors["story_labels" + sfx] = lab
                else:
                    grid_actor = build_grid_actor(gm, story_g, levels=levels)
                    if grid_actor is not None:
                        if story is None:  # 3D: the base grid is the reference - draw it stronger
                            grid_actor.GetProperty().SetOpacity(0.85)
                            grid_actor.GetProperty().SetLineWidth(1.4)
                        out.actors["grids" + sfx] = grid_actor
                if story is None and opts.grid_vertical:
                    vert = build_vertical_grid_actor(gm)
                    if vert is not None:
                        out.actors["grid_vertical" + sfx] = vert
            if bubbles_on and gm.grid_lines and gm.stories:
                out.actors["grid_bubbles" + sfx] = build_grid_bubbles(gm, story_g, z=levels[0] if levels else None)
            if getattr(opts, "grid_dimensions", False) and opts.grid_lines and gi == 0 and story is not None \
                    and story in model.stories:
                for k, a in enumerate(build_grid_dimensions(gm, model.stories[story].elevation, opts.grid_dim_x,
                                                            opts.grid_dim_y)):
                    out.actors[f"grid_dims_{k}"] = a
    # ---- reference lines (CYPE 3D) --------------------------------------------
    if base_on and getattr(opts, "reference_lines", False):
        from .snap import reference_lines_for
        from .tools import Plane as _Plane
        if plane is not None and plane[0] in ("x", "y", "z"):
            pl = _Plane({"x": "yz", "y": "xz", "z": "plan"}[plane[0]], float(plane[1]))
        elif story is not None:
            pl = _Plane("plan", model.stories[story].elevation if story in model.stories else 0.0, story)
        else:
            pl = _Plane("3d")
        refs = reference_lines_for(model, pl, (opts.reference_x, opts.reference_y, opts.reference_z))
        if refs:
            seg = [q for a, b in refs for q in (a, b)]
            ra = _dashed_lines_actor(model, seg, COLORS["reference"], 1.0)
            ra.GetProperty().SetOpacity(0.7)
            out.actors["reference_lines"] = ra
    # ---- labels ---------------------------------------------------------------
    if labels_on and (opts.frame_labels or opts.section_names):
        out.actors["labels"] = build_label_actor(model, {f.name for f in vis_frames}, opts.frame_labels,
                                                 opts.section_names, clip=clip)
    if labels_on and getattr(opts, "rebar_sets", False):
        out.actors.update(build_rebar_set_labels(model, {f.name for f in vis_frames}, clip=clip,
                                                 none=bool(getattr(opts, "rebar_none", True))))
    if labels_on and opts.joint_labels and shown_pts:
        out.actors["joint_labels"] = _text_labels(_points_of([p.xyz for p in shown_pts]),
                                                  _strings([p.label or p.name for p in shown_pts]),
                                                  COLORS["text"], _text_pt(-1))
    if labels_on and opts.area_labels:
        ar = [a for a in model.areas.values() if (vis_a is None or a.name in vis_a) and opts.shows_area_type(a.type)]
        if ar and clip is not None:  # (across the cut: the part that is seen)
            seen = [(a, clip.poly([pts[q].xyz for q in a.points])) for a in ar]
            ar = [a for a, poly in seen if poly is not None]
            cen = [np.mean(np.asarray(poly, float), axis=0) for _a, poly in seen if poly is not None]
        elif ar:
            cen = [np.mean([pts[q].xyz for q in a.points], axis=0) for a in ar]
        if ar:
            out.actors["area_labels"] = _text_labels(_points_of(cen), _strings([a.label or a.name for a in ar]),
                                                     COLORS["text"], _text_pt(-1))
    out.point_ids = list(pts)
    return out


def grid_levels(model: Model, mode: str = "base") -> List[float]:
    """Elevations at which a 3D window draws the grid: base, every level or top."""
    zs = sorted({z for _, z in model.levels()}) or sorted({s.elevation for s in model.stories.values()})
    if not zs:
        return [0.0]
    if mode == "all":
        return zs
    return [zs[-1]] if mode == "top" else [zs[0]]


def build_story_plane(model: Model, story: Optional[str]) -> List[vtk.vtkProp]:
    """Faint shaded plane (with outline and name) of ``story`` - shown in 3D windows
    so the user sees which floor the plan window is showing."""
    if not story or story not in model.stories:
        return []
    return build_view_plane(model, "plan", model.stories[story].elevation, story)


def _plan_box(model: Model):
    g = _grid_extent(model)
    if g is not None:
        xs, ys, x0, x1, y0, y1, ext = g
        return x0 - ext * 0.5, x1 + ext * 0.5, y0 - ext * 0.5, y1 + ext * 0.5
    if model.points:
        xyz = np.array([p.xyz for p in model.points.values()])
        (x0, y0), (x1, y1) = xyz[:, :2].min(0), xyz[:, :2].max(0)
        ext = max(x1 - x0, y1 - y0, 1.0) * 0.05
        return x0 - ext, x1 + ext, y0 - ext, y1 + ext
    return None


def build_view_plane(model: Model, kind: str, value: float, label: str = "") -> List[vtk.vtkProp]:
    """The plane a plan / elevation window shows, as a faint shaded rectangle with an
    outline and its name, for the 3D windows: ``kind`` "plan" (z = value), "xz"
    (an elevation at y = value) or "yz" (x = value)."""
    box = _plan_box(model)
    if box is None:
        return []
    x0, x1, y0, y1 = box
    if kind == "plan":
        z = float(value)
        corners = np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], float)
    elif kind in ("xz", "yz"):
        zs = [s.elevation for s in model.stories.values()] or [p.z for p in model.points.values()] or [0.0]
        z0, z1 = min(zs), max(zs)
        dz = max(z1 - z0, 1.0) * 0.06
        z0, z1 = z0 - dz, z1 + dz
        if kind == "xz":  # vertical, along X at y = value
            y = float(value)
            corners = np.array([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], float)
        else:  # along Y at x = value
            x = float(value)
            corners = np.array([(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)], float)
    else:
        return []
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(corners))
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(4)
    for k in range(4):
        cells.InsertCellPoint(k)
    poly.SetPolys(cells)
    color = COLORS.get("story_plane", (0.2, 0.5, 0.9))
    face = _actor_from_polydata(poly, color, opacity=gopacity("view_plane"), lighting=False)
    face.GetProperty().SetBackfaceCulling(False)
    lines = vtk.vtkCellArray()
    for k in range(4):
        lines.InsertNextCell(2)
        lines.InsertCellPoint(k)
        lines.InsertCellPoint((k + 1) % 4)
    outline = vtk.vtkPolyData()
    outline.SetPoints(_points(corners))
    outline.SetLines(lines)
    edge = _actor_from_polydata(outline, color, 2.0, opacity=0.7, lighting=False)
    out = [face, edge]
    if label:
        out.append(_text_labels(_points_of([corners[3] if kind != "plan" else corners[0]]), _strings([label]),
                                color, _text_pt(2)))
    return out


def _points_of(coords) -> vtk.vtkPoints:
    return _points(np.array(coords, float).reshape(-1, 3))


def _strings(texts) -> vtk.vtkStringArray:
    arr = vtk.vtkStringArray()
    arr.SetName("labels")  # the label hierarchy reads the array by this name
    for t in texts:
        arr.InsertNextValue(str(t))
    return arr


def _screen_squares(coords, color, size: float) -> vtk.vtkActor2D:
    """Square marks of a fixed size in pixels at world points, drawn over the
    model (an overlay like the ETABS joint squares): never hidden inside
    extruded members or slabs, whatever the zoom."""
    coords = np.array(coords, float).reshape(-1, 3)
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(coords))
    verts = vtk.vtkCellArray()
    for k in range(len(coords)):
        verts.InsertNextCell(1)
        verts.InsertCellPoint(k)
    poly.SetVerts(verts)
    coord = vtk.vtkCoordinate()
    coord.SetCoordinateSystemToWorld()
    mapper = vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(poly)
    mapper.SetTransformCoordinate(coord)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetPointSize(size)
    prop.SetDisplayLocationToForeground()
    return actor


def _front_dots(coords, color, size: float, rank: int = 1) -> vtk.vtkActor:
    """Round marks of a fixed size in pixels drawn in front of the model (shaded
    balls, pulled to the front of the depth buffer so extruded members and slabs
    do not hide them)."""
    coords = np.array(coords, float).reshape(-1, 3)
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(coords))
    verts = vtk.vtkCellArray()
    for k in range(len(coords)):
        verts.InsertNextCell(1)
        verts.InsertCellPoint(k)
    poly.SetVerts(verts)
    actor = _actor_from_polydata(poly, color, lighting=True)
    prop = actor.GetProperty()
    prop.SetPointSize(size)
    prop.SetRenderPointsAsSpheres(True)
    prop.SetAmbient(0.55)
    prop.SetDiffuse(0.6)
    prop.SetSpecular(0.4)
    prop.SetSpecularPower(30)
    m = actor.GetMapper()
    try:  # in front of everything (the core one step more than the ring)
        m.SetResolveCoincidentTopologyToPolygonOffset()
        m.SetRelativeCoincidentTopologyPointOffsetParameter(-60000.0 * rank)
    except AttributeError:
        pass
    return actor


def _front_marks(coords, color, size: float, shape: str = "ring", line_px: float = 1.5,
                 inner: float = 0.0, rank: int = 1) -> vtk.vtkActor:
    """Outline marks of a fixed size in pixels, in front of the model: ``ring`` - a thin
    circle with a see-through middle (the pin symbol), ``square`` - a square frame
    (a selected joint), with an optional filled middle of ``inner`` pixels."""
    coords = np.array(coords, float).reshape(-1, 3)
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(coords))
    verts = vtk.vtkCellArray()
    for k in range(len(coords)):
        verts.InsertNextCell(1)
        verts.InsertCellPoint(k)
    poly.SetVerts(verts)
    actor = _actor_from_polydata(poly, color, lighting=False)
    prop = actor.GetProperty()
    prop.SetPointSize(size)
    prop.LightingOff()
    edge = max(0.05, min(0.95, 1.0 - 2.0 * line_px / size))  # inner edge of the outline (0..1)
    core = max(0.0, min(edge, inner / size))
    if shape == "ring":
        dist = "length(gl_PointCoord * 2.0 - 1.0)"
        prop.SetRenderPointsAsSpheres(False)
    else:
        dist = "max(abs(gl_PointCoord.x * 2.0 - 1.0), abs(gl_PointCoord.y * 2.0 - 1.0))"
    code = ("//VTK::Light::Impl\n"
            f"  {{ float rr = {dist};\n"
            f"    if (rr > 1.0 || (rr < {edge:.4f} && rr > {core:.4f})) discard;\n"
            "    gl_FragData[0] = vec4(diffuseColorUniform, 1.0); }\n")
    try:
        actor.GetShaderProperty().AddFragmentShaderReplacement("//VTK::Light::Impl", True, code, False)
    except AttributeError:
        pass
    m = actor.GetMapper()
    try:  # in front of everything
        m.SetResolveCoincidentTopologyToPolygonOffset()
        m.SetRelativeCoincidentTopologyPointOffsetParameter(-60000.0 * rank)
    except AttributeError:
        pass
    return actor


def _joint_dots(points, radius: float = 0.0) -> vtk.vtkActor2D:
    """Joints as small squares (ETABS), always visible."""
    return _screen_squares([p.xyz for p in points], COLORS.get("joint", COLORS["text"]), 6.0 * gsize("joint_size"))


def spring_paths(p, size: float):
    """The spring support of joint ``p`` as (polylines, plates): for every translational
    spring a zig-zag coil along that axis away from the joint ending on a ground plate
    (the same kind of block as a fixed support); for every rotational spring a spiral
    round that axis at the joint.  The joint local axes (an inclined support) turn
    the symbol with them."""
    from .supports import _rot_from_local_axes
    own = getattr(p, "axes", None)  # (a mark of a spring property: rows 1, 2, 3 in global)
    R = (np.asarray(own, float) if own is not None else _rot_from_local_axes(getattr(p, "local_axes", None))).T
    # (columns: local 1, 2, 3 in global)
    c = np.array(p.xyz, float)
    lines, plates = [], []
    for k in range(3):
        if abs(float(p.springs[k])) <= 0:
            continue
        d = -R[:, k]  # the coil leaves the joint downwards for UZ, towards -1 / -2 for U1 / U2
        side = R[:, (k + 1) % 3] if k != 2 else R[:, 0]
        L = size * 1.4
        lead = 0.16 * L
        pts = [c, c + d * lead]
        n = 7
        for i in range(n):
            t = lead + (L - 2 * lead) * (i + 0.5) / n
            pts.append(c + d * t + side * (0.30 * size if i % 2 == 0 else -0.30 * size))
        pts += [c + d * (L - lead), c + d * L]
        lines.append(np.array(pts))
        plates.append((c + d * (L + 0.11 * size), d, side))
    for k in range(3):
        if abs(float(p.rotational_springs[k])) <= 0:
            continue
        e, u, v = R[:, k], R[:, (k + 1) % 3], R[:, (k + 2) % 3]
        turns, m = 1.75, 40
        pts = []
        for i in range(m + 1):
            th = 2 * math.pi * turns * i / m
            r = size * (0.12 + 0.42 * i / m)
            pts.append(c + (u * math.cos(th) + v * math.sin(th)) * r)
        pts.append(pts[-1] + v * 0.25 * size)
        lines.append(np.array(pts))
    return lines, plates


def spring_segments(p, size: float) -> List[np.ndarray]:
    """The spring symbol as line segments (pairs of end points)."""
    lines, _plates = spring_paths(p, size)
    out = []
    for P in lines:
        for a, b in zip(P[:-1], P[1:]):
            out += [a, b]
    return out


class SpringMark:
    """A place a spring property is drawn at: like a joint with springs along the rows of ``axes``."""
    __slots__ = ("xyz", "axes", "springs", "rotational_springs", "local_axes")

    def __init__(self, xyz, axes, springs, rotational=(0.0, 0.0, 0.0)):
        self.xyz, self.axes, self.springs, self.rotational_springs, self.local_axes = xyz, axes, springs, rotational, None


def spring_marks(model: Model, points=(), frames=(), areas=()) -> Dict[str, List["SpringMark"]]:
    """The marks of the spring properties of the shown objects, by colour ("": the colour of spring supports)."""
    from ..mesh.geometry import frame_axes, shell_axes
    from ..mesh.supports import link_axes
    out: Dict[str, List[SpringMark]] = {}

    def put(prop, mark):
        out.setdefault(prop.color or "", []).append(mark)

    def link_marks(name):
        lk = model.link_properties.get(name)
        on = {str(d.dof).upper(): (1.0 if d.type in ("Fixed", "MultiLinear", "MultiLinearElastic", "Damper") else d.k)
              for d in lk.dofs} if lk is not None else {}
        if lk is not None and lk.k_matrix is not None:
            on.update({d: 1.0 for d in on})
        return tuple(on.get(f"U{i}", 0.0) for i in (1, 2, 3)), tuple(on.get(f"R{i}", 0.0) for i in (1, 2, 3))
    for p in points:
        prop = model.point_spring_properties.get(p.spring_property or "")
        if prop is None:
            continue
        put(prop, SpringMark(p.xyz, np.eye(3), prop.stiffness, prop.rotational))
        for r in prop.links:
            try:
                axes = link_axes(r.axis, r.angle)
            except ModelError:
                continue
            put(prop, SpringMark(p.xyz, axes, *link_marks(r.link)))
    for f in frames:
        prop = model.line_spring_properties.get(f.spring_property or "")
        if prop is None or f.point_i not in model.points or f.point_j not in model.points:
            continue
        a, b = np.array(model.points[f.point_i].xyz, float), np.array(model.points[f.point_j].xyz, float)
        if np.linalg.norm(b - a) <= 1e-9:
            continue
        axes = frame_axes(a, b, f.angle)
        k = link_marks(prop.link)[0] if prop.link is not None else prop.stiffness
        k = (0.0, *k[1:]) if any(k[1:]) else k  # (across the line: the ones to read)
        for t in (0.1, 0.3, 0.5, 0.7, 0.9):
            put(prop, SpringMark(tuple(a + t * (b - a)), axes, k))
    for ar in areas:
        prop = model.area_spring_properties.get(ar.spring_property or "")
        P = np.array([model.points[q].xyz for q in ar.points if q in model.points], float)
        if prop is None or len(P) < 3:
            continue
        try:
            axes = shell_axes(P, ar.angle)
        except ValueError:
            continue
        if ar.type != "Wall" and axes[2][2] < 0:  # (a floor is meshed face up)
            axes = shell_axes(P[::-1], ar.angle)
        k = link_marks(prop.link)[0] if prop.link is not None else prop.stiffness
        k = (0.0, 0.0, k[2]) if k[2] else k
        c = P.mean(axis=0)
        for q in [c] + [c + 0.65 * (x - c) for x in P[:8]]:
            put(prop, SpringMark(tuple(q), axes, k))
    return out


def _spring_symbols(model: Model, points, color=None) -> vtk.vtkActor:
    """Spring supports (elastic) drawn like the rigid supports - solid, lit, in the
    support style: a coil (a tube) for each translational spring ending on a ground
    plate, a spiral tube for each rotational spring."""
    size = _tube_radius(model) * 4 * gsize("support_size")
    append = vtk.vtkAppendPolyData()
    n = 0
    for p in points:
        lines, plates = spring_paths(p, size)
        for P in lines:
            poly = vtk.vtkPolyData()
            poly.SetPoints(_points(np.asarray(P, float)))
            cell = vtk.vtkCellArray()
            cell.InsertNextCell(len(P))
            for i in range(len(P)):
                cell.InsertCellPoint(i)
            poly.SetLines(cell)
            tube = vtk.vtkTubeFilter()
            tube.SetInputData(poly)
            tube.SetRadius(size * 0.055 * gsize("spring_width") / 2.0)
            tube.SetNumberOfSides(10)
            tube.CappingOn()
            tube.Update()
            append.AddInputData(tube.GetOutput())
            n += 1
        for centre, normal, side in plates:
            cube = vtk.vtkCubeSource()
            cube.SetXLength(size * 0.95)
            cube.SetYLength(size * 0.95)
            cube.SetZLength(size * 0.22)
            cube.Update()
            third = np.cross(normal, side)
            M = vtk.vtkMatrix4x4()
            for r in range(3):
                M.SetElement(r, 0, side[r])
                M.SetElement(r, 1, third[r])
                M.SetElement(r, 2, normal[r])
                M.SetElement(r, 3, centre[r])
            tr = vtk.vtkTransform()
            tr.SetMatrix(M)
            tf = vtk.vtkTransformPolyDataFilter()
            tf.SetInputData(cube.GetOutput())
            tf.SetTransform(tr)
            tf.Update()
            append.AddInputData(tf.GetOutput())
            n += 1
    color = color or COLORS.get("spring", COLORS["support"])
    if not n:
        poly = vtk.vtkPolyData()
        return _actor_from_polydata(poly, color)
    append.Update()
    return _actor_from_polydata(append.GetOutput(), color)


RELEASE_RING_AT = 0.12  # pin symbol: this fraction of the member length in from the released end


def _release_rings(points) -> vtk.vtkPropAssembly:
    ring = vtk.vtkPropAssembly()
    ring.AddPart(_front_marks(points, COLORS.get("release", (0.10, 0.65, 0.25)), 12.0 * gsize("joint_size"),
                              "ring", 3.2))
    return ring


def _release_dots(model: Model, frames) -> Optional[vtk.vtkPropAssembly]:
    """ETABS style pin symbol: a ring near each end with a moment release (a member
    pinned at its start shows one ring by its start joint), drawn over the model."""
    pts = []
    for f in frames:
        if not (any(f.releases_i) or any(f.releases_j)):
            continue  # (most members: nothing to work out)
        a, b = np.array(model.points[f.point_i].xyz), np.array(model.points[f.point_j].xyz)
        L = float(np.linalg.norm(b - a))
        if L <= 0:
            continue
        k = RELEASE_RING_AT  # well in from the joint: clear of the joint square / selected-joint mark
        if any(f.releases_i[3:]) or any(f.releases_i[:3]):
            pts.append(a + k * (b - a))
        if any(f.releases_j[3:]) or any(f.releases_j[:3]):
            pts.append(b + k * (a - b))
    if not pts:
        return None
    # a green circle, see-through in the middle (not a square: squares are joints)
    return _release_rings(pts)


def _local_axes_actors(model: Model, frames, areas=()) -> List[vtk.vtkActor]:
    """Local axes 1, 2, 3 (Options > Graphics Colors axis_1..3) at member mid-points
    and at the centroid of shells: an arrow per axis and its number placed past the
    arrow head, so the number never sits on the arrow.  Length, line, text size and the
    number's distance are Options > Graphics Sizes (local_axes_*)."""
    from ..mesh.geometry import frame_axes, shell_axes

    L = model_extent(model) * 0.03
    typ = typical_member_length(model)
    if typ > 0:
        L = min(L, typ * 0.15)  # local axes: not metres long on a tall building
    L *= gsize("local_axes_length")
    head = 0.22 * L  # arrow head: length along the axis, half width 0.4 x that
    label_at = L * (1.0 + 0.35 * gsize("local_axes_gap")) + 0.5 * head
    sets = ([], [], [])
    for f in frames:
        a, b = np.array(model.points[f.point_i].xyz, float), np.array(model.points[f.point_j].xyz, float)
        try:
            ax = frame_axes(a, b, f.angle)
        except ValueError:
            continue
        mid = 0.5 * (a + b)
        for k in range(3):
            side = ax[(k + 1) % 3]  # the arrow head opens in a plane through the axis
            sets[k].append((mid, ax[k], side, 1.0))
    for ar in areas:  # shells: the axes the analysis uses (point order, angle)
        try:
            P = np.array([model.points[p].xyz for p in ar.points], float)
            ax = shell_axes(P, getattr(ar, "angle", 0.0) or 0.0)
        except (KeyError, ValueError):
            continue
        if len(P) < 3 or not np.all(np.isfinite(ax)):
            continue
        mid = P.mean(axis=0)
        # a shell's arrows grow with the shell (a fifth of its size), up to 4 x a frame's
        n = np.zeros(3)
        for i in range(len(P)):
            n += np.cross(P[i], P[(i + 1) % len(P)])
        grow = min(max(0.2 * math.sqrt(0.5 * float(np.linalg.norm(n))) / L, 1.0), 4.0) if L > 0 else 1.0
        for k in range(3):
            sets[k].append((mid, ax[k], ax[(k + 1) % 3], grow))
    out = []
    width = gsize("local_axes_width")
    for k, segs in enumerate(sets):
        if not segs:
            continue
        color = COLORS.get(f"axis_{k + 1}", ((0.9, 0.2, 0.2), (0.2, 0.75, 0.3), (0.25, 0.45, 0.95))[k])
        coords, lines = [], vtk.vtkCellArray()
        n = 0
        for p, d, side, g in segs:
            tip = p + d * L * g
            back = tip - d * head * g
            for q0, q1 in ((p, tip), (tip, back + side * 0.4 * head * g), (tip, back - side * 0.4 * head * g)):
                coords += [q0, q1]
                lines.InsertNextCell(2)
                lines.InsertCellPoint(2 * n)
                lines.InsertCellPoint(2 * n + 1)
                n += 1
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points_of(coords))
        poly.SetLines(lines)
        out.append(_actor_from_polydata(poly, color, width, lighting=False))
        # the number just past the tip: the gap stays the frames' gap on a big shell's long arrow
        spots = [p + d * (L * g + (label_at - L)) for p, d, _, g in segs]
        out.append(_text_labels(_points_of(spots), _strings([str(k + 1)] * len(spots)), color,
                                max(6, int(round(gsize("local_axes_text")))), bold=True))
    return out


def _arrow_head(model: Model, length: float) -> float:
    """Head length of the floor load arrows: 15 % of the arrow, at least 0.15 m (at most
    40 % of the arrow) - seen, without crowding the plan."""
    try:
        metre = 1.0 / model.units.factor("length")
    except Exception:
        metre = 1.0
    return min(max(0.15 * length, 0.15 * metre), 0.4 * length)


def _arrow_segments(model: Model, a, b, side, both: bool = False) -> list:
    """Line segments of an arrow from a to b (head at b; ``both``: at a too), its head
    opening across ``side`` (a unit vector in the floor plane)."""
    d = b - a
    la = float(np.linalg.norm(d))
    if la <= 0:
        return []
    d = d / la
    h = _arrow_head(model, la)
    out = [(a, b), (b, b - d * h + side * 0.4 * h), (b, b - d * h - side * 0.4 * h)]
    if both:
        out += [(a, a + d * h + side * 0.4 * h), (a, a + d * h - side * 0.4 * h)]
    return out


def _membrane_kind(model: Model, ar) -> Optional[str]:
    """"one" / "two" for a one-way / two-way membrane floor, None otherwise."""
    sec = model.shell_sections.get(ar.section) if ar.section else None
    if sec is None or sec.model_type != "Membrane" or ar.type not in ("Floor", "Ramp") or ar.is_opening:
        return None
    return "one" if getattr(sec, "one_way_load", False) else "two"


def _one_way_span_actor(model: Model, areas) -> Optional[vtk.vtkActor]:
    """The load direction of each membrane floor, through its centroid: a double arrow along
    the span (local axis 1) of a one-way floor (the beams it crosses take the loads), two
    crossed double arrows (local 1 and 2) on a two-way floor - a membrane floor is told from
    a shell floor at a glance.  A floor that only cantilevers gets its own arrows instead."""
    from ..mesh.panel_loads import membrane_span, one_way_layout, two_way_layout
    coords, lines = [], vtk.vtkCellArray()
    n = 0
    for ar in areas:
        try:
            kind = _membrane_kind(model, ar)
            if kind is None:
                continue
            P = np.array([model.points[p].xyz for p in ar.points], float)
            if kind == "one":
                d = membrane_span(model, ar.name)
                if d is None:
                    continue
                lay = one_way_layout(model, ar.name)
                if lay is not None and not lay.spanning and not lay.no_beam_across:
                    continue  # only cantilevers past one beam: their own arrows say it
                dirs = [d]
            else:
                lay = two_way_layout(model, ar.name)
                if lay is not None and not lay.spanning:
                    continue  # only cantilevers: their own arrows say it
                from ..mesh.geometry import shell_axes
                ax = shell_axes(P, float(ar.angle or 0.0))
                dirs = [ax[0], ax[1]]
        except (KeyError, ValueError):
            continue
        if len(P) < 3:
            continue
        c = P.mean(axis=0)
        nrm = np.zeros(3)
        for i in range(len(P)):
            nrm += np.cross(P[i] - c, P[(i + 1) % len(P)] - c)
        nn = float(np.linalg.norm(nrm))
        if nn <= 0:
            continue
        for d in dirs:
            if not np.all(np.isfinite(d)):
                continue
            side = np.cross(nrm / nn, d)
            half = 0.2 * float(np.ptp(P @ d))  # 40 % of the floor's length that way
            for q0, q1 in _arrow_segments(model, c - d * half, c + d * half, side, both=True):
                coords += [q0, q1]
                lines.InsertNextCell(2)
                lines.InsertCellPoint(2 * n)
                lines.InsertCellPoint(2 * n + 1)
                n += 1
    if not n:
        return None
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points_of(coords))
    poly.SetLines(lines)
    color = COLORS.get("axis_1", (0.9, 0.2, 0.2))
    return _actor_from_polydata(poly, color, max(2.0, gsize("local_axes_width")), lighting=False)


DECK_JOINT_COLOR = (0.15, 0.15, 0.15)  # deck / precast: the joints between panels
DECK_CUT_COLOR = (0.62, 0.18, 0.72)  # a panel cut narrower than the product (purple: not a beam colour)
DECK_RIB_COLOR = (0.45, 0.45, 0.5)  # the ribs of a metal deck


def _deck_panel_actors(model: Model, areas) -> List[vtk.vtkProp]:
    """Deck / precast floors drawn as laid (:func:`structstudio.model.deck.deck_layout`): the
    joints between the panels, the outline of a cut panel and, on a metal deck, its ribs
    (lines along the span at the rib spacing) - the floor is seen as panels, not as a
    membrane."""
    from ..design.deck_check import deck_layout
    lift = max(model_extent(model), 1.0) * 1e-3
    sets = {"joint": ([], vtk.vtkCellArray()), "cut": ([], vtk.vtkCellArray()), "rib": ([], vtk.vtkCellArray())}

    def seg(kind, p, q):
        co, cells = sets[kind]
        cells.InsertNextCell(2)
        cells.InsertCellPoint(len(co))
        co.append(p)
        cells.InsertCellPoint(len(co))
        co.append(q)
    for ar in areas:
        try:
            lay = deck_layout(model, ar.name)
        except (KeyError, ValueError):
            lay = None
        if lay is None:
            continue
        d = model.shell_sections[ar.section].deck
        n = np.cross(lay.e1, lay.e2)
        n = n if n[2] >= 0 else -n
        up = n * lift * 2
        for pan in lay.panels:
            Q = [np.asarray(q, float) + up for q in pan.outline]
            if len(Q) < 3:
                continue
            kind = "cut" if pan.cut else "joint"
            for k in range(len(Q)):
                a, b = Q[k], Q[(k + 1) % len(Q)]
                along = abs(float((b - a) @ lay.e1)) >= abs(float((b - a) @ lay.e2))
                if along or pan.cut:  # the joints (along the span) and a cut panel's whole outline
                    seg(kind, a, b)
            if d.kind == "metal_deck" and d.pitch > 0:
                v = pan.v0 + 0.5 * float(d.pitch)
                while v < pan.v1 - 1e-9:
                    for u0, u1 in _chord_at(pan.outline, lay, v):
                        seg("rib", lay.origin + lay.e1 * u0 + lay.e2 * v + up * 0.5,
                            lay.origin + lay.e1 * u1 + lay.e2 * v + up * 0.5)
                    v += float(d.pitch)
    out = []
    colors = {"joint": DECK_JOINT_COLOR, "cut": DECK_CUT_COLOR, "rib": DECK_RIB_COLOR}
    widths = {"joint": 1.5, "cut": 2.5, "rib": 1.0}
    for kind, (co, cells) in sets.items():
        if not co:
            continue
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points_of(co))
        poly.SetLines(cells)
        out.append(_actor_from_polydata(poly, colors[kind], widths[kind], lighting=False))
    return out


def _chord_at(outline, lay, v: float):
    """The intervals of local 1 where the line at local 2 = ``v`` is inside ``outline``."""
    from ..mesh.panel_loads import clip_segment_to_polygon
    P2 = np.array([[float((q - lay.origin) @ lay.e1), float((q - lay.origin) @ lay.e2)] for q in outline])
    a, b = np.array([P2[:, 0].min() - 1.0, v]), np.array([P2[:, 0].max() + 1.0, v])
    return [(a[0] + (b[0] - a[0]) * t0, a[0] + (b[0] - a[0]) * t1) for t0, t1 in clip_segment_to_polygon(a, b, P2)]


EDGE_BAND_COLOR = (1.0, 0.72, 0.25)  # (cantilever parts: their arrows only, the floor keeps its colour)
GAP_BAND_COLOR = (0.9, 0.1, 0.1)  # part of a one-way floor nothing carries (red, hatched)


def _one_way_band_actors(model: Model, areas, panels=(), arrows: bool = True, gaps: bool = True) -> List[vtk.vtkProp]:
    """What carries each membrane floor, from the same layout the loads use
    (:func:`one_way_layout`, :func:`two_way_layout`): over each part that cantilevers past a
    beam (sideways from a beam along the span, past the last beam across it, or a two-way
    overhang) a single arrow from the free edge to that beam (the floor keeps its colour);
    a red hatched band over each part with no beam across the span (not carried).
    ``panels``: drawn one-way load panels (Load menu), the same way
    (:func:`panel_one_way_layout`)."""
    from ..mesh.panel_loads import one_way_layout, panel_one_way_layout
    layouts = []
    lift = max(model_extent(model), 1.0) * 1e-3
    fills = {"edge": ([], vtk.vtkCellArray()), "gap": ([], vtk.vtkCellArray())}
    lines = {"edge": ([], vtk.vtkCellArray()), "gap": ([], vtk.vtkCellArray())}

    def poly(kind, Q):
        co, cells = fills[kind]
        cells.InsertNextCell(len(Q))
        for q in Q:
            cells.InsertCellPoint(len(co))
            co.append(q)

    def seg(kind, p, q):
        co, cells = lines[kind]
        cells.InsertNextCell(2)
        cells.InsertCellPoint(len(co))
        co.append(p)
        cells.InsertCellPoint(len(co))
        co.append(q)
    from ..mesh.panel_loads import two_way_layout
    for ar in areas:
        if _membrane_kind(model, ar) == "two":  # two-way: an arrow to each bar it cantilevers past
            try:
                L2 = two_way_layout(model, ar.name)
            except (KeyError, ValueError):
                L2 = None
            if L2 is None:
                continue
            P = np.array([model.points[p].xyz for p in ar.points], float)
            n = np.cross(P[1] - P[0], P[2] - P[0])
            n = n / (np.linalg.norm(n) or 1.0)
            n = n if n[2] >= 0 else -n
            for _, (p0, p1), _ in L2.cantilevers:
                d = p1 - p0
                ln = float(np.linalg.norm(d))
                if ln <= 0:
                    continue
                d = d / ln
                mid = 0.5 * (p0 + p1) + 2 * n * lift
                for q0, q1 in _arrow_segments(model, mid + d * 0.3 * ln, mid - d * 0.3 * ln, np.cross(n, d)):
                    seg("edge", q0, q1)
            continue
        try:
            L = one_way_layout(model, ar.name)
        except (KeyError, ValueError):
            continue
        if L is not None:
            layouts.append(L)
    for pn in panels:
        try:
            L = panel_one_way_layout(model, pn)
        except (KeyError, ValueError):
            L = None
        if L is not None:
            layouts.append(L)
    for L in layouts:
        items = [(Q, Q, a) for _, Q, _, a in L.edges]
        items += [(quads[0], quads, a) for _, quads, _, a in L.cantilevers]  # along the span past a beam
        for Q, fill, (p0, p1) in items:
            n = np.cross(Q[1] - Q[0], Q[2] - Q[0])
            n = n / (np.linalg.norm(n) or 1.0)
            n = n if n[2] >= 0 else -n
            up = n * lift
            d = p1 - p0
            ln = float(np.linalg.norm(d))
            if ln <= 0:
                continue
            d = d / ln
            side = np.cross(n, d)
            # as the span arrow: 60 % of the length (beam to free edge), centred - pointing to
            # the beam that carries it (the way its load goes)
            mid = 0.5 * (p0 + p1) + 2 * up
            for q0, q1 in _arrow_segments(model, mid + d * 0.3 * ln, mid - d * 0.3 * ln, side):
                seg("edge", q0, q1)
        for Q, _ in L.gaps:
            n = np.cross(Q[1] - Q[0], Q[2] - Q[0])
            n = n / (np.linalg.norm(n) or 1.0)
            n = n if n[2] >= 0 else -n
            up = n * lift
            poly("gap", Q + up)
            for k in range(len(Q)):  # outline
                seg("gap", Q[k] + 2 * up, Q[(k + 1) % len(Q)] + 2 * up)
            # hatch: lines at 45 deg to the span, clipped to the band
            o, e1 = Q.mean(axis=0), L.span
            e2 = np.cross(n, e1)
            u, v = (Q - o) @ e1, (Q - o) @ e2
            h1, h2 = (u + v) / np.sqrt(2), (u - v) / np.sqrt(2)  # along and across the hatch
            step = max(float(np.ptp(u)), float(np.ptp(v))) / 24.0 or 1.0
            from ..mesh.panel_loads import clip_segment_to_polygon
            P2 = np.column_stack([u, v])
            dirv = np.array([1.0, -1.0]) / np.sqrt(2)
            nrm2 = np.array([1.0, 1.0]) / np.sqrt(2)
            c = float(h1.min()) + 0.5 * step
            ext = float(np.ptp(h2)) + float(np.ptp(h1)) + 1.0
            while c < float(h1.max()):
                A2, B2 = nrm2 * c - dirv * ext, nrm2 * c + dirv * ext
                for t0, t1 in clip_segment_to_polygon(A2, B2, P2):
                    qa, qb = A2 + (B2 - A2) * t0, A2 + (B2 - A2) * t1
                    seg("gap", o + qa[0] * e1 + qa[1] * e2 + 2 * up, o + qb[0] * e1 + qb[1] * e2 + 2 * up)
                c += step
    out: List[vtk.vtkProp] = []
    for kind, color, op in (("edge", EDGE_BAND_COLOR, 0.45), ("gap", GAP_BAND_COLOR, 0.25)):
        if (kind == "edge" and not arrows) or (kind == "gap" and not gaps):
            continue
        co, cells = fills[kind]
        if co:
            pd = vtk.vtkPolyData()
            pd.SetPoints(_points_of(co))
            pd.SetPolys(cells)
            out.append(_actor_from_polydata(pd, color, 1.0, opacity=op, lighting=False))
        co, cells = lines[kind]
        if co:
            pd = vtk.vtkPolyData()
            pd.SetPoints(_points_of(co))
            pd.SetLines(cells)
            lc = (0.85, 0.45, 0.0) if kind == "edge" else color
            out.append(_actor_from_polydata(pd, lc, max(2.0, gsize("local_axes_width")), lighting=False))
    return out


def _is_vertical(model: Model, f) -> bool:
    """A frame running (nearly) up and down: seen end-on in a plan."""
    d = np.subtract(model.points[f.point_j].xyz, model.points[f.point_i].xyz)
    n = float(np.linalg.norm(d))
    return n > 0 and abs(d[2]) >= 0.99 * n


def _frame_end_actors(model: Model, frames, view: Optional[str] = None,
                      letters: bool = True) -> List[vtk.vtkProp]:
    """An arrow at mid length of each frame pointing from end i to end j, with "S" (Start,
    green) beside its tail and "E" (End, red) beside its head: the half of its shaft on the i side in
    the colour of "i", the half on the j side and the head in the colour of "j".
    ``view``: the axis a plan ("z") or an elevation ("x" / "y") looks along - each letter
    then sits off its member across that view (above a horizontal member, to the right of
    a vertical one), never on the member line; None: a 3D view.  ``letters`` False: the
    arrows only (no "i" / "j").
    Everything is an overlay drawn over the model, so no member or slab hides it; the
    arrow is a little wider than the member lines and the letters sit on boxes; where
    letters crowd, some are left out until the view is zoomed in. Size follows the local-axes graphics sizes."""
    L = model_extent(model) * 0.03
    typ = typical_member_length(model)
    if typ > 0:
        L = min(L, typ * 0.15)
    L *= gsize("local_axes_length")
    spots, texts, prio, gravs = [], [], [], []
    axis = {"x": 0, "y": 1, "z": 2}
    screen = {"z": (0, 1), "y": (0, 2), "x": (1, 2)}  # the world axes that run across / up the view
    shaft = {"i": [], "j": []}  # line segments drawn in the colour of each end
    heads = []  # arrow heads (filled triangles), colour of j
    for f in frames:
        a = np.array(model.points[f.point_i].xyz, float)
        b = np.array(model.points[f.point_j].xyz, float)
        d = b - a
        Lf = float(np.linalg.norm(d))
        if Lf <= 0:
            continue
        u = d / Lf
        side = np.cross(u, [0.0, 0.0, 1.0])
        if np.linalg.norm(side) < 1e-6:  # vertical member
            side = np.array([1.0, 0.0, 0.0])
        side = side / np.linalg.norm(side)
        lift = np.cross(side, u)  # beams: up; columns: sideways
        # arrow at mid length, i -> j: long enough to read
        h = min(3.0 * L, 0.5 * Lf)
        mid = 0.5 * (a + b)
        tail, tip = mid - u * 0.5 * h, mid + u * 0.5 * h
        # "i" beside the tail and "j" beside the head of the same arrow: in a large building
        # every letter stays next to its own member's arrow, not out at a joint shared
        # with other members
        if view in screen:  # a plan / elevation: across the member, in the plane of the view
            nrm = np.zeros(3)
            nrm[axis[view]] = 1.0
            perp = np.cross(nrm, u)
            if np.linalg.norm(perp) < 1e-6:  # seen end-on
                perp = side
            perp = perp / np.linalg.norm(perp)
            sx, sy = perp[screen[view][0]], perp[screen[view][1]]
            grav = "above" if abs(sy) >= abs(sx) else "right"
            if (sy if grav == "above" else sx) < 0:
                perp = -perp
        elif f.type != "Column" and not _is_vertical(model, f):
            perp, grav = (lift if lift[2] >= 0 else -lift), "above"
        else:
            perp, grav = side, "right"
        # anchored just off the member; the letter itself is placed beyond the anchor
        # (above it / to its right), so it never covers the member line
        off = 0.3 * L * perp
        spots += [tail + off, tip + off]
        texts += ["S", "E"]
        gravs += [grav, grav]
        prio += [len(prio) // 2 * 7919 % 1009] * 2  # spread over the model, same for both ends
        hl = min(0.3 * h, 0.9 * L)  # head length
        back = tip - u * hl
        shaft["i"].append((tail, mid))
        shaft["j"].append((mid, back))
        # the head as two crossed triangles: it reads as an arrow head from any view angle
        heads.append((tip, back + side * 0.4 * hl, back - side * 0.4 * hl))
        heads.append((tip, back + lift * 0.4 * hl, back - lift * 0.4 * hl))
    out: List[vtk.vtkProp] = []
    col = {"i": COLORS.get("frame_end_i", (0.10, 0.65, 0.20)),
           "j": COLORS.get("frame_end_j", COLORS.get("axis_1", (0.9, 0.2, 0.2)))}
    # one pixel wider than the widest member line: it stands out without hiding the member
    width = max(gsize("frame_width"), gsize("column_width"), gsize("local_axes_width")) + 1
    for t in ("i", "j"):
        if not shaft[t] and not (t == "j" and heads):
            continue
        coords, lines, polys = [], vtk.vtkCellArray(), vtk.vtkCellArray()
        for q0, q1 in shaft[t]:
            lines.InsertNextCell(2)
            for q in (q0, q1):
                lines.InsertCellPoint(len(coords))
                coords.append(q)
        if t == "j":
            for tri in heads:
                polys.InsertNextCell(3)
                for q in tri:
                    polys.InsertCellPoint(len(coords))
                    coords.append(q)
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points_of(coords))
        poly.SetLines(lines)
        if t == "j":
            poly.SetPolys(polys)
        out.append(_overlay_actor(poly, col[t], width))
    if spots and letters:
        # the letters thin out where they crowd (a large building seen whole: the arrows,
        # green tail to red head, still give every direction) and all come back on zooming
        # in; an i and a j of the same member share a priority, so they stay or go together
        size = max(9, int(round(gsize("local_axes_text")))) + 1
        justify = {"above": ("center", "bottom"), "right": ("left", "center")}
        word = {"i": "S", "j": "E"}  # (the ends are Start / End for the user)
        for t in ("i", "j"):
            for g in ("above", "right"):
                sel = [k for k, x in enumerate(texts) if x == word[t] and gravs[k] == g]
                if not sel:
                    continue
                pri = vtk.vtkFloatArray()
                pri.SetName("priority")
                for k in sel:
                    pri.InsertNextValue(float(prio[k]))
                out.append(_text_labels(_points_of([spots[k] for k in sel]), _strings([word[t]] * len(sel)),
                                        col[t], size, background=True, bold=True, priority=pri,
                                        justify=justify[g]))
    return out


def _overlay_actor(poly: vtk.vtkPolyData, color, width: float) -> vtk.vtkActor2D:
    """Lines / filled polygons given in world coordinates, drawn over the model (an
    overlay: never hidden inside members, slabs or extruded solids)."""
    coord = vtk.vtkCoordinate()
    coord.SetCoordinateSystemToWorld()
    mapper = vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(poly)
    mapper.SetTransformCoordinate(coord)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetLineWidth(width)
    prop.SetDisplayLocationToForeground()
    return actor


def _frame_lines_actor(model: Model, names: Sequence[str], color, width: float,
                       dashed: bool = False) -> vtk.vtkActor:
    coords, lines = [], vtk.vtkCellArray()
    for k, n in enumerate(names):
        f = model.frames[n]
        coords.append(model.points[f.point_i].xyz)
        coords.append(model.points[f.point_j].xyz)
        lines.InsertNextCell(2)
        lines.InsertCellPoint(2 * k)
        lines.InsertCellPoint(2 * k + 1)
    if dashed:
        return _dashed_lines_actor(model, coords, color, width)
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(np.array(coords)))
    poly.SetLines(lines)
    return _actor_from_polydata(poly, color, width, lighting=False)


def _tube_actor(model: Model, names: Sequence[str], color) -> vtk.vtkActor:
    """Frames without section dimensions in the extruded view: tubes."""
    coords, lines = [], vtk.vtkCellArray()
    for k, n in enumerate(names):
        f = model.frames[n]
        coords += [model.points[f.point_i].xyz, model.points[f.point_j].xyz]
        lines.InsertNextCell(2)
        lines.InsertCellPoint(2 * k)
        lines.InsertCellPoint(2 * k + 1)
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(np.array(coords, float)))
    poly.SetLines(lines)
    tube = vtk.vtkTubeFilter()
    tube.SetInputData(poly)
    tube.SetNumberOfSides(8)
    tube.SetRadius(_tube_radius(model))
    tube.Update()
    return _actor_from_polydata(tube.GetOutput(), color)


def _tube_radius(model: Model) -> float:
    """Base size of the 3-D symbols (supports, springs, plain tubes): a fraction of
    the model size, but never more than a fraction of a typical member, so a tall
    building does not get supports metres across.  Small models are unchanged."""
    ext = model_extent(model)
    r = ext * 0.004
    typ = typical_member_length(model)
    if typ > 0:
        r = min(r, typ * 0.02)
    return max(r, 1e-3)


# Sizes of the whole model (extent, typical member length) are asked for once per
# symbol / highlighted area while a picture is built; each walks every point or frame.
# While a build_* function runs the model does not change, so they are computed once
# per build (Select All of a large model went from minutes to seconds).
_MODEL_MEMO: Optional[dict] = None
_MODEL_MEMO_DEPTH = 0


def _memo_model(fn):
    """Decorator of the build_* functions: model-wide sizes are computed once per call."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _MODEL_MEMO, _MODEL_MEMO_DEPTH
        if _MODEL_MEMO_DEPTH == 0:
            _MODEL_MEMO = {}
        _MODEL_MEMO_DEPTH += 1
        try:
            return fn(*args, **kwargs)
        finally:
            _MODEL_MEMO_DEPTH -= 1
            if _MODEL_MEMO_DEPTH == 0:
                _MODEL_MEMO = None
    return wrapper


def _memoized(name: str, model: Model, compute):
    memo = _MODEL_MEMO
    if memo is None:
        return compute()
    key = (name, id(model))
    if key not in memo:
        memo[key] = compute()
    return memo[key]


def typical_member_length(model: Model) -> float:
    """Median length of the frame objects (0 if none)."""
    def compute():
        if not model.frames:
            return 0.0
        P = model.points
        a = np.array([P[f.point_i].xyz for f in model.frames.values()], float)
        b = np.array([P[f.point_j].xyz for f in model.frames.values()], float)
        L = np.linalg.norm(b - a, axis=1)
        L = L[L > 1e-9]
        return float(np.median(L)) if len(L) else 0.0
    return _memoized("typical", model, compute)


def model_extent(model: Model) -> float:
    def compute():
        if not model.points:
            return 10.0
        xyz = np.array([p.xyz for p in model.points.values()])
        return float(np.max(xyz.max(axis=0) - xyz.min(axis=0)) or 1.0)
    return _memoized("extent", model, compute)


def _grid_extent(model: Model):
    """(xs, ys, x0, x1, y0, y1, ext): the global ordinates of the Cartesian systems along
    the axes, the box of the grid points of every system and the run-past distance of
    the lines (None without a grid)."""
    from ..model.grids import grid_geometry
    from .tools import grid_ordinates
    geo = grid_geometry(model)
    if not geo.points and not geo.lines:
        return None
    xs, ys = grid_ordinates(model)
    pts = geo.points or [p for a, b, _, _ in geo.lines for p in (a, b)]
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    return xs, ys, x0, x1, y0, y1, geo.ext


def _bubble_radius(model: Model) -> float:
    """Radius of the grid bubbles (model units): 2 % of the grid's size x the user's factor."""
    g = _grid_extent(model)
    span = max(g[3] - g[2], g[5] - g[4], g[6] * 10) if g is not None else 10.0
    return 0.02 * span * gsize("bubble_size")


def bubble_actor(items, e1, e2, radius: float, color) -> Optional[vtk.vtkActor]:
    """CAD grid bubbles: a circle with the grid name inside, drawn in the plane
    (e1, e2) - the plan for plans and 3D, the elevation plane for elevations.
    ``items``: (centre xyz, text, leader start xyz or None)."""
    if not items:
        return None
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    app = vtk.vtkAppendPolyData()
    n = 40
    for c, text, lead in items:
        c = np.asarray(c, float)
        ring = vtk.vtkPolyData()
        P = [c + radius * (math.cos(2 * math.pi * k / n) * e1 + math.sin(2 * math.pi * k / n) * e2)
             for k in range(n)]
        ring.SetPoints(_points(np.array(P)))
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(n + 1)
        for k in range(n + 1):
            cells.InsertCellPoint(k % n)
        if lead is not None:  # a short line from the end of the grid line to the bubble
            q = np.asarray(lead, float)
            d = c - q
            L = float(np.linalg.norm(d))
            if L > radius * 1.02:
                ring.GetPoints().InsertNextPoint(*q)
                ring.GetPoints().InsertNextPoint(*(c - d / L * radius))
                cells.InsertNextCell(2)
                cells.InsertCellPoint(n)
                cells.InsertCellPoint(n + 1)
        ring.SetLines(cells)
        app.AddInputData(ring)
        # the name: polygon text, centred, as large as fits in the circle
        vt = vtk.vtkVectorText()
        vt.SetText(str(text))
        vt.Update()
        b = vt.GetOutput().GetBounds()
        w, h = max(b[1] - b[0], 1e-9), max(b[3] - b[2], 1e-9)
        sc = min(1.05 * radius / h, 1.45 * radius / w)
        cx, cy = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
        out = vtk.vtkPolyData()
        out.DeepCopy(vt.GetOutput())
        pts = out.GetPoints()
        for k in range(pts.GetNumberOfPoints()):
            x, y, _ = pts.GetPoint(k)
            pts.SetPoint(k, *(c + sc * ((x - cx) * e1 + (y - cy) * e2)))
        app.AddInputData(out)
    app.Update()
    actor = _actor_from_polydata(app.GetOutput(), color, 1.6, lighting=False)
    return actor


def build_grid_bubbles(model: Model, story: Optional[str] = None, z: Optional[float] = None) -> vtk.vtkProp:
    """Grid bubbles (A, B, ... / 1, 2, ... in circles) at the line ends of every grid
    system, at the shown story or at elevation ``z`` (3D windows: the base level by
    default).  Size and distance from the grid: Options > Graphics sizes."""
    from ..model.grids import grid_geometry
    items = []
    r = _bubble_radius(model)
    if model.grid_lines and model.stories:
        if story and story in model.stories:
            z = model.stories[story].elevation
        elif z is None:
            z = min(s.elevation for s in model.stories.values())
        off = r * (1.0 + 0.6 * gsize("bubble_gap"))
        for end, d, name in grid_geometry(model).bubbles:
            items.append(((end[0] + d[0] * off, end[1] + d[1] * off, z), name, (end[0], end[1], z)))
    actor = bubble_actor(items, (1, 0, 0), (0, 1, 0), r, COLORS["grid_text"])
    if actor is None:
        actor = vtk.vtkActor2D()
    return actor


def build_grid_dimensions(model: Model, z: float, x_side: str = "top", y_side: str = "left") -> List[vtk.vtkProp]:
    """Dimension chains of the Cartesian grid systems in a plan (Display > Grid dimensions,
    always in Grid Mode): the X spacings at the top (``x_side`` "top" | "bottom" | "both"),
    the Y spacings at the left (``y_side`` "left" | "right" | "both"), ticks at the lines,
    the overall size further out.  At the top and left - where the grid bubbles are - the
    chains lie between the grid and its bubbles, as on a drawing.  Values in the display
    length unit."""
    from ..model.grids import grid_geometry, to_global, CYLINDRICAL
    if not model.grid_lines:
        return []
    geo = grid_geometry(model)
    ext = geo.ext
    try:
        from ..display_units import DisplayUnits
        f = DisplayUnits.of(model).factor("coordinates")
    except Exception:  # noqa: BLE001
        f = 1.0
    coords = []
    labels: dict = {}  # how a label sits from its point -> [(point, text)]
    lines = vtk.vtkCellArray()

    def seg(a, b):
        n = len(coords)
        coords.extend([(a[0], a[1], z), (b[0], b[1], z)])
        lines.InsertNextCell(2)
        lines.InsertCellPoint(n)
        lines.InsertCellPoint(n + 1)
    tick = 0.12 * ext
    xs_side = {"top": ("top",), "bottom": ("bottom",), "both": ("top", "bottom")}.get(x_side, ("top",))
    ys_side = {"left": ("left",), "right": ("right",), "both": ("left", "right")}.get(y_side, ("left",))
    for name, gs in model.grid_systems.items():
        if gs.type == CYLINDRICAL:
            continue
        mine = [g for g in model.grid_lines if (g.system or "G1") == name and getattr(g, "visible", True)]
        xs = sorted({g.ordinate for g in mine if g.direction == "X"})
        ys = sorted({g.ordinate for g in mine if g.direction == "Y"})
        if not xs and not ys:
            continue
        u0, u1 = (xs[0], xs[-1]) if xs else (0.0, 0.0)
        v0, v1 = (ys[0], ys[-1]) if ys else (0.0, 0.0)
        c, s_ = math.cos(math.radians(gs.rotation or 0.0)), math.sin(math.radians(gs.rotation or 0.0))
        diag = ((c - s_) * tick * 0.5, (s_ + c) * tick * 0.5)  # 45 degree tick

        def chain(vals, side, off):
            # the line of the chain at ``off`` past the grid on ``side``; its values written
            # on the side of the grid, but at the top above the line (as read on a drawing)
            just = None
            if side == "bottom":
                P = lambda t: to_global(gs, t, v0 - off)  # noqa: E731
                T = lambda t: to_global(gs, t, v0 - off + 0.2 * ext)  # noqa: E731
            elif side == "top":  # (above the line)
                P = lambda t: to_global(gs, t, v1 + off)  # noqa: E731
                T = lambda t: to_global(gs, t, v1 + off + 0.04 * ext)  # noqa: E731
                just = ("center", "bottom")
            elif side == "right":
                P = lambda t: to_global(gs, u1 + off, t)  # noqa: E731
                T = lambda t: to_global(gs, u1 + off - 0.2 * ext, t)  # noqa: E731
            else:  # left: ending just left of the line
                P = lambda t: to_global(gs, u0 - off, t)  # noqa: E731
                T = lambda t: to_global(gs, u0 - off - 0.04 * ext, t)  # noqa: E731
                just = ("right", "center")
            seg(P(vals[0]), P(vals[-1]))
            for t in vals:
                q = P(t)
                seg((q[0] - diag[0], q[1] - diag[1]), (q[0] + diag[0], q[1] + diag[1]))
            for a, b in zip(vals, vals[1:]):
                lift = T(0.5 * (a + b))
                labels.setdefault(just, []).append(((lift[0], lift[1], z), f"{(b - a) * f:.6g}"))
        for vals, sides in ((xs, xs_side), (ys, ys_side)):
            if len(vals) < 2:
                continue
            for side in sides:
                # (top / left: inside the run of the lines past the grid, short of the bubbles)
                near, far = (0.7 * ext, 1.3 * ext) if side in ("bottom", "right") else \
                    ((0.3, 0.62) if side == "top" else (0.2, 0.75))
                if side in ("top", "left"):
                    near, far = near * ext, far * ext
                chain(vals, side, near)
                if len(vals) > 2:
                    chain([vals[0], vals[-1]], side, far)
    if not coords:
        return []
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(np.array(coords, float)))
    poly.SetLines(lines)
    col = COLORS["grid_text"]
    out = [_actor_from_polydata(poly, col, 1.0, lighting=False)]
    for just, items in labels.items():
        pts = vtk.vtkPoints()
        arr = vtk.vtkStringArray()
        arr.SetName("labels")
        for q, t in items:
            pts.InsertNextPoint(*q)
            arr.InsertNextValue(t)
        out.append(_text_labels(pts, arr, col, _text_pt(0), justify=just))
    return out


def build_grid_actor(model: Model, story: Optional[str] = None,
                     levels: Optional[Sequence[float]] = None) -> Optional[vtk.vtkActor]:
    """The grid lines of every grid system (lines, and the circles / arcs of
    cylindrical systems) at the story, the given levels, or every story."""
    from ..model.grids import grid_geometry
    if not model.grid_lines or not model.stories:
        return None
    geo = grid_geometry(model)
    polys = geo.polylines()
    if not polys:
        return None
    if story and story in model.stories:
        zs = [model.stories[story].elevation]
    elif levels is not None:
        zs = list(levels)
    else:
        zs = [s.elevation for s in model.stories.values()]
    coords, lines = [], vtk.vtkCellArray()
    for z in zs:
        for poly in polys:
            for a, b in zip(poly, poly[1:]):
                k = len(coords)
                coords += [(a[0], a[1], z), (b[0], b[1], z)]
                lines.InsertNextCell(2)
                lines.InsertCellPoint(k)
                lines.InsertCellPoint(k + 1)
    if not coords:
        return None
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(np.array(coords, float)))
    poly.SetLines(lines)
    actor = _actor_from_polydata(poly, COLORS["grid"], gsize("grid_width"), opacity=gopacity("grid_lines") * 0.83,
                                 lighting=False)
    actor.GetProperty().SetLineStipplePattern(0xF0F0)
    return actor


def build_vertical_grid_actor(model: Model) -> Optional[vtk.vtkActor]:
    """3D windows: a vertical line at every grid intersection, from the lowest to
    the highest level - the "column lines" that tie the base grid to the stories
    above (like the ETABS 3D view)."""
    g = _grid_extent(model)
    if g is None:
        return None
    zs = sorted({z for _, z in model.levels()}) or sorted({s.elevation for s in model.stories.values()})
    if len(zs) < 2:
        return None
    from .tools import grid_intersections
    ext = g[6]
    e = 0.5 * ext  # past the base and the roof: visible where a column stands on the line too
    z0, z1 = zs[0] - e, zs[-1] + e
    coords = [(x, y, z) for x, y in grid_intersections(model) for z in (z0, z1)]
    if not coords:
        return None
    lines = vtk.vtkCellArray()
    for k in range(len(coords) // 2):
        lines.InsertNextCell(2)
        lines.InsertCellPoint(2 * k)
        lines.InsertCellPoint(2 * k + 1)
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(np.array(coords, float)))
    poly.SetLines(lines)
    actor = _actor_from_polydata(poly, COLORS["grid"], gsize("grid_width"), opacity=gopacity("grid_lines") * 0.75,
                                 lighting=False)
    actor.GetProperty().SetLineStipplePattern(0xFF00)
    return actor


def build_story_labels_3d(model: Model, levels: Sequence[float]) -> Optional[vtk.vtkProp]:
    """3D windows: the story names at the corner of the grid of each level."""
    g = _grid_extent(model)
    if g is None or not model.stories:
        return None
    xs, ys, x0, x1, y0, y1, ext = g
    by_z = {}
    for st in model.stories.values():
        by_z.setdefault(round(st.elevation, 9), st.name)
    pts = vtk.vtkPoints()
    texts = vtk.vtkStringArray()
    texts.SetName("labels")
    for z in levels:
        name = by_z.get(round(z, 9))
        if name is None:
            continue
        pts.InsertNextPoint(x1 + 0.4 * ext, y0 - 0.4 * ext, z)
        texts.InsertNextValue(name)
    if pts.GetNumberOfPoints() == 0:
        return None
    return _text_labels(pts, texts, COLORS["grid_text"], _text_pt(2))


def build_label_actor(model: Model, frames: Optional[set] = None, labels_on: bool = True,
                      sections: bool = False, clip=None) -> vtk.vtkProp:
    """Frame labels and / or section names at member mid-points (2D text) - with ``clip``
    (a 3D Cut) at the middle of the part of the member that is seen."""
    pts = vtk.vtkPoints()
    labels = vtk.vtkStringArray()
    labels.SetName("labels")
    for f in model.frames.values():
        if frames is not None and f.name not in frames:
            continue
        a, b = model.points[f.point_i].xyz, model.points[f.point_j].xyz
        if clip is not None:
            seen = clip.seg(a, b)
            if seen is None:
                continue
            a, b = seen
        pts.InsertNextPoint((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)
        parts = ([f.label or f.name] if labels_on else []) + ([f.section] if sections else [])
        labels.InsertNextValue(" / ".join(parts))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.GetPointData().AddArray(labels)
    hier = vtk.vtkPointSetToLabelHierarchy()
    hier.SetInputData(poly)
    hier.SetLabelArrayName("labels")
    hier.GetTextProperty().SetColor(*COLORS["text"])
    hier.GetTextProperty().SetFontSize(_text_pt(1))
    mapper = vtk.vtkLabelPlacementMapper()
    mapper.SetInputConnection(hier.GetOutputPort())
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    return actor


REBAR_LOCKED_COLOR = (0.12, 0.47, 0.71)  # locked: checked with its bars
REBAR_UNLOCKED_COLOR = (0.85, 0.37, 0.01)  # unlocked: designed anew
REBAR_NONE_COLOR = (0.50, 0.50, 0.50)  # a concrete member with no rebar set
NO_REBAR_SET = "N.A"


def untagged_text(model: Model, frame, r) -> str:
    """What a member with bars but no tag yet is labelled with: its bars - a column "8-DB20",
    a beam its midspan top / bottom bars "T 2-DB16, B 3-DB20" (it read just "rebar", which
    said nothing - 13 Dec 2026).  "no tag" when the bars cannot be put in a few words."""
    try:
        if frame.type == "Column":
            sec = model.frame_sections.get(frame.section)
            circ = (getattr(sec, "shape", "") or "").lower().startswith("circ")
            from ..model.reinforcement import column_bar_counts, column_bars_text
            return column_bars_text(r, circ) if r.bar_size and column_bar_counts(r, circ) else "no tag"
        z = r.zones.get("mid") or next(iter(r.zones.values()))
        top, bot = z.top_text(), z.bottom_text()
        return ", ".join(t for t in (f"T {top}" if top else "", f"B {bot}" if bot else "") if t) or "no tag"
    except Exception:
        return "no tag"


def build_rebar_set_labels(model: Model, frames: Optional[set] = None, clip=None,
                           none: bool = True) -> Dict[str, vtk.vtkProp]:
    """The rebar set of each concrete beam / column (its tag after it; a beam with its own bars:
    its tag, or its bars without one), at a third of the member
    (clear of the frame labels at the middle): locked sets blue, unlocked ones (bars kept aside,
    to be designed) orange, a concrete member with no set "N.A" in grey (``none`` False: not
    labelled).  {"rebar_locked":
    actor, "rebar_unlocked": actor, "rebar_none": actor} - those with labels."""
    from ..model.reinforcement import is_concrete_frame
    design = model.design
    out = {}
    pos = {True: [], False: [], None: []}
    txt = {True: [], False: [], None: []}
    for f in model.frames.values():
        if f.type not in ("Beam", "Column") or (frames is not None and f.name not in frames):
            continue
        own = getattr(f, "rebar", None) if f.type in ("Beam", "Column") else None  # (a member's own bars)
        table = design.column_reinforcement if f.type == "Column" else design.beam_reinforcement
        r = own if own is not None else (table.get(f.reinforcement) if f.reinforcement else None)
        if r is None and not is_concrete_frame(model, f.name):
            continue  # (steel and other members carry no rebar set: no label)
        a, b = model.points[f.point_i].xyz, model.points[f.point_j].xyz
        if clip is not None:
            seen = clip.seg(a, b)
            if seen is None:
                continue
            a, b = seen
        k = None if r is None else bool(r.locked)
        if r is None and not none:
            continue  # (View > Set Display Options: "N.A where no rebar" off)
        pos[k].append(tuple(a[i] + (b[i] - a[i]) / 3.0 for i in range(3)))
        if r is None:
            txt[k].append(NO_REBAR_SET)
        elif own is not None:  # (a member's own bars: its tag - or, with no tag yet, its bars)
            txt[k].append((r.label or untagged_text(model, f, r)) + ("" if r.locked else " [u]"))
        else:
            txt[k].append(f.reinforcement + (f" ({r.label})" if r.label else "") + ("" if r.locked else " [u]"))
    for k, key, col in ((True, "rebar_locked", REBAR_LOCKED_COLOR), (False, "rebar_unlocked", REBAR_UNLOCKED_COLOR),
                        (None, "rebar_none", REBAR_NONE_COLOR)):
        if pos[k]:
            out[key] = _text_labels(_points_of(pos[k]), _strings(txt[k]), col, _text_pt(0), bold=k is not None)
    return out


# ----------------------------------------------------------------------------
# Results overlays
# ----------------------------------------------------------------------------
def build_deformed_actor(model: Model, results, case: str, scale: Optional[float] = None,
                         mode: Optional[int] = None, frames: Optional[set] = None,
                         areas: Optional[set] = None) -> Tuple[vtk.vtkActor, float]:
    """Deformed shape as scaled straight lines (frames) and polygons (areas)."""
    disp = _displacement_field(model, results, case, mode)
    ext = model_extent(model)
    dmax = float(np.max(np.abs(disp[:, :3]))) if len(disp) else 0.0
    if scale is None:
        scale = (0.08 * ext / dmax) if dmax > 0 else 1.0
    names = list(model.points)
    index = {n: k for k, n in enumerate(names)}
    xyz = np.array([model.points[n].xyz for n in names]) + scale * disp[:, :3]
    lines = vtk.vtkCellArray()
    for f in model.frames.values():
        if frames is not None and f.name not in frames:
            continue
        lines.InsertNextCell(2)
        lines.InsertCellPoint(index[f.point_i])
        lines.InsertCellPoint(index[f.point_j])
    polys = vtk.vtkCellArray()
    for a in model.areas.values():
        if areas is not None and a.name not in areas:
            continue
        polys.InsertNextCell(len(a.points))
        for p in a.points:
            polys.InsertCellPoint(index[p])
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(xyz))
    poly.SetLines(lines)
    poly.SetPolys(polys)
    actor = _actor_from_polydata(poly, COLORS["deformed"], gsize("deformed_width"), opacity=0.9, lighting=False)
    actor.GetProperty().SetRepresentationToWireframe()
    return actor, scale


# ---------------------------------------------------------------------------
# Deformed / mode shape: what depends only on the analysis mesh and on the
# objects a window shows (connectivity, frame sample points, Hermite basis) is
# prepared once and reused; a new case / mode only evaluates arrays.
# ---------------------------------------------------------------------------
class _MeshArrays:
    """Read-only arrays of an analysis mesh for drawing (one per mesh)."""

    _serial = 0

    def __init__(self, am):
        _MeshArrays._serial += 1
        self.serial = _MeshArrays._serial  # cache key part (an id() can be reused)
        self.X = am.coords().astype(float) if am.nodes else np.zeros((0, 3))
        sh = am.shells
        self.sh_len = np.array([len(s.nodes) for s in sh], dtype=np.int64)
        self.sh_conn = np.array([n for s in sh for n in s.nodes], dtype=np.int64)
        self.sh_off = np.concatenate([[0], np.cumsum(self.sh_len)]).astype(np.int64)
        self.sh_obj = [s.object for s in sh]
        fr = am.frames
        self.fr_i = np.array([f.node_i for f in fr], dtype=np.int64)
        self.fr_j = np.array([f.node_j for f in fr], dtype=np.int64)
        self.fr_obj = [f.object for f in fr]
        self.fr_hinged = np.array([bool(np.any(f.releases_i[3:]) or np.any(f.releases_j[3:])) for f in fr], bool)
        # every node of the drawn elements: the colour range is the whole model's
        self.every = np.unique(np.concatenate([self.sh_conn, self.fr_i, self.fr_j]).astype(np.int64))
        self.by_obj: Dict[str, List[int]] = {}
        for k, f in enumerate(fr):
            self.by_obj.setdefault(f.object, []).append(k)


_MESH_CACHE: "OrderedDict" = None
_PLAN_CACHE: "OrderedDict" = None
PLAN_CACHE_ITEMS = 12  # deformed-shape plans kept (a few windows x a few view sets) ...
PLAN_CACHE_BYTES = 96 * 2 ** 20  # ... within this many bytes (a whole 21-storey model: ~15 MB)


def _mesh_arrays(am) -> _MeshArrays:
    global _MESH_CACHE
    import weakref
    from collections import OrderedDict
    if _MESH_CACHE is None:
        _MESH_CACHE = OrderedDict()
    hit = _MESH_CACHE.get(id(am))
    if hit is not None and hit[0]() is am:
        return hit[1]
    arrays = _MeshArrays(am)
    _MESH_CACHE[id(am)] = (weakref.ref(am), arrays)
    while len(_MESH_CACHE) > 2:  # the current analysis (and the one before)
        _MESH_CACHE.popitem(last=False)
    return arrays


def _set_key(names):
    return None if names is None else frozenset(names)


class _DeformedPlan:
    """Topology and frame sampling of a deformed-shape view: the shells and the
    frame elements of the objects shown, the used nodes, the sample fractions
    along each frame element and their cubic Hermite (or linear, hinged) basis."""

    def __init__(self, model: Model, am, M: _MeshArrays, Lf: float, frames, areas, shells: bool, releases: bool):
        self.ext = model_extent(model)
        self.X0 = M.X / Lf
        if shells:
            sh = np.array([k for k, o in enumerate(M.sh_obj) if areas is None or o in areas], dtype=np.int64)
        else:
            sh = np.zeros(0, dtype=np.int64)
        fr = np.array([k for k, o in enumerate(M.fr_obj) if frames is None or o in frames], dtype=np.int64)
        self.sh, self.fr = sh, fr
        pick = np.zeros(len(M.sh_len), bool)
        pick[sh] = True
        sh_nodes = M.sh_conn[np.repeat(pick, M.sh_len)]  # in element order (sh ascending)
        self.used = np.unique(np.concatenate([sh_nodes, M.fr_i[fr], M.fr_j[fr]]).astype(np.int64))
        # shells: connectivity in the used-node numbering
        self.sh_conn = np.searchsorted(self.used, sh_nodes).astype(np.int64)
        self.sh_off = np.concatenate([[0], np.cumsum(M.sh_len[sh])]).astype(np.int64)
        # frames: elements of positive length, sampled every ``ext / 80`` (at most 10 parts)
        I, J = M.fr_i[fr], M.fr_j[fr]
        A, B = self.X0[I], self.X0[J]
        L = np.linalg.norm(B - A, axis=1)
        ok = L > 0
        self.fe = fr[ok]  # analysis frame element index of each drawn member piece
        self.I, self.J, A, B, L = I[ok], J[ok], A[ok], B[ok], L[ok]
        self.L = L
        self.E = (B - A) / L[:, None] if len(L) else np.zeros((0, 3))
        self.hinged = M.fr_hinged[self.fe]
        seg = max(self.ext / 80.0, 1e-9)
        n = np.minimum(10, np.maximum(1, np.ceil(L / seg))).astype(np.int64)
        self.n = n
        self.el = np.repeat(np.arange(len(L), dtype=np.int64), n + 1)
        start = np.concatenate([[0], np.cumsum(n + 1)[:-1]]).astype(np.int64)
        self.start = start
        self.x = (np.arange(len(self.el), dtype=np.int64) - start[self.el]) / n[self.el] if len(L) else np.zeros(0)
        self.H = self._basis(self.x, self.hinged[self.el])
        self.base = A[self.el] + self.x[:, None] * (B - A)[self.el]
        # pin symbols: same place along the member as undeformed, riding on the curve
        self.ring_el = np.zeros(0, np.int64)
        self.ring_x = np.zeros(0)
        if releases and len(self.fe):
            pos = {int(e): k for k, e in enumerate(self.fe)}
            shown = set(int(k) for k in fr)
            rel, rx = [], []
            for name in dict.fromkeys(M.fr_obj[k] for k in fr):
                obj = model.frames.get(name)
                if obj is None:
                    continue
                els = [k for k in M.by_obj.get(name, []) if k in shown]
                ends = [t for t, r in ((RELEASE_RING_AT, obj.releases_i), (1.0 - RELEASE_RING_AT, obj.releases_j))
                        if any(r[1:3]) or any(r[3:])]
                for t in ends:
                    k = next((k for k in els if am.frames[k].rel_start - 1e-9 <= t <= am.frames[k].rel_end + 1e-9),
                             None)
                    if k is None or k not in pos:
                        continue
                    f = am.frames[k]
                    span = max(f.rel_end - f.rel_start, 1e-12)
                    rel.append(pos[k])
                    rx.append(min(max((t - f.rel_start) / span, 0.0), 1.0))
            self.ring_el = np.array(rel, dtype=np.int64)
            self.ring_x = np.array(rx, float)
        self.ring_H = self._basis(self.ring_x, self.hinged[self.ring_el])
        self.ring_base = (self.X0[self.I[self.ring_el]] + self.ring_x[:, None]
                          * (self.X0[self.J[self.ring_el]] - self.X0[self.I[self.ring_el]]))
        for a in vars(self).values():
            if isinstance(a, np.ndarray):
                a.setflags(write=False)
        self.nbytes = sum(a.nbytes for a in vars(self).values() if isinstance(a, np.ndarray))

    @staticmethod
    def _basis(x, hinged):
        x2, x3 = x * x, x ** 3
        H = np.stack([1 - 3 * x2 + 2 * x3, x - 2 * x2 + x3, 3 * x2 - 2 * x3, -x2 + x3], axis=1) if len(x) \
            else np.zeros((0, 4))
        if np.any(hinged):
            xh = x[hinged]
            H[hinged] = np.stack([1 - xh, np.zeros_like(xh), xh, np.zeros_like(xh)], axis=1)
        return H

    def deflection(self, D: np.ndarray, el: np.ndarray, x: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Displacement of the member pieces ``el`` at fractions ``x`` (cubic Hermite
        from the end translations and rotations; straight between hinges)."""
        if not len(el):
            return np.zeros((0, 3))
        E, L = self.E, self.L
        di, dj = D[self.I, :3], D[self.J, :3]
        ri = np.cross(D[self.I, 3:6], E) * L[:, None]
        rj = np.cross(D[self.J, 3:6], E) * L[:, None]
        ri[self.hinged] = 0.0
        rj[self.hinged] = 0.0
        ai = np.einsum("ij,ij->i", di, E)
        aj = np.einsum("ij,ij->i", dj, E)
        ti, tj = di - ai[:, None] * E, dj - aj[:, None] * E
        return (((1 - x) * ai[el] + x * aj[el])[:, None] * E[el] + H[:, 0:1] * ti[el] + H[:, 1:2] * ri[el]
                + H[:, 2:3] * tj[el] + H[:, 3:4] * rj[el])


def _deformed_plan(model: Model, results, frames, areas, shells: bool, releases: bool) -> _DeformedPlan:
    global _PLAN_CACHE
    from collections import OrderedDict
    if _PLAN_CACHE is None:
        _PLAN_CACHE = OrderedDict()
    am = results.am
    M = _mesh_arrays(am)
    Lf = results.U.factor("length")
    key = (M.serial, Lf, model_extent(model), _set_key(frames), _set_key(areas), bool(shells), bool(releases))
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        _PLAN_CACHE.move_to_end(key)
        return plan
    plan = _DeformedPlan(model, am, M, Lf, frames, areas, shells, releases)
    _PLAN_CACHE[key] = plan
    while len(_PLAN_CACHE) > 1 and (len(_PLAN_CACHE) > PLAN_CACHE_ITEMS
                                    or sum(p.nbytes for p in _PLAN_CACHE.values()) > PLAN_CACHE_BYTES):
        _PLAN_CACHE.popitem(last=False)  # least recently used first
    return plan


def _cells(offsets: np.ndarray, conn: np.ndarray) -> vtk.vtkCellArray:
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_support.numpy_to_vtkIdTypeArray(np.ascontiguousarray(offsets, dtype=np.int64), deep=True),
                  numpy_support.numpy_to_vtkIdTypeArray(np.ascontiguousarray(conn, dtype=np.int64), deep=True))
    return cells


def _float_scalars(values, name: str):
    arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(np.asarray(values, float), dtype=np.float32), deep=True)
    arr.SetName(name)
    return arr


def build_deformed_mesh_actors(model: Model, results, case: str, mode: Optional[int] = None,
                               frames: Optional[set] = None, areas: Optional[set] = None,
                               shells: bool = True, extruded: bool = False,
                               releases: bool = False) -> Tuple[List[vtk.vtkProp], float]:
    """Deformed shape of the analysis mesh coloured by the displacement (ETABS
    style): shell elements as surfaces, frame elements as lines, with a colour
    scale.  A slab sagging between its beams shows, not only the object corners.
    Same scale as :func:`build_deformed_actor`.  Returns (actors, scale)."""
    am = results.am
    if mode is not None:
        D = np.asarray(results.mode_shape(case, mode, normalize="max"), float)
        title = f"Mode {mode}\ndisplacement"
        fac = 1.0
    else:
        D = np.asarray(_shown_displacements(results, case), float)
        fac, unit = display_length(model)
        # (a spectrum, a time history: the resultant of extremes that do not occur together)
        title = f"Displacement{', upper bound' if displacement_is_bound(results, case) else ''}\n[{unit}]"
    if not len(D):
        return [], 1.0
    plan = _deformed_plan(model, results, frames, areas, shells, releases)
    M = _mesh_arrays(am)
    U3 = D[:, :3]
    mag = np.linalg.norm(U3, axis=1)
    ext = plan.ext
    dmax = float(np.max(np.abs(U3)))
    scale = (0.08 * ext / dmax) if dmax > 0 else 1.0
    used = plan.used
    if not len(used):
        return [], scale
    X = plan.X0 + scale * U3
    vals = mag[used] * fac
    # one colour scale in every window (a plan of one story and the 3-D view):
    # the range of the whole model, not of the objects this window shows
    vmax = float(mag[M.every].max()) * fac if len(M.every) else float(vals.max())
    # frames: cubic (Hermite) deflected shape from the end translations and
    # rotations, so members bend and tilt with the joints (straight if released)
    d = plan.deflection(D, plan.el, plan.x, plan.H)
    ring_d = plan.deflection(D, plan.ring_el, plan.ring_x, plan.ring_H) if len(plan.ring_el) else np.zeros((0, 3))
    switches = {}
    if mode is None and _is_envelope_of_cases(model, results, case):
        # An Envelope of cases: each joint has the displacement of the item that moves it most.
        # Between the joints the shape of each item is made apart and every station takes the
        # item that moves it most - the two ends' vectors may be of different items, and one
        # curve through them is no item's shape (R01: 0 at midspan for +9.5 / -9.5 mm).
        d, ring_d, size, ring_size = None, None, None, None
        # Keep just the two neighbouring vectors of each winning event. They
        # let us end both curves at a switch without a diagonal between events.
        winner = np.zeros(len(plan.el), dtype=np.int64)
        for index, E in enumerate(results.shown_displacement_events(case)):
            E = np.asarray(E, float)
            de = plan.deflection(E, plan.el, plan.x, plan.H)
            ne = np.linalg.norm(de, axis=1)
            if d is None:
                d, size = de, ne
                prev_d, next_d = np.roll(de, 1, axis=0), np.roll(de, -1, axis=0)
            else:
                take = ne > size
                winner[take] = index
                prev_d[take] = np.roll(de, 1, axis=0)[take]
                next_d[take] = np.roll(de, -1, axis=0)[take]
                d[take] = de[take]
                size = np.maximum(size, ne)
            if len(plan.ring_el):
                re_ = plan.deflection(E, plan.ring_el, plan.ring_x, plan.ring_H)
                rn = np.linalg.norm(re_, axis=1)
                if ring_d is None:
                    ring_d, ring_size = re_, rn
                else:
                    take = rn > ring_size
                    ring_d[take] = re_[take]
                    ring_size = np.maximum(ring_size, rn)
        if ring_d is None:
            ring_d = np.zeros((0, 3))
        for i in np.flatnonzero((winner[1:] != winner[:-1]) & (plan.el[1:] == plan.el[:-1])):
            # The intersection of the two piecewise linear magnitude plots.
            # At a tie there are two valid shapes, one from each event.
            j = i + 1
            a = max(0., size[i] - np.linalg.norm(prev_d[j]))
            b = max(0., size[j] - np.linalg.norm(next_d[i]))
            t = a / (a + b) if a + b else 0.5
            base = (1 - t) * plan.base[i] + t * plan.base[j]
            spans = []
            for u, v, end, first in ((d[i], next_d[i], i, True), (prev_d[j], d[j], j, False)):
                if (first and t == 0) or (not first and t == 1):
                    continue
                delta = (1 - t) * u + t * v
                xyz = np.array([plan.base[end] + scale * d[end], base + scale * delta])
                values = np.array([size[end], (1 - t) * np.linalg.norm(u) + t * np.linalg.norm(v)]) * fac
                spans.append((xyz, values) if first else (xyz[::-1], values[::-1]))
            switches[i] = spans
    FP = plan.base + scale * d
    FV = np.linalg.norm(d, axis=1) * fac
    ring_pts = plan.ring_base + scale * ring_d if len(plan.ring_el) else np.zeros((0, 3))
    if len(FV):
        vmax = max(vmax, float(FV.max()))
    lut, (vmin, vmax), step = result_lut(0.0, vmax or 1e-12)
    actors: List[vtk.vtkProp] = []
    if mode is None and len(used):
        # where the largest value of what this window shows is, and what it comes from: a label
        # on it (P-F - the colour alone names neither the place, the event nor the sign)
        try:
            top = int(used[int(np.argmax(mag[used]))])
            tr = results.displacement_trace(case, node=top, step=shown_step(results, case))
            said = f"max {tr['value'] * fac:.4g} {unit}" + (f" - {tr['chain'][-1]}" if len(tr["chain"]) > 1 else "") + \
                (" - upper bound" if tr["bound"] else "")
            mp, mt = vtk.vtkPoints(), vtk.vtkStringArray()
            mp.InsertNextPoint(*[float(v) for v in X[top]])
            mt.InsertNextValue(said)
            marker = _text_labels(mp, mt, COLORS["text"], _text_pt(0), background=True)
            marker.trace_text = said  # (for the tests and whoever asks what the label says)
        except Exception:  # (a label must never take the picture away)
            marker = None
    else:
        marker = None
    line_off = np.concatenate([[0], np.cumsum(plan.n + 1)]).astype(np.int64)
    if extruded:  # real sections bending with the joints, shells with their thickness
        from .result_view import ScalarMesh, frame_rings, mapped_actor, thick_shell, thick_shells, tube_rings
        sm = ScalarMesh()
        if len(plan.sh) and np.all(M.sh_len[plan.sh] == 4):
            nodes = M.sh_conn.reshape(-1, 4)[plan.sh] if np.all(M.sh_len == 4) else \
                np.array([am.shells[int(k)].nodes for k in plan.sh], np.int64)
            thick_shells(sm, model, [M.sh_obj[int(k)] for k in plan.sh], X[nodes], mag[nodes] * fac)
        else:
            for k in plan.sh:
                s = am.shells[int(k)]
                thick_shell(sm, model, s.object, X[list(s.nodes)], mag[list(s.nodes)] * fac)
        r = _tube_radius(model) * 0.9
        ring_cache = {}  # the pieces of one member share its section and axes
        profile_cache = {}  # ... and the members of one section its profile
        for k, e in enumerate(plan.fe):
            f = am.frames[int(e)]
            line = slice(line_off[k], line_off[k + 1])
            axes = np.asarray(f.axes, float)
            key = (f.object, axes.tobytes())
            rings = ring_cache.get(key)
            if rings is None:
                obj = model.frames.get(f.object)
                rings = frame_rings(model, obj, axes=axes, profiles=profile_cache) if obj is not None else None
                if rings is None:
                    rings = tube_rings(r, axes)
                ring_cache[key] = rings
            if not switches:
                sm.sweep(FP[line], FV[line], rings)
            else:
                start = line.start
                for i in range(start, line.stop - 1):
                    if i in switches:
                        if i > start:
                            sm.sweep(FP[start:i+1], FV[start:i+1], rings)
                        for xyz, values in switches[i]:
                            sm.sweep(xyz, values, rings)
                        start = i + 1
                if line.stop - start > 1:
                    sm.sweep(FP[start:line.stop], FV[start:line.stop], rings)
        if sm.pts:
            actors.append(mapped_actor(sm.polydata(), lut))
    for kind in (() if extruded else ("shells", "frames")):
        poly = vtk.vtkPolyData()
        if kind == "shells":
            if not len(plan.sh):
                continue
            poly.SetPoints(_points(X[used]))
            poly.SetPolys(_cells(plan.sh_off, plan.sh_conn))
            poly.GetPointData().SetScalars(_float_scalars(vals, "U"))
        else:
            if not len(plan.fe):
                continue
            # members as coloured screen-space lines (fixed pixel width, as in the
            # undeformed view) - not tubes: a tube radius tied to the model size made
            # every member a thick pipe on a tall building and hundreds of thousands
            # of triangles.  Real section shapes are the extruded view's job.
            poly.SetPoints(_points(FP))
            if switches:
                breaks = np.union1d(line_off, np.asarray(list(switches)) + 1)
                runs = [np.arange(i, j) for i, j in zip(breaks, breaks[1:]) if j - i > 1]
                if runs:
                    poly.SetLines(_cells(np.cumsum([0] + list(map(len, runs))), np.concatenate(runs)))
            else:
                poly.SetLines(_cells(line_off, np.arange(len(FP), dtype=np.int64)))
            poly.GetPointData().SetScalars(_float_scalars(FV, "U"))
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(vmin, vmax)
        mapper.SetInterpolateScalarsBeforeMapping(True)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        if kind == "shells":
            prop.SetOpacity(0.92)
        else:
            prop.SetLineWidth(gsize("deformed_width"))
            prop.LightingOff()
        actors.append(actor)
        if kind == "frames" and switches:
            # Keep the original station array intact for probes and picking.
            parts = [span for spans in switches.values() for span in spans]
            corners = vtk.vtkPolyData()
            corners.SetPoints(_points(np.concatenate([p for p, _ in parts])))
            corners.SetLines(_cells(np.arange(0, 2 * len(parts) + 1, 2), np.arange(2 * len(parts))))
            corners.GetPointData().SetScalars(_float_scalars(np.concatenate([v for _, v in parts]), "U"))
            extra = vtk.vtkPolyDataMapper()
            extra.ShallowCopy(mapper)
            extra.SetInputData(corners)
            ends = vtk.vtkActor()
            ends.SetMapper(extra)
            ends.SetProperty(prop)
            actors.append(ends)
    if len(ring_pts):
        actors.append(_release_rings(list(ring_pts)))
    if marker is not None:  # (after the shape, before the scale: the scale stays the last)
        actors.append(marker)
    actors.append(legend_bar(lut, title, vmin, vmax, step))
    return actors, scale


def build_mesh_actors(model: Model, am, areas: Optional[set] = None, frames: Optional[set] = None,
                      offset: float = 0.0) -> List[vtk.vtkProp]:
    """The analysis mesh (ETABS "show analysis model"): shell element edges, and
    the nodes where frames / joints are tied into the shells as dots - so one can
    see that a column, a loaded joint or a beam really is part of the slab mesh."""
    if am is None:
        return []
    Lf = model.units.factor("length")
    X = np.array([n.xyz for n in am.nodes], float) / Lf
    shells = [s for s in am.shells if areas is None or s.object in areas]
    if not shells:
        return []
    edges = set()
    for s in shells:
        for k in range(4):
            a, b = s.nodes[k], s.nodes[(k + 1) % 4]
            edges.add((min(a, b), max(a, b)))
    used = sorted({n for e in edges for n in e})
    idx = {n: i for i, n in enumerate(used)}
    shift = np.zeros(3)
    if offset:
        shift[2] = offset
    pts = vtk.vtkPoints()
    for n in used:
        pts.InsertNextPoint(*(X[n] + shift))
    cells = vtk.vtkCellArray()
    for a, b in edges:
        cells.InsertNextCell(2)
        cells.InsertCellPoint(idx[a])
        cells.InsertCellPoint(idx[b])
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetLines(cells)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*COLORS["mesh"])
    prop.SetLineWidth(1.0)
    prop.SetLighting(False)
    out: List[vtk.vtkProp] = [actor]
    # tie points: shell nodes shared with frame elements or joints (columns, loads...)
    shell_nodes = set(used)
    tied = {n for f in am.frames for n in (f.node_i, f.node_j)} | {nd.id for nd in am.nodes if nd.point is not None}
    tie = sorted(shell_nodes & tied)
    if tie:
        tp = vtk.vtkPoints()
        for n in tie:
            tp.InsertNextPoint(*(X[n] + shift))
        tpoly = vtk.vtkPolyData()
        tpoly.SetPoints(tp)
        verts = vtk.vtkCellArray()
        for i in range(len(tie)):
            verts.InsertNextCell(1)
            verts.InsertCellPoint(i)
        tpoly.SetVerts(verts)
        m2 = vtk.vtkPolyDataMapper()
        m2.SetInputData(tpoly)
        a2 = vtk.vtkActor()
        a2.SetMapper(m2)
        a2.GetProperty().SetColor(0.85, 0.15, 0.15)
        a2.GetProperty().SetPointSize(5)
        a2.GetProperty().RenderPointsAsSpheresOn()
        a2.GetProperty().SetLighting(False)
        out.append(a2)
    return out


def build_offset_axis_actors(model: Model, am, frames: Optional[set] = None) -> List[vtk.vtkProp]:
    """Analysis model of frames whose insertion offsets are in the analysis (Show Analysis
    Mesh): the frame elements on their true axis (a beam moved by its joint offset /
    cardinal point is meshed there) and the rigid links that join them to their joints -
    the drawn object itself stays between its joints, as in ETABS."""
    if am is None:
        return []
    links = [lk for lk in (getattr(am, "rigid_links", None) or [])
             if frames is None or getattr(lk, "object", None) in frames]
    objs = {getattr(lk, "object", None) for lk in links}
    # also members with element end arms (vertical part of an offset, columns with offsets)
    for fname, eids in getattr(am, "object_to_frames", {}).items():
        if frames is not None and fname not in frames:
            continue
        if any(np.any(am.frames[e].offset_i) or np.any(am.frames[e].offset_j) for e in eids):
            objs.add(fname)
    objs.discard(None)
    if not objs and not links:
        return []
    Lf = model.units.factor("length")
    X = np.array([n.xyz for n in am.nodes], float) / Lf
    out: List[vtk.vtkProp] = []

    def lines(segs, color, width, dashed=False):
        if not segs:
            return
        pts = vtk.vtkPoints()
        cells = vtk.vtkCellArray()
        for a, b in segs:
            i = pts.InsertNextPoint(*a)
            j = pts.InsertNextPoint(*b)
            cells.InsertNextCell(2)
            cells.InsertCellPoint(i)
            cells.InsertCellPoint(j)
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetLines(cells)
        mp = vtk.vtkPolyDataMapper()
        mp.SetInputData(poly)
        mp.SetResolveCoincidentTopologyToPolygonOffset()
        act = vtk.vtkActor()
        act.SetMapper(mp)
        pr = act.GetProperty()
        pr.SetColor(*color)
        pr.SetLineWidth(width)
        pr.SetLighting(False)
        if dashed:
            pr.SetLineStipplePattern(0xF0F0)
            pr.SetLineStippleRepeatFactor(1)
        out.append(act)

    axis, arms = [], []
    for fname in sorted(objs):
        for e in am.object_to_frames.get(fname, []):
            el = am.frames[e]
            a, b = X[el.node_i], X[el.node_j]
            ea = a + np.asarray(el.offset_i, float) / Lf
            eb = b + np.asarray(el.offset_j, float) / Lf
            axis.append((ea, eb))
            if np.any(el.offset_i):
                arms.append((a, ea))
            if np.any(el.offset_j):
                arms.append((b, eb))
    lines(axis, (0.10, 0.45, 0.95), 2.5)  # the analysis axis of the members
    lines([(X[lk.node_i], X[lk.node_j]) for lk in links] + arms, (0.95, 0.45, 0.05), 3.0)  # rigid links / arms
    pts = sorted({n for lk in links for n in (lk.node_i, lk.node_j)})
    if pts:
        tp = vtk.vtkPoints()
        verts = vtk.vtkCellArray()
        for k, n in enumerate(pts):
            tp.InsertNextPoint(*X[n])
            verts.InsertNextCell(1)
            verts.InsertCellPoint(k)
        poly = vtk.vtkPolyData()
        poly.SetPoints(tp)
        poly.SetVerts(verts)
        mp = vtk.vtkPolyDataMapper()
        mp.SetInputData(poly)
        act = vtk.vtkActor()
        act.SetMapper(mp)
        act.GetProperty().SetColor(0.95, 0.45, 0.05)
        act.GetProperty().SetPointSize(6)
        act.GetProperty().RenderPointsAsSpheresOn()
        act.GetProperty().SetLighting(False)
        out.append(act)
    return out


def _displacement_field(model: Model, results, case: str, mode: Optional[int]) -> np.ndarray:
    names = list(model.points)
    if mode is not None:
        phi = results.mode_shape(case, mode, normalize="max")
        return np.array([phi[results.am.point_to_node[n]] for n in names])
    D = _shown_displacements(results, case)
    return np.array([D[results.am.point_to_node[n]] for n in names])


def _shown_displacements(results, case: str) -> np.ndarray:
    """The joint displacements a picture of a case shows (Results.shown_displacements): an
    Envelope shows at each joint the item that moves it most - components that occur
    together; a spectrum or a time history the larger of max and min of each component."""
    st = shown_step(results, case)
    if st is not None:  # (21 Dec 2026) a pushover's step chosen in Display > Deformed Shape
        try:
            disps = results.cases[case].history.get("displacements")
            if disps is not None and -len(disps) <= st < len(disps):
                return np.asarray(disps[st], float)
        except (AttributeError, KeyError, TypeError):
            pass
    if hasattr(results, "shown_displacements"):
        return results.shown_displacements(case)[0]
    env = results.displacement_envelope(case)
    return env.governing() if hasattr(env, "governing") else env.max


def trace_lines(model: Model, trace: dict, scale: Optional[float] = None) -> List[str]:
    """A :meth:`Results.displacement_trace` as the short lines the reader of a coloured
    picture needs to check it (P-F): the value with its unit and where, the components with
    their signs (a sign is never told by colour alone), the case and - an envelope - the item
    it comes from, its time when there is one, what kind of value it is, and how many times
    the shape is magnified."""
    k, unit = display_length(model)
    cu = model.units.length
    where = trace["point"] or "mesh node at (" + ", ".join(f"{v:.15g}" for v in trace["xyz"]) + f") {cu}"
    ux, uy, uz = (v * k for v in trace["components"])
    lines = [f"{trace['value'] * k:.4g} {unit} at {where}" + (" - upper bound" if trace["bound"] else ""),
             f"UX {ux:+.4g}, UY {uy:+.4g}, UZ {uz:+.4g} {unit}",
             " > ".join(trace["chain"]) + (f" (x {trace['scale']:g})" if abs(trace["scale"] - 1.0) > 1e-12 else ""),
             trace["kind"]]
    st = trace.get("steps")
    if st:
        lines.append(f"extremes of {st['extremes']} steps; {st['recorded']} recorded")
    if trace.get("time") is not None:
        lines.append(f"t = {trace['time']:.4g} s: {trace['at_time'] * k:.4g} {unit} together (recorded steps)")
    lines += list(trace.get("notes") or [])
    if scale is not None:
        lines.append(f"shape x {scale:.4g}")
    return lines


def value_trace_lines(model: Model, trace: dict) -> List[str]:
    """A :meth:`Results.shell_trace` / :meth:`Results.frame_trace` as short lines (P-F): the
    value with its sign and unit (the sign in figures, never by colour alone), where, the
    case and - an envelope - the item it comes from, what kind of value it is."""
    from ..display_units import DisplayUnits
    du = DisplayUnits.of(model)
    cu = model.units.length
    if trace["what"] == "shell":
        unit, k = du.per_length(trace["quantity"])
        where = (f"{trace['area']}, mesh node at (" + ", ".join(f"{v:.15g}" for v in trace["xyz"]) + f") {cu}")
    else:
        unit, k = du.label(trace["quantity"]), du.factor(trace["quantity"])
        where = f"{trace['frame']} at {trace['station']:.4g} {cu} from Start"
    lines = [f"{trace['component']} {trace['value'] * k + 0.0:+.4g} {unit} at {where}",  # (never "-0")
             " > ".join(trace["chain"]) + (f" (x {trace['scale']:g})" if abs(trace["scale"] - 1.0) > 1e-12 else ""),
             trace["kind"]]
    st = trace.get("steps")
    if st:
        lines.append(f"extremes of {st['extremes']} steps; {st['recorded']} recorded")
    return lines + list(trace.get("notes") or [])


def _is_envelope_of_cases(model: Model, results, case: str) -> bool:
    """An Envelope combination of two or more values (the picture chooses an item per place)."""
    from ..model.loads import combo_kind
    combos = model.load_combinations
    try:
        return case in combos and combo_kind(combos[case].type) == "envelope" and bool(results.two_valued(case))
    except Exception:
        return False


def displacement_is_bound(results, case: str) -> bool:
    """True when the displacement shown for a case is an upper bound of its resultant
    (components that do not occur together): the picture says so."""
    try:
        return bool(results.shown_displacements(case)[1])
    except Exception:
        return False


def _plan_side(nv, v1) -> np.ndarray:
    """The side of a member, in a view with normal ``nv``, a positive value is
    drawn to when the diagram is turned into the view: the same for every member
    (whichever way it was drawn) - below a horizontal one and right of a vertical
    one, as if the drawing were turned so the member reads left to right
    (Options > Plan Diagrams: Positive Below / Right; off: above / left)."""
    nv = np.asarray(nv, float)
    # screen axes of the view: right and up
    up = np.array([0.0, 1.0, 0.0]) if abs(nv[2]) > 0.5 else np.array([0.0, 0.0, 1.0])
    right = np.cross(up, nv)
    right /= np.linalg.norm(right) or 1.0
    up = np.cross(nv, right)
    x, y = float(v1 @ right), float(v1 @ up)
    if abs(x) >= abs(y) - 1e-9:  # read left to right
        if x < 0:
            x, y = -x, -y
    elif y < 0:  # read bottom to top
        x, y = -x, -y
    side = y * right - x * up  # the member direction turned clockwise
    side /= np.linalg.norm(side) or 1.0
    return side if goption("plan_positive_below") else -side


def merge_same_labels(points, texts, priorities, tol: float):
    """Labels of the same text at the same place are one label (two members that meet with
    the same value there were both labelled, one number printed on the other - 13 Dec 2026):
    [(point, text, priority)] - the first of each kept, with the largest priority of its
    like.  Labels of other texts at that place stay (the placing drops what does not fit)."""
    out, seen = [], {}
    for p, t, w in zip(points, texts, priorities):
        key = (t,) + tuple(int(round(float(c) / tol)) for c in p)
        k = seen.get(key)
        if k is None:
            seen[key] = len(out)
            out.append([p, t, float(w)])
        else:
            out[k][2] = max(out[k][2], float(w))
    return [tuple(o) for o in out]


def build_diagram_actors(model: Model, results, case: str, component: str = "M3",
                         scale: Optional[float] = None, frames: Optional[set] = None,
                         view_normal=None, labels: bool = True) -> Tuple[List[vtk.vtkActor], float]:
    """Member force diagrams drawn perpendicular to each member in the plane
    of the component (M3/V2 in the local 1-2 plane, M2/V3 in 1-3, P/T along 2).

    ``view_normal`` (a plan or elevation window): a diagram whose plane is seen
    edge-on (beam moments in a plan) is turned into the view plane, so it shows.
    ``labels``: the values at the member ends and at the largest value, and a
    caption with the component, its unit and the extremes of the window."""
    comp_index = {"P": 0, "V2": 1, "V3": 2, "T": 3, "M2": 4, "M3": 5}[component]
    ext = model_extent(model)
    series = []
    vmax = 0.0
    for f in model.frames.values():
        if frames is not None and f.name not in frames:
            continue
        st = results.frame_forces(f.name, case)
        vals = st.forces[:, comp_index]
        vmax = max(vmax, float(np.max(np.abs(vals))) if len(vals) else 0.0)
        if st.forces_min is not None:
            vmax = max(vmax, float(np.max(np.abs(st.forces_min[:, comp_index]))))
        series.append((f, st))
    if scale is None:
        scale = (0.12 * ext / vmax) if vmax > 0 else 1.0
    pos_blocks, neg_blocks = [], []  # (n, 4, 3) quads of each member, in member order
    lab_pts, lab_txt, lab_pri, ext_vals = [], [], [], []
    from ..display_units import DisplayUnits
    _du = DisplayUnits.of(model)
    _item = "moment" if component in ("T", "M2", "M3") else "force"
    k_disp, u_disp = _du.factor(_item), _du.label(_item)  # labels in the display units
    for f, st in series:
        a = np.array(model.points[f.point_i].xyz)
        b = np.array(model.points[f.point_j].xyz)
        elems = results.am.object_to_frames.get(f.name, [])
        if not elems:
            continue
        axes = results.am.frames[elems[0]].axes
        # plot direction: moments about 3 / shear 2 -> local 2 ; moments about 2 / shear 3 -> local 3
        direction = axes[2] if component in ("M2", "V3") else axes[1]
        if component in ("M2", "M3") and goption("moment_tension_side"):
            # tension side (the usual engineering drawing): positive M3 below a beam,
            # negative above; off = the moment value plotted along the local axis
            direction = -direction
        L = np.linalg.norm(b - a)
        v1 = (b - a) / L
        if view_normal is not None:
            nv = np.asarray(view_normal, float)
            if abs(float(direction @ nv)) > 0.7:  # seen edge-on: turn into the view plane
                direction = _plan_side(nv, v1)
        def quads(xa, xb, va, vb):
            """Quads (n, 4, 3) between stations xa - xb with values va - vb."""
            p0 = a + v1 * xa[:, None]
            p1 = a + v1 * xb[:, None]
            return np.stack([p0, p0 + direction * va[:, None] * scale, p1 + direction * vb[:, None] * scale, p1],
                            axis=1)

        x = np.asarray(st.station, float)
        if st.forces_min is None:
            # one case: coloured by sign (positive / negative), split where the diagram crosses zero
            vals = np.asarray(st.forces[:, comp_index], float)
            if len(x) > 1:
                va, vb = vals[:-1], vals[1:]
                xa_, xb_ = x[:-1], x[1:]
                cross = va * vb < 0
                with np.errstate(invalid="ignore", divide="ignore"):
                    xm = xa_ + (xb_ - xa_) * va / (va - vb)
                # segments in order; a crossing one becomes two (to and from the zero)
                n2 = np.where(cross, 2, 1)
                seg = np.repeat(np.arange(len(va)), n2)
                second = np.zeros(len(seg), bool)
                second[1:] = (seg[1:] == seg[:-1])
                c = cross[seg]
                sxa = np.where(c & second, xm[seg], xa_[seg])
                sxb = np.where(c & ~second, xm[seg], xb_[seg])
                sva = np.where(c & second, 0.0, va[seg])
                svb = np.where(c & ~second, 0.0, vb[seg])
                q = quads(sxa, sxb, sva, svb)
                pos = (sva + svb) >= 0
                if np.any(pos):
                    pos_blocks.append(q[pos])
                if not np.all(pos):
                    neg_blocks.append(q[~pos])
        else:  # envelope: maximum and minimum curves in the two colours
            for arr, blocks in ((st.forces, pos_blocks), (st.forces_min, neg_blocks)):
                vals = np.asarray(arr[:, comp_index], float)
                if len(x) > 1:
                    blocks.append(quads(x[:-1], x[1:], vals[:-1], vals[1:]))
        if labels and len(x):
            # the maximum positive and the maximum negative value of the member are always
            # labelled (an envelope: from its maximum and its minimum curves), plus the
            # end values where they are not zero (a pin shows none)
            hi = np.asarray(st.forces[:, comp_index], float)
            lo = np.asarray(st.forces_min[:, comp_index], float) if st.forces_min is not None else hi
            # The caption describes the complete diagram. A free end can
            # govern even though zero and small labels are hidden below.
            highest, lowest = float(hi.max()), float(lo.min())
            ext_vals.extend((highest, lowest))
            k_pos = int(np.argmax(hi)) if highest > 0 else None
            k_neg = int(np.argmin(lo)) if lowest < 0 else None
            ref = max(abs(highest), abs(lowest), 1e-30)
            kinds = {}
            if k_pos is not None:
                kinds.setdefault(k_pos, []).append(float(hi[k_pos]))
            if k_neg is not None:
                kinds.setdefault(k_neg, []).append(float(lo[k_neg]))
            ends = (0, len(x) - 1)
            for k in ends:
                if st.forces_min is None:
                    vals_k = [float(hi[k])]
                else:
                    vals_k = [float(hi[k]), float(lo[k])]
                for v in vals_k:
                    if abs(v) >= 0.1 * ref and k not in kinds:
                        kinds.setdefault(k, []).append(v)
                    elif abs(v) >= 0.1 * ref and v not in kinds.get(k, []):
                        kinds[k].append(v)
            for k, vs in kinds.items():
                for v in dict.fromkeys(vs):  # distinct values at a station
                    if abs(v) < 1e-9 * max(vmax, 1e-30):
                        continue
                    peak = ((k == k_pos and abs(v - float(hi[k])) < 1e-12)
                            or (k == k_neg and abs(v - float(lo[k])) < 1e-12))
                    lab_pts.append(a + v1 * float(x[k]) + direction * v * scale)
                    lab_txt.append(_du.text(v * k_disp, _item))  # (2026-12-11: the item's decimals)
                    lab_pri.append((2.0 if peak else 1.0) + abs(v) / max(vmax, 1e-30))
    actors = []
    for blocks, color in ((pos_blocks, COLORS["moment_pos"]), (neg_blocks, COLORS["moment_neg"])):
        Q = np.concatenate(blocks).reshape(-1, 3) if blocks else np.zeros((0, 3))
        if not len(Q):
            continue
        nq = len(Q) // 4
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points(Q))
        poly.SetPolys(_cells(np.arange(0, 4 * nq + 1, 4, dtype=np.int64), np.arange(4 * nq, dtype=np.int64)))
        actor = _actor_from_polydata(poly, color, 1.0, opacity=gopacity("diagram_fill"), lighting=False)
        actors.append(actor)
        edges = vtk.vtkFeatureEdges()
        edges.SetInputData(poly)
        edges.BoundaryEdgesOn()
        edges.FeatureEdgesOff()
        edges.ManifoldEdgesOff()
        edges.Update()
        actors.append(_actor_from_polydata(edges.GetOutput(), color, 1.5, lighting=False))
    for act in actors:  # a beam diagram turned into a plan lies on the slab: draw it in front
        act.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -8.0)
    if labels and lab_pts:
        pts = vtk.vtkPoints()
        texts = vtk.vtkStringArray()
        texts.SetName("labels")
        pri = vtk.vtkFloatArray()
        pri.SetName("priority")
        for p, t, w in merge_same_labels(lab_pts, lab_txt, lab_pri, 1e-6 * max(ext, 1e-12)):
            pts.InsertNextPoint(*map(float, p))
            texts.InsertNextValue(t)
            pri.InsertNextValue(float(w))
        lab = _text_labels(pts, texts, COLORS["text"], _text_pt(0), background=True, priority=pri)
        actors.append(lab)
    if labels and series:
        unit = u_disp
        hi = max(ext_vals) * k_disp if ext_vals else 0.0
        lo = min(ext_vals) * k_disp if ext_vals else 0.0
        cap = vtk.vtkTextActor()
        cap.SetInput(f"{component} [{unit}]   max {_du.text(hi, _item)}   min {_du.text(lo, _item)}")
        tp = cap.GetTextProperty()
        tp.SetFontSize(13)
        tp.SetBold(True)
        tp.SetColor(*COLORS["text"])
        tp.SetJustificationToRight()
        cap.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        cap.SetPosition(0.97, 0.03)
        actors.append(cap)
    return actors, scale


# ----------------------------------------------------------------------------
# Off-screen rendering helper (tests, reports)
# ----------------------------------------------------------------------------
def render_to_png(actors: Sequence[vtk.vtkProp], path: str, size=(1200, 800), view: str = "3d",
                  background=True) -> str:
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(*size)
    ren = vtk.vtkRenderer()
    if background:
        ren.GradientBackgroundOn()
        ren.SetBackground(*COLORS["background_bottom"])
        ren.SetBackground2(*COLORS["background_top"])
    rw.AddRenderer(ren)
    for a in actors:
        ren.AddActor(a)
    set_view(ren, view)
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.Update()
    wr = vtk.vtkPNGWriter()
    wr.SetFileName(path)
    wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()
    return path


def set_view(ren: vtk.vtkRenderer, view: str = "3d"):
    """Camera presets: 3d, plan, xz (looking +Y), yz (looking -X)."""
    cam = ren.GetActiveCamera()
    if view == "plan":
        cam.SetPosition(0, 0, 1)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 1, 0)
        cam.ParallelProjectionOn()
    elif view == "xz":
        cam.SetPosition(0, -1, 0)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 0, 1)
        cam.ParallelProjectionOn()
    elif view == "yz":
        cam.SetPosition(1, 0, 0)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 0, 1)
        cam.ParallelProjectionOn()
    else:
        cam.SetPosition(-1.0, -1.6, 0.9)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 0, 1)
        cam.ParallelProjectionOff()
    ren.ResetCamera()
    cam.Zoom(1.15)


# ----------------------------------------------------------------------------
# Shell contours, reactions and load display
# ----------------------------------------------------------------------------
def build_contour_actors(model: Model, results, case: str, component: str = "M11",
                         deformed: bool = False, areas: Optional[set] = None,
                         extruded: bool = False) -> Tuple[List[vtk.vtkProp], Tuple[float, float]]:
    """Filled contour of one shell stress resultant on all shell elements plus a
    scalar bar; ``extruded`` draws each element with its thickness.
    Returns (actors, (vmin, vmax))."""
    vals, nodes = results.shell_node_values(case, component)
    vals = vals * _shell_display(model, component)[1]  # in the display units
    # the slab inside the columns (rigid zones) is left out: what is shown, and the
    # range of the colour scale, are the values up to the column faces
    rigid = results.rigid_zone_shells() if hasattr(results, "rigid_zone_shells") else set()
    am = results.am
    # element ids in the order of ``vals`` (the shells that have results)
    if hasattr(results, "_shell_stack"):
        have = set(results._shell_stack(case)[0].tolist())
    else:
        have = set(results.shell_element_envelope(case))
    elems = [s for s in am.shells if s.id in have]
    if rigid and len(vals):
        keep0 = [i for i, se in enumerate(elems) if se.id not in rigid]
        vals, nodes = vals[keep0], nodes[keep0]
        elems = [elems[i] for i in keep0]
    # one colour scale in every window: the range over the whole model
    gmin, gmax = (float(vals.min()), float(vals.max())) if len(vals) else (0.0, 0.0)
    objs = None
    if (areas is not None or extruded) and len(vals):
        keep = [i for i, se in enumerate(elems) if areas is None or se.object in areas]
        vals, nodes = vals[keep], nodes[keep]
        objs = [elems[i].object for i in keep]
    if len(vals) == 0:
        return [], (0.0, 0.0)
    # unshared points per element so each element keeps its own nodal values
    Lf = results.U.factor("length")  # analysis nodes are SI
    if deformed:
        disp, scale = _deformed_positions(model, results, case)
        X = disp
    else:
        X = am.coords() / Lf
    nodes = np.asarray(nodes, int)
    coords = X[nodes.ravel()]
    scalars = numpy_support.numpy_to_vtk(np.ascontiguousarray(np.asarray(vals, float).ravel(), dtype=np.float32),
                                         deep=True)
    scalars.SetName(component)
    n_el = len(vals)
    conn = np.arange(4 * n_el, dtype=np.int64)
    offs = np.arange(0, 4 * n_el + 1, 4, dtype=np.int64)
    polys = vtk.vtkCellArray()
    polys.SetData(numpy_support.numpy_to_vtkIdTypeArray(offs, deep=True),
                  numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(coords))
    poly.SetPolys(polys)
    poly.GetPointData().SetScalars(scalars)
    if extruded and objs is not None:
        from .result_view import ScalarMesh, thick_shells
        sm = ScalarMesh()
        C = np.array(coords, float).reshape(-1, 4, 3)
        thick_shells(sm, model, objs, C, np.asarray(vals, float).reshape(-1, 4))
        poly = sm.polydata()
    lut, (vmin, vmax), step = result_lut(gmin, gmax)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetLookupTable(lut)
    mapper.SetScalarRange(vmin, vmax)
    mapper.SetInterpolateScalarsBeforeMapping(True)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetOpacity(0.95)
    if extruded:  # true colours on every face of the slab, whatever the light angle
        actor.GetProperty().SetAmbient(0.45)
        actor.GetProperty().SetDiffuse(0.6)
    bar = legend_bar(lut, f"{component}\n[{_shell_unit(model, component)}]", vmin, vmax, step)
    return [actor, bar], (vmin, vmax)


def nice_scale(vmin: float, vmax: float, target: int = 10) -> Tuple[float, float, float, int]:
    """Round colour-scale limits: (lo, hi, step, intervals) with the step 1, 2, 2.5
    or 5 x 10^k, lo/hi multiples of it and about ``target`` (at most 14) intervals,
    so the legend reads 0, 0.25, 0.5 ... instead of 0.000263, 0.000527 ..."""
    vmin, vmax = float(vmin), float(vmax)
    if not (math.isfinite(vmin) and math.isfinite(vmax)) or max(abs(vmin), abs(vmax)) < 1e-10:
        return 0.0, 1.0, 0.1, 10  # (nothing but rounding errors: not a scale of 0, 0, 0 ... -0)
    if vmax - vmin <= 1e-12 * max(1.0, abs(vmin), abs(vmax)):
        pad = abs(vmax) * 0.1 or 1.0
        vmin, vmax = vmin - pad, vmax + pad
    raw = (vmax - vmin) / max(1, target)
    p = 10.0 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = m * p
        lo = math.floor(vmin / step + 1e-9) * step
        hi = math.ceil(vmax / step - 1e-9) * step
        n = int(round((hi - lo) / step))
        if n <= 14:
            break
    return lo, hi, step, max(1, n)


def _decimals(step: float) -> int:
    for d in range(0, 8):
        if abs(round(step, d) - step) <= 1e-9 * max(1.0, abs(step)):
            return d
    return 8


def result_lut(vmin: float, vmax: float, target: int = 10):
    """Banded blue -> red lookup table on round limits.  Returns (lut, (lo, hi), step)."""
    lo, hi, step, n = nice_scale(vmin, vmax, target)
    if n > 10 and n % 2:  # the legend labels every second band edge: make that land on hi
        hi += step
        n += 1
    lut = vtk.vtkLookupTable()
    lut.SetNumberOfTableValues(n)
    lut.SetHueRange(0.667, 0.0)  # blue (min) -> red (max)
    lut.SetRange(lo, hi)
    lut.Build()
    return lut, (lo, hi), step


def legend_bar(lut, title: str, lo: float, hi: float, step: float):
    """The scalar bar for :func:`result_lut`: a label at every band edge (every
    second one when there are many), with as many decimals as the step needs."""
    n = int(round((hi - lo) / step))
    every = 1 if n <= 10 else 2
    bar = vtk.vtkScalarBarActor()
    bar.SetLookupTable(lut)
    bar.SetTitle(title)
    bar.SetNumberOfLabels(n // every + 1)
    bar.SetLabelFormat(f"%-.{_decimals(step * every)}f")
    bar.GetTitleTextProperty().SetColor(*COLORS["text"])
    bar.GetLabelTextProperty().SetColor(*COLORS["text"])
    _place_bar(bar)
    return bar


def display_length(model: Model) -> Tuple[float, str]:
    """Deflections in the "Displacements" display unit (Options > Display Units),
    else mm (or inches) whatever the model length unit: (factor from model length,
    unit label)."""
    from ..display_units import DisplayUnits
    du = DisplayUnits.of(model)
    if "displacement" in du.chosen:
        return du.factor("displacement"), du.label("displacement")
    u = model.units.length
    return {"m": (1000.0, "mm"), "cm": (10.0, "mm"), "mm": (1.0, "mm"),
            "ft": (12.0, "in"), "in": (1.0, "in")}.get(u, (1.0, u))


_BAR_X = 0.875


def fit_legend_width(bar, width: int, dpi: int) -> None:
    """Leave room for the fixed-size title in a narrow split view, also after resize."""
    title = bar.GetTitle()
    if width <= 0 or not title:
        return
    box = [0] * 4
    text = vtk.vtkTextRenderer.GetInstance()
    if not text or not text.GetBoundingBox(bar.GetTitleTextProperty(), title, box, dpi or 72):
        return
    # Titles are centred over the scalar bar. A small allowance covers the text pad.
    need = (box[1] - box[0] + 1) / 2 + bar.GetTextPad() + 4
    x = max((1 - bar.GetWidth()) / 2, min(_BAR_X, 1 - need / width - bar.GetWidth() / 2))
    if abs(x - bar.GetPosition()[0]) > 1.e-9:
        bar.SetPosition(x, bar.GetPosition()[1])


def _place_bar(bar) -> None:
    """Colour scale at the right, below the ViewCube, title clear of the labels."""
    bar.SetWidth(0.08)
    bar.SetHeight(0.55)
    bar.SetPosition(_BAR_X, 0.1)  # room for the title ("Displacement", "M11 [kN-m/m]")
    bar.SetVerticalTitleSeparation(6)
    bar.SetTextPad(4)
    tp = bar.GetTitleTextProperty()
    tp.SetFontSize(14)
    tp.BoldOn()
    tp.ItalicOff()
    tp.ShadowOff()
    lp = bar.GetLabelTextProperty()
    lp.ItalicOff()
    lp.BoldOff()
    lp.ShadowOff()
    bar.SetUnconstrainedFontSize(True)
    lp.SetFontSize(12)
    # readable over the model if the window is narrow or zoomed in
    bar.DrawBackgroundOn()
    bp = bar.GetBackgroundProperty()
    bp.SetColor(*COLORS.get("background_top", (1.0, 1.0, 1.0)))
    bp.SetOpacity(0.85)


def _shell_unit(model: Model, component: str) -> str:
    return _shell_display(model, component)[0]


def _shell_display(model: Model, component: str) -> Tuple[str, float]:
    """(unit label, factor from model units) of a shell resultant: M11.. per length
    from the moment unit, F11.. and V13.. from the force unit (display units)."""
    from ..display_units import DisplayUnits
    return DisplayUnits.of(model).per_length("moment" if component.startswith("M") else "force")


def _deformed_positions(model: Model, results, case: str):
    """Node positions of the deformed shape (same scaling as build_deformed_actor)."""
    am = results.am
    env = _shown_displacements(results, case)
    ext = model_extent(model)
    dmax = float(np.max(np.abs(env[:, :3]))) if len(env) else 0.0
    scale = (0.05 * ext / dmax) if dmax > 0 else 1.0
    Lf = results.U.factor("length")
    pos = _mesh_arrays(am).X / Lf + scale * np.asarray(env, float)[:, :3]  # row i = analysis node i
    return pos, scale


# ---------------------------------------------------------------- hinges on the deformed shape
# (20 Dec 2026, owner: as ETABS - hinges drawn on the deformed shape; a hinge still elastic (A to
# B) is not drawn.)  21 Dec 2026 (QA H04): coloured by ONE scheme at a time - by performance
# (IO, LS, CP: the Range of Hinge Results) or by state (B, C, D, E) - from the colour table
# hinge_colours shares with the tables and the graphs; DISPLAY["hinges"] picks it
# (Display > Deformed Shape).
DISPLAY.setdefault("hinges", "performance")
DISPLAY.setdefault("nl_step", {})  # {pushover case: its step shown (0-based)}; absent: the last


def choose_hinge_view(case: Optional[str], scheme: Optional[str], step: Optional[int]):
    """The colours and the step of ``case`` chosen from here on (another window became the active one)."""
    if scheme:
        DISPLAY["hinges"] = scheme
    if case:
        steps = DISPLAY.setdefault("nl_step", {})
        steps.pop(case, None) if step is None else steps.__setitem__(case, step)


def view_step(rd) -> Optional[int]:
    """The step of a pushover a window draws: the one chosen, for a deformed shape by itself.  With a diagram, a contour,
    member colours or reactions it is the last: those are kept for the end only, and one picture is of one step."""
    if getattr(rd, "display_diagram", None) or getattr(rd, "display_frame_color", None) or getattr(rd, "show_reactions", False):
        return None
    return getattr(rd, "display_step", None)


@contextlib.contextmanager
def hinge_view(rd):
    """What is drawn inside is drawn with the window's own hinge colours and step."""
    was = DISPLAY.get("hinges"), DISPLAY.get("nl_step"), DISPLAY.get("hinge_pick")
    case, step = getattr(rd, "display_case", None), view_step(rd)
    DISPLAY["hinges"] = getattr(rd, "display_hinges", None) or "performance"
    DISPLAY["nl_step"] = {case: step} if case and step is not None else {}
    DISPLAY["hinge_pick"] = getattr(rd, "display_pick", None)
    try:
        yield
    finally:
        DISPLAY["hinges"], DISPLAY["nl_step"], DISPLAY["hinge_pick"] = was


def shown_step(results, case: str) -> Optional[int]:
    """The step chosen for ``case`` when its results have it (0-based), else None: the last."""
    st = (DISPLAY.get("nl_step") or {}).get(case)
    if st is None:
        return None
    try:
        h = results.cases[case].history
        ok = h.get("kind") == "NonlinearStatic" and h.get("displacements") is not None and 0 <= st < len(h["displacements"])
        return st if ok else None
    except (AttributeError, KeyError, TypeError):
        return None


def hinge_category(state: str, performance: str, scheme: Optional[str] = None) -> Optional[str]:
    """The legend label of a hinge in the scheme (default: the one shown); None while elastic."""
    from . import hinge_colours as HC
    return HC.category(scheme or DISPLAY.get("hinges", "performance"), state, performance)


def hinge_marks(model: Model, results, case: str, scale: float, frames: Optional[set] = None,
                scheme: Optional[str] = None):
    """[(label, xyz, row)] of the yielded hinges of a nonlinear case on its deformed shape (the
    shape's scale; the hinge at its place); and the rows of all
    the hinges counted (for the legend)."""
    every, shown = hinge_all(model, results, case, scale, frames, scheme)
    return [x for x in every if x[0] is not None], shown


def hinge_all(model: Model, results, case: str, scale: float, frames: Optional[set] = None, scheme: Optional[str] = None):
    """``hinge_marks`` with the elastic hinges too (label None)."""
    st = shown_step(results, case)
    try:
        rows = results.hinge_results(case, st if st is not None else -1)
    except Exception:  # (no hinge results: not a nonlinear case)
        return [], []
    if not rows:
        return [], []
    scheme = scheme or DISPLAY.get("hinges", "performance")
    am = results.am
    Lf = results.U.factor("length")
    X = _mesh_arrays(am).X / Lf
    D = np.asarray(_shown_displacements(results, case), float)
    ext = max(model_extent(model), 1e-9)
    out, shown = [], []
    for r in rows:
        if frames is not None and r["Frame"] not in frames:
            continue
        shown.append(r)
        cat = hinge_category(r.get("State"), r.get("Performance"), scheme)
        el = am.frames[r["Element"]]
        # (21 Dec 2026, owner: hinges of the members meeting at a joint are each the member's own -
        # the column below's under the beam, the beam's beside the joint - so each dot is drawn a
        # little inside its member from the end of its flexible span: 10 % of that span, at most
        # 2.5 % of the model's size; on the deformed shape, along the element's deformed chord)
        a = X[el.node_i] + scale * D[el.node_i, :3] + np.asarray(el.offset_i, float) / Lf
        b = X[el.node_j] + scale * D[el.node_j, :3] + np.asarray(getattr(el, "offset_j", 0.0), float) / Lf
        Lc = float(np.linalg.norm(b - a))
        t = min(0.10, 0.025 * ext / Lc) if Lc > 0 else 0.0
        xyz = a + (b - a) * t if r.get("End", "I") == "I" else b + (a - b) * t
        rd = r.get("RelDist")
        if rd is not None and 1e-6 < rd < 1.0 - 1e-6 and r.get("Span"):  # (22 Dec 2026) between the faces: where it is
            u = (r["Distance"] / r["Span"] - el.rel_start) / max(el.rel_end - el.rel_start, 1e-12)
            xyz = a + (b - a) * min(max(u, 0.0), 1.0)
        out.append((cat, xyz, r))
    return out, shown


def _legend_text(text: str, rgb, x: float, y: float, bold=True, size=13) -> vtk.vtkTextActor:
    txt = vtk.vtkTextActor()
    txt.SetInput(text)
    tp = txt.GetTextProperty()
    tp.SetColor(*rgb)
    tp.SetFontSize(size)
    tp.SetBold(bool(bold))
    tp.SetVerticalJustificationToTop()
    # (24 Dec 2026, Codex P2-01: over the model itself, a member through the words - before, 0.3)
    tp.SetBackgroundColor(*COLORS.get("background_top", (1.0, 1.0, 1.0)))
    tp.SetBackgroundOpacity(0.85)
    txt.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    txt.SetPosition(x, y)
    txt.words, txt.legend = text, "top" if y > 0.5 else "bottom"  # (placed for the window's size: lay_out_legend)
    return txt


def _words_size(tp, text: str, dpi: int) -> Tuple[int, int]:
    """(width, height) in pixels of a text as VTK draws it."""
    box = [0] * 4
    r = vtk.vtkTextRenderer.GetInstance()
    if not text or not r or not r.GetBoundingBox(tp, text, box, dpi or 72):
        return 0, 0
    return box[1] - box[0] + 1, box[3] - box[2] + 1


def wrap_words(tp, text: str, width: float, dpi: int) -> str:
    """``text`` broken between words (within one longer than a line) so that no line is wider than ``width`` pixels."""
    lines, line = [], ""
    for w in text.split(" "):
        t = f"{line} {w}" if line else w
        if not line or _words_size(tp, t, dpi)[0] <= width:
            line = t
        else:
            lines.append(line)
            line = w
        while len(line) > 1 and _words_size(tp, line, dpi)[0] > width and " " not in line:
            k = next((k for k in range(len(line) - 1, 0, -1) if _words_size(tp, line[:k], dpi)[0] <= width), 1)
            lines.append(line[:k])
            line = line[k:]
    return "\n".join(lines + [line])


def lay_out_legend(actors, size, dpi: int, cube=None, compass=(0.13, 0.18)) -> List[tuple]:
    """(24 Dec 2026, Codex B5) Place the words written over the model for the window as it is now: the legend from the top left
    down, each line broken to what is left of the ViewCube (``cube``: its size in pixels, None: none) and of the colour scale;
    the notices at the bottom, right of the axes, up.  The size of the letters never changes; where the legend would take over
    half the height, its last lines give way to "..." (all of it is told at the pointer).  Returns the rectangles taken
    [(x0, y0, x1, y1), pixels from the bottom left]."""
    W, H = size
    if W <= 0 or H <= 0:
        return []
    PAD, GAP = 6, 4
    bar = next((a for a in actors if isinstance(a, vtk.vtkScalarBarActor)), None)
    bar_x, bar_y = W, 0
    if bar is not None:
        half = _words_size(bar.GetTitleTextProperty(), bar.GetTitle() or "", dpi)[0] / 2 + 6
        bar_x = min(bar.GetPosition()[0] * W, (bar.GetPosition()[0] + bar.GetWidth() / 2) * W - half)
        bar_y = H - (bar.GetPosition()[1] + bar.GetHeight()) * H - 6  # (its top, from the top of the window)
    out, top = [], [a for a in actors if getattr(a, "legend", "") == "top"]
    y, full = PAD, 0.55 * H
    for i, a in enumerate(top):
        tp, words = a.GetTextProperty(), a.words
        while True:
            right = W
            if cube and y < cube + GAP:
                right = W - cube
            text = wrap_words(tp, words, right - 2 * PAD, dpi)
            w, h = _words_size(tp, text, dpi)
            if bar is not None and y + h > bar_y and right > bar_x:
                right = bar_x
                text = wrap_words(tp, words, right - 2 * PAD, dpi)
                w, h = _words_size(tp, text, dpi)
            if cube and y < cube + GAP and right - 2 * PAD < 60:  # (no room beside the cube: under it)
                y = cube + GAP
                continue
            break
        cut = i > 0 and y + h > full
        a.SetVisibility(0 if cut and i > 1 else 1)
        if cut:
            text = "..."
            w, h = _words_size(tp, text, dpi)
        a.SetInput(text)
        a.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        a.SetPosition(PAD, H - y)
        out.append((PAD, H - y - h, PAD + w, H - y))
        y += h + GAP
        if cut:
            for b in top[i + 1:]:
                b.SetVisibility(0)
            a.SetVisibility(1)
            break
    y = PAD
    for a in (a for a in actors if getattr(a, "legend", "") == "bottom"):
        tp, x0 = a.GetTextProperty(), compass[0] * W + PAD
        text = wrap_words(tp, a.words, max(bar_x - x0 - PAD, 60), dpi)
        w, h = _words_size(tp, text, dpi)
        a.SetInput(text)
        a.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        a.SetPosition(x0, y + h)
        out.append((x0, y, x0 + w, y + h))
        y += h + GAP
    return out


HALO = (0.93, 0.42, 0.0)
MANY_PLACES = 60  # (labels "x 2" on more dots than this hide the frame)


def _halo(xyz) -> vtk.vtkActor:
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(np.asarray([xyz], float)))
    v = vtk.vtkCellArray()
    v.InsertNextCell(1)
    v.InsertCellPoint(0)
    poly.SetVerts(v)
    mp = vtk.vtkPolyDataMapper()
    mp.SetInputData(poly)
    act = vtk.vtkActor()
    act.SetMapper(mp)
    pr = act.GetProperty()
    pr.SetColor(*HALO)
    pr.SetPointSize(24)
    pr.RenderPointsAsSpheresOn()
    pr.SetLighting(False)
    pr.SetOpacity(0.4)
    return act


def _beside(text: str, xyz, rgb, below: bool = False) -> vtk.vtkProp:
    """Words beside a point of the model, facing the viewer, of one size at any zoom."""
    a = vtk.vtkBillboardTextActor3D()
    a.SetInput(text)
    a.SetPosition(*(float(x) for x in xyz))
    a.SetDisplayOffset(10, -18 if below else 6)
    tp = a.GetTextProperty()
    tp.SetColor(*rgb)
    tp.SetFontSize(13)
    tp.SetBold(True)
    tp.SetBackgroundColor(*COLORS.get("background_top", (1.0, 1.0, 1.0)))
    tp.SetBackgroundOpacity(0.7)
    return a


def hinge_words(model: Model, r: dict) -> str:
    """One line on a hinge at its step: name, what it yields in, its property, force and deformation, State and Status."""
    from ..display_units import DisplayUnits
    from .hinge_dialogs import INTERACTING_DOFS, type_words
    du, dof = DisplayUnits.of(model), str(r.get("DOF", ""))
    fq = "force" if dof in ("P", "V2", "V3") else "moment"
    turn = dof in ("M2", "M3", "T", "PMM", "FPM3") + tuple(INTERACTING_DOFS)
    k, un = (1.0, "rad") if turn else (du.factor("length"), du.label("length"))
    d = float(r.get("Deformation") or 0.0) * k
    return (f"{r.get('Name') or r.get('Hinge')}  {type_words(dof)}  [{r.get('Hinge')}]  "
            f"{float(r.get('Force') or 0.0) * du.factor(fq):.4g} {du.label(fq)}, {d:.4g} {un}  "
            f"State {r.get('State') or '-'}, Status {r.get('Performance') or '-'}")


def build_hinge_state_actors(model: Model, results, case: str, scale: float,
                             frames: Optional[set] = None, scheme: Optional[str] = None) -> List[vtk.vtkProp]:
    """Dots at the yielded hinges of a nonlinear case on its deformed shape, coloured by the
    scheme, and a legend (top left, clear of the axes at the bottom left): the scheme, each
    label shown with its NUMBER OF HINGES, and the elastic ones not drawn.  Each dot inside its
    own member near the end; where several hinges share a member end (M2 and M3 at a column
    end) one dot shows the most severe."""
    from . import hinge_colours as HC
    scheme = scheme or DISPLAY.get("hinges", "performance")
    if scheme not in HC.SCHEMES:
        return []
    marks, shown = hinge_marks(model, results, case, scale, frames, scheme)
    if not shown:
        return []
    out: List[vtk.vtkProp] = []
    order = HC.order(scheme)

    def place(r, xyz=(0.0, 0.0, 0.0)):
        return (r.get("Element"), r.get("End"), round(float(r.get("Distance") or 0.0), 6)) if r.get("Element") is not None else \
            tuple(np.round(np.asarray(xyz, float), 9))
    worst = {}  # one dot per member end (M2 and M3 at a column end: the most severe)
    for cat, xyz, r in marks:
        k = place(r, xyz)
        if k not in worst or order.index(cat) > order.index(worst[k][0]):
            worst[k] = (cat, xyz)
    # (24 Dec 2026, Codex P2-01: every hinge of a place, the elastic ones too, to be told at the pointer)
    places: Dict[tuple, list] = {k: [np.asarray(xyz, float), []] for k, (_c, xyz) in worst.items()}
    pick = DISPLAY.get("hinge_pick")  # (Hinge Results: the hinge picked there - marked though it is elastic)
    if pick:
        for _c, xyz, r in hinge_all(model, results, case, scale, frames, scheme)[0]:
            if (r["Frame"], r.get("Name", "")) == tuple(pick):
                places.setdefault(place(r, xyz), [np.asarray(xyz, float), []])
    for r in shown:
        if place(r) in places:
            places[place(r)][1].append(r)
    for cat in order:
        pts = [xyz for c, xyz in worst.values() if c == cat]
        if not pts:
            continue
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points(np.asarray(pts, float)))
        verts = vtk.vtkCellArray()
        for i in range(len(pts)):
            verts.InsertNextCell(1)
            verts.InsertCellPoint(i)
        poly.SetVerts(verts)
        mp = vtk.vtkPolyDataMapper()
        mp.SetInputData(poly)
        act = vtk.vtkActor()
        act.SetMapper(mp)
        act.GetProperty().SetColor(*(c / 255.0 for c in HC.rgb(scheme, cat)))
        act.GetProperty().SetPointSize(11)
        act.GetProperty().RenderPointsAsSpheresOn()
        act.GetProperty().SetLighting(False)
        out.append(act)
    many = [places[k] for k in worst if len(places[k][1]) > 1]
    if len(many) <= MANY_PLACES:  # (how many hinges the one dot stands for)
        for xyz, rows in many:
            out.append(_beside(f"\u00d7{len(rows)}", xyz, COLORS["text"]))
    for xyz, rows in places.values() if pick else ():
        if any((r["Frame"], r.get("Name", "")) == tuple(pick) for r in rows):
            out.append(_halo(xyz))
            out.append(_beside(str(pick[1] or pick[0]), xyz, HALO, below=True))
    counts = HC.counts(scheme, shown)
    y, dy = 0.97, 0.045
    st = shown_step(results, case)
    try:
        h = results.cases[case].history
        n = len(h.get("steps", [])) if h.get("kind") == "NonlinearStatic" else 0
    except Exception:
        n = 0
    # (22 Dec 2026, Codex's ETABS 21.1 check) State (the curve's part) and Status (acceptance) named
    # apart; the numbers are of hinges; the step of how many
    title = "Hinge status (IO, LS, CP)" if scheme == "performance" else "Hinge state (B, C, D, E)"
    step = (f", step {st + 1} of {n}" if st is not None else (f", step {n} of {n}" if n > 1 else ""))
    out.append(_legend_text(f"{title}: number of hinges{step}", COLORS["text"], 0.01, y))
    words = {}
    if scheme == "performance" and shown:
        from .hinge_dialogs import is_en_hinge
        if all(is_en_hinge(model, r.get("Hinge", "")) for r in shown):
            words = HC.EN_WORDS
    for cat in reversed(order):  # most severe on top
        if cat in counts:
            y -= dy
            out.append(_legend_text(f"{words.get(cat, cat)}   {counts[cat]}",
                                    tuple(c / 255.0 for c in HC.rgb(scheme, cat)), 0.01, y))
    if counts.get("A to B"):
        y -= dy
        out.append(_legend_text(f"A to B   {counts['A to B']}  (elastic, not drawn)", COLORS["text"], 0.01, y,
                                bold=False))
    if len(worst) < len(marks):
        y -= dy
        out.append(_legend_text(f"{len(marks)} yielded hinges at {len(worst)} place{'s' if len(worst) != 1 else ''}: "
                                "one dot per place, the most severe", COLORS["text"], 0.01, y, bold=False, size=11))
    out[0].hinge_places = [v for v in places.values() if v[1]]  # (what the window looks through under the pointer)
    return out


def reaction_shown(row: dict, comp: str) -> float:
    """The reaction drawn and labelled from a Joint reactions row: of a two-valued case the
    larger of its maximum and minimum, with its sign (the maximum alone would hide a
    larger uplift)."""
    a = float(row.get(comp, 0.0))
    b = float(row.get(comp + "Min", a))
    return b if abs(b) > abs(a) else a


def build_reaction_actors(model: Model, results, case: str, labels: bool = True,
                          points: Optional[set] = None) -> List[vtk.vtkProp]:
    """Reaction arrows (forces) at restrained joints with value labels."""
    rows = results.joint_reactions(case)
    if points is not None:
        rows = [r for r in rows if r.get("Point") in points]
    if not rows:
        return []
    ext = model_extent(model)
    shown = reaction_shown
    fmax = max(max(abs(shown(r, "FX")), abs(shown(r, "FY")), abs(shown(r, "FZ"))) for r in rows) or 1.0
    L = 0.12 * ext
    append = vtk.vtkAppendPolyData()
    pts = vtk.vtkPoints()
    texts = vtk.vtkStringArray()
    texts.SetName("labels")

    from ..display_units import DisplayUnits
    du = DisplayUnits.of(model)
    k = du.factor("force")  # labels in the display units

    def fmt(v: float) -> str:  # v in display units
        return "0" if abs(v) < 1e-6 * fmax * k else du.text(v, "force")  # (2026-12-11: its decimals)

    for r in rows:
        p = model.points.get(r.get("Point") or r.get("Joint") or "")
        if p is None:
            continue
        for comp, d in (("FX", (1, 0, 0)), ("FY", (0, 1, 0)), ("FZ", (0, 0, 1))):
            v = shown(r, comp)
            if abs(v) < 1e-9 * fmax:
                continue
            length = L * abs(v) / fmax
            arrow = vtk.vtkArrowSource()
            arrow.SetTipLength(0.3)
            arrow.SetTipRadius(0.08)
            arrow.SetShaftRadius(0.03)
            tf = vtk.vtkTransform()
            sgn = 1.0 if v > 0 else -1.0
            # arrow points in the reaction direction, tail at the joint
            tf.Translate(p.x, p.y, p.z)
            if comp == "FX":
                if sgn < 0:
                    tf.RotateZ(180)
            elif comp == "FY":
                tf.RotateZ(90 * sgn)
            else:
                tf.RotateY(-90 * sgn)
            tf.Scale(length, length, length)
            tpd = vtk.vtkTransformFilter() if hasattr(vtk, "vtkTransformFilter") else vtk.vtkTransformPolyDataFilter()
            tpd.SetTransform(tf)
            tpd.SetInputConnection(arrow.GetOutputPort())
            tpd.Update()
            append.AddInputData(tpd.GetOutput())
        if labels:
            pts.InsertNextPoint(p.x, p.y, p.z)
            texts.InsertNextValue(f"{fmt(shown(r, 'FX') * k)}, {fmt(shown(r, 'FY') * k)}, "
                                  f"{fmt(shown(r, 'FZ') * k)} {du.label('force')}")
    out: List[vtk.vtkProp] = []
    if append.GetNumberOfInputConnections(0):
        append.Update()
        out.append(_actor_from_polydata(append.GetOutput(), COLORS["support"]))
    if labels and pts.GetNumberOfPoints():
        out.append(_text_labels(pts, texts, COLORS["support"], _text_pt(0), background=True))
    return out


def _text_labels(pts: vtk.vtkPoints, texts: vtk.vtkStringArray, color, size: int = 11,
                 background: bool = False, bold: bool = False, priority=None,
                 justify: Optional[Tuple[str, str]] = None) -> vtk.vtkProp:
    """Screen-aligned labels that never overlap (a crowded label is dropped
    until there is room).  ``background`` puts each label on a filled
    rounded box in the window colour, so numbers stay readable over lines,
    fills and arrows (the ETABS / CYPE load display)."""
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.GetPointData().AddArray(texts)
    hier = vtk.vtkPointSetToLabelHierarchy()
    hier.SetInputData(poly)
    hier.SetLabelArrayName("labels")
    if priority is not None:  # the most important labels win where they crowd
        poly.GetPointData().AddArray(priority)
        hier.SetPriorityArrayName(priority.GetName())
    tp = hier.GetTextProperty()
    tp.SetColor(*color)
    tp.SetFontSize(size)
    tp.SetBold(bold or background)
    if justify is not None:  # where the label sits from its point: ("center", "bottom") = above it
        h, v = justify
        {"left": tp.SetJustificationToLeft, "center": tp.SetJustificationToCentered,
         "right": tp.SetJustificationToRight}[h]()
        {"bottom": tp.SetVerticalJustificationToBottom, "center": tp.SetVerticalJustificationToCentered,
         "top": tp.SetVerticalJustificationToTop}[v]()
    mapper = vtk.vtkLabelPlacementMapper()
    mapper.SetInputConnection(hier.GetOutputPort())
    # every label that fits is placed, whatever the zoom: the default level-of-detail
    # traversal of the label octree dropped most of them once the view was zoomed in
    # (a parallel projection zooms by scale, not by moving the camera closer)
    mapper.SetIteratorType(vtk.vtkLabelHierarchy.FULL_SORT)
    mapper.SetMaximumLabelFraction(1.0)
    if background:
        mapper.SetShapeToRoundedRect()
        mapper.SetStyleToFilled()
        mapper.SetBackgroundColor(*COLORS["background_top"])
        mapper.SetBackgroundOpacity(gopacity("label_box"))
        mapper.SetMargin(3)
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    return actor


LOAD_KINDS = ("joint", "frame", "area", "panel")
LOAD_KIND_LABELS = {"joint": "Joint loads", "frame": "Frame loads", "area": "Area loads (panels on floors / walls)",
                    "panel": "Free load panels", "applied": "Panel and area loads as applied to the members"}


def build_panel_actors(model: Model, selected: Optional[set] = None,
                       only_selected: bool = False) -> List[vtk.vtkProp]:
    """Load panels as objects: a dashed outline, a light fill and the span arrow
    (one-way) or a cross (two-way) at the centre.  ``only_selected``: the panels are
    hidden (Display Options) - only the selected ones are drawn."""
    # area loads (panels made from an area) are drawn as loads, not as objects -
    # only a selected one gets its outline
    panels = [pl for pl in getattr(model, "panel_loads", {}).values()
              if (selected and pl.name in selected) or (not pl.area and not only_selected)]
    if not panels:
        return []
    color = COLORS["load"]
    seg = []
    fill_coords, polys = [], vtk.vtkCellArray()
    ext = model_extent(model)
    for pl in panels:
        P = np.asarray(pl.points, float)
        n = len(P)
        if n < 3:
            continue
        for k in range(n):
            seg += [P[k], P[(k + 1) % n]]
        start = len(fill_coords)
        fill_coords += [tuple(p) for p in P]
        polys.InsertNextCell(n)
        for k in range(n):
            polys.InsertCellPoint(start + k)
        c = P.mean(axis=0)
        size = min(0.25 * float(np.max(P.max(axis=0) - P.min(axis=0))), 0.08 * ext)
        if pl.distribution == "one_way" and pl.span_dir is not None:
            d = np.asarray(pl.span_dir, float)
            d /= np.linalg.norm(d) or 1.0
            a, b = c - d * size, c + d * size
            seg += [a, b]
            from .supports import _rot_from_local_axes  # noqa: F401 (keeps import local)
            try:
                from ..mesh.panel_loads import polygon_frame
                _, _, _, nrm = polygon_frame(P)
            except ValueError:
                nrm = np.array([0, 0, 1.0])
            perp = np.cross(nrm, d)
            for tip in (a, b):
                dd = (c - tip)
                dd /= np.linalg.norm(dd) or 1.0
                seg += [tip, tip + dd * size * 0.3 + perp * size * 0.15, tip, tip + dd * size * 0.3 - perp * size * 0.15]
        elif pl.distribution == "two_way":
            try:
                from ..mesh.panel_loads import polygon_frame
                _, e1, e2, _ = polygon_frame(P)
            except ValueError:
                e1, e2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
            for d in (e1, e2, (e1 + e2) / math.sqrt(2), (e1 - e2) / math.sqrt(2)):
                seg += [c - d * size, c + d * size]
    out: List[vtk.vtkProp] = []
    if fill_coords:
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points(np.array(fill_coords, float)))
        poly.SetPolys(polys)
        out.append(_actor_from_polydata(poly, color, opacity=0.12))
    if seg:
        out.append(_dashed_lines_actor(model, seg, color, 2.0))
    # a one-way panel: what carries it (edge strips, cantilevers, parts not carried), as
    # the loads do it - the same bands as a one-way membrane floor
    out += _one_way_band_actors(model, [], [pl.name for pl in panels if pl.distribution == "one_way"])
    if selected:
        sel = []
        for pl in panels:
            if pl.name in selected:
                P = np.asarray(pl.points, float)
                for k in range(len(P)):
                    sel += [P[k], P[(k + 1) % len(P)]]
        if sel:
            out.append(_dashed_lines_actor(model, sel, COLORS["selection"], 4.0))
    return out


def build_strip_actors(model: Model, strips, selected: Optional[set] = None,
                       labels: bool = False) -> List[vtk.vtkProp]:
    """Slab design strips: a light band over the slab (column strips a little stronger
    than middle strips), its outline, and the centre line dashed; layer A and layer B
    in their own colours; selected strips with a thick highlight on the outline."""
    from ..design.strips import strip_outline
    strips = list(strips)
    if not strips:
        return []
    ext = max(model_extent(model), 1.0)
    lift = 2e-4 * ext  # just above the slab fill (no z-fighting in plan)
    out: List[vtk.vtkProp] = []
    groups: Dict[Tuple[str, str], list] = {}
    for ds in strips:
        if len(ds.points) < 2:
            continue
        groups.setdefault((ds.layer, ds.kind), []).append(ds)
    for (layer, kind), items in groups.items():
        color = COLORS["strip_a"] if layer == "A" else COLORS["strip_b"] if layer == "B" else COLORS["text"]
        coords, polys = [], vtk.vtkCellArray()
        edge, centre = [], []
        for ds in items:
            z = float(ds.points[0][2]) + lift
            ring = strip_outline(ds)
            pts = [(float(ds.points[k][0]), float(ds.points[k][1])) for k in range(len(ds.points))]
            # fill: one quadrilateral per segment (a polygon of the whole outline can
            # cross itself at a sharp turn)
            from ..design.strips import strip_quads
            for q in strip_quads(ds):
                start = len(coords)
                coords += [(x, y, z) for x, y in q]
                polys.InsertNextCell(4)
                for k in range(4):
                    polys.InsertCellPoint(start + k)
            for k in range(len(ring)):
                a, b = ring[k], ring[(k + 1) % len(ring)]
                edge += [(a[0], a[1], z), (b[0], b[1], z)]
            for a, b in zip(pts[:-1], pts[1:]):
                centre += [(a[0], a[1], z), (b[0], b[1], z)]
        if coords and kind == "Column":  # (middle strips: outline only - the two layers stay readable)
            poly = vtk.vtkPolyData()
            poly.SetPoints(_points(np.array(coords, float)))
            poly.SetPolys(polys)
            out.append(_actor_from_polydata(poly, color, opacity=0.18, lighting=False))
        if edge:
            poly = vtk.vtkPolyData()
            C = np.array(edge, float)
            poly.SetPoints(_points(C))
            poly.SetLines(_cells(np.arange(0, len(C) + 1, 2), np.arange(len(C))))
            out.append(_actor_from_polydata(poly, color, 1.0 if kind == "Middle" else 1.5, lighting=False))
        if centre:
            out.append(_dashed_lines_actor(model, centre, color, 1.5 if kind == "Column" else 1.0))
    if selected:
        sel = []
        for ds in strips:
            if ds.name in selected and len(ds.points) >= 2:
                z = float(ds.points[0][2]) + 2 * lift
                ring = strip_outline(ds)
                for k in range(len(ring)):
                    a, b = ring[k], ring[(k + 1) % len(ring)]
                    sel += [(a[0], a[1], z), (b[0], b[1], z)]
        if sel:
            out.append(_dashed_lines_actor(model, sel, COLORS["selection"], 4.0))
    if labels:
        pts = vtk.vtkPoints()
        names = vtk.vtkStringArray()
        names.SetName("labels")
        for ds in strips:
            if len(ds.points) < 2:
                continue
            k = (len(ds.points) - 1) // 2
            a, b = ds.points[k], ds.points[k + 1]
            pts.InsertNextPoint((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, float(a[2]) + 2 * lift)
            names.InsertNextValue(ds.label or ds.name)
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.GetPointData().AddArray(names)
        hier = vtk.vtkPointSetToLabelHierarchy()
        hier.SetInputData(poly)
        hier.SetLabelArrayName("labels")
        hier.GetTextProperty().SetColor(*COLORS["text"])
        hier.GetTextProperty().SetFontSize(_text_pt(1))
        mapper = vtk.vtkLabelPlacementMapper()
        mapper.SetInputConnection(hier.GetOutputPort())
        actor = vtk.vtkActor2D()
        actor.SetMapper(mapper)
        out.append(actor)
    return out


VIEW_NORMALS = {"plan": (0.0, 0.0, 1.0), "xz": (0.0, 1.0, 0.0), "yz": (1.0, 0.0, 0.0)}


def fmt_value(v: float) -> str:
    """Load value for a label: 3-4 significant digits, no exponent for ordinary
    magnitudes, no trailing zeros ("12.5", "-30", "0.75", "1.25e+04")."""
    v = float(v)
    if v == 0:
        return "0"
    a = abs(v)
    if 1e-3 <= a < 1e5:
        digits = max(0, 3 - int(math.floor(math.log10(a))))
        txt = f"{v:.{digits}f}"
        if "." in txt:
            txt = txt.rstrip("0").rstrip(".")
        return txt
    return f"{v:.3g}"


def _unit_text(model: Model, quantity: str) -> str:
    try:
        u = model.units.shown(quantity)
    except Exception:
        return ""
    return u.replace("^2", "²").replace("^3", "³")


def _panel_in_view(P: np.ndarray, view: str, level: Optional[float], tol: float) -> bool:
    if view not in VIEW_NORMALS or level is None:
        return True
    k = {"plan": 2, "xz": 1, "yz": 0}[view]
    return bool(np.all(np.abs(P[:, k] - level) <= tol))


def build_load_actors(model: Model, pattern, frames: Optional[set] = None, areas: Optional[set] = None,
                      points: Optional[set] = None, kinds: Optional[set] = None, view: str = "3d",
                      level: Optional[float] = None) -> List[vtk.vtkProp]:
    """Assigned loads of one pattern, drawn the way ETABS / CYPE 3D do:

    - frame distributed loads: a filled load diagram (trapezoid) with arrows
      pointing at the member and one label "12.5 kN/m" at the diagram's edge;
    - frame point loads and joint loads: a bold arrow with "30 kN";
    - area / panel loads: a few arrows and one label "2.5 kN/m²" at the centre.

    ``view`` ("plan", "xz", "yz" or "3d") is the window the loads are drawn in.
    A load along the line of sight (gravity in a plan) cannot be seen as an
    arrow: frame diagrams are turned into the view plane (as ETABS does in plan),
    and point / joint loads get the CAD symbol for a force into the screen
    (circle with a cross) or out of it (circle with a dot).  ``level`` with a 2D
    ``view`` keeps only the free load panels lying in that plane.

    ``kinds`` (subset of LOAD_KINDS + "applied") selects what is drawn: "panel"
    draws the panel loads on their panels, "applied" draws them as the line
    loads they become on the members (the CYPE 3D display after distribution)."""
    kinds = set(LOAD_KINDS) if kinds is None else set(kinds)
    # ``pattern``: one load pattern, or {pattern: factor} - several patterns, a load case or a
    # combination (Load > Show Loads).  Values are drawn times their factor; with more than one
    # pattern each label names its pattern (loads are drawn per assignment, not added up)
    factors = {pattern: 1.0} if isinstance(pattern, str) else {str(k): float(v) for k, v in dict(pattern).items()}
    many = len(factors) > 1

    def tag(pat, text):
        f = factors.get(pat, 1.0)
        if not many and abs(f - 1.0) < 1e-12:
            return text
        return (f"{pat}: " if abs(f - 1.0) < 1e-12 else f"{f:g}×{pat}: ") + text
    ext = model_extent(model)
    L = 0.06 * ext * gsize("load_size")
    nview = np.array(VIEW_NORMALS[view], float) if view in VIEW_NORMALS else None
    # values in the display units (Options > Display Units: e.g. kgf/m, tonf, kgf/m^2)
    from ..display_units import DisplayUnits
    du = DisplayUnits.of(model)
    pretty = lambda t: t.replace("^2", "²").replace("^3", "³")  # noqa: E731
    u_line, u_force, u_area, u_moment = (pretty(du.label(i)) for i in ("line_load", "force", "area_load", "moment"))
    kL, kF, kA, kM = (du.factor(i) for i in ("line_load", "force", "area_load", "moment"))
    lines_coords, lines = [], vtk.vtkCellArray()
    head_coords, heads = [], vtk.vtkCellArray()  # solid arrow heads
    fill_coords, fills = [], vtk.vtkCellArray()  # translucent load diagrams
    pts = vtk.vtkPoints()
    texts = vtk.vtkStringArray()
    texts.SetName("labels")

    def seg(a, b):
        k = len(lines_coords)
        lines_coords.extend([tuple(a), tuple(b)])
        lines.InsertNextCell(2)
        lines.InsertCellPoint(k)
        lines.InsertCellPoint(k + 1)

    def poly_into(coords, cells, ring):
        k = len(coords)
        coords.extend(tuple(p) for p in ring)
        cells.InsertNextCell(len(ring))
        for j in range(len(ring)):
            cells.InsertCellPoint(k + j)

    def label(at, text):
        pts.InsertNextPoint(*np.asarray(at, float))
        texts.InsertNextValue(text)

    from ..mesh.geometry import cross3 as _cross3

    def side_of(d):
        """A unit vector perpendicular to ``d``, in the view plane when there is one."""
        if nview is not None:
            perp = _cross3(d, nview)
        else:
            perp = _cross3(d, (0, 0, 1))
            if np.linalg.norm(perp) < 1e-6:
                perp = _cross3(d, (0, 1, 0))
        n = np.linalg.norm(perp)
        return perp / n if n > 1e-9 else np.array([1.0, 0, 0])

    def along_sight(d) -> bool:
        return nview is not None and abs(float(np.dot(d, nview))) > 0.9

    def arrow(tip, direction, length, head: float = 0.22):
        d = np.asarray(direction, float)
        n = np.linalg.norm(d)
        if n < 1e-12 or length <= 0:
            return
        d = d / n
        tip = np.asarray(tip, float)
        h = min(head * L, 0.5 * length)
        seg(tip - d * length, tip - d * h * 0.8)
        perp = side_of(d)
        poly_into(head_coords, heads, [tip, tip - d * h + perp * h * 0.42, tip - d * h - perp * h * 0.42])

    def sight_symbol(at, sign_into: bool, radius: float):
        """CAD symbol of a force along the line of sight: circle + cross (into
        the screen) or circle + dot (towards the viewer)."""
        at = np.asarray(at, float)
        e1 = side_of(nview)
        e2 = _cross3(nview, e1)
        ring = [at + radius * (math.cos(t) * e1 + math.sin(t) * e2) for t in np.linspace(0, 2 * math.pi, 25)]
        for a, b in zip(ring[:-1], ring[1:]):
            seg(a, b)
        if sign_into:
            r = radius * 0.7
            seg(at - r * (e1 + e2) / math.sqrt(2), at + r * (e1 + e2) / math.sqrt(2))
            seg(at - r * (e1 - e2) / math.sqrt(2), at + r * (e1 - e2) / math.sqrt(2))
        else:
            dot = [at + radius * 0.25 * (math.cos(t) * e1 + math.sin(t) * e2) for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
            poly_into(head_coords, heads, dot)

    def point_force(at, force, text):
        """A concentrated force at ``at`` (arrow, or the sight symbol) and its label."""
        f = np.asarray(force, float)
        n = np.linalg.norm(f)
        if n < 1e-12:
            return
        d = f / n
        if along_sight(d):
            r = 0.26 * L
            sight_symbol(at, float(np.dot(d, nview)) < 0, r)
            label(np.asarray(at) + side_of(nview) * r * 1.6 + np.cross(nview, side_of(nview)) * r * 1.6, text)
        else:
            arrow(at, d, L)
            label(np.asarray(at) - d * L * 1.1, text)

    def direction_vector(direction: str, axes=None):
        dirs = {"gravity": (0, 0, -1), "x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "-x": (-1, 0, 0),
                "-y": (0, -1, 0)}
        key = direction.lower().replace(" ", "")
        if key.startswith("vec:"):
            v = np.array([float(x) for x in key[4:].split(",")], float)
            return v / (np.linalg.norm(v) or 1.0)
        if key.endswith("projected"):
            key = key[: -len("projected")]
        if key in dirs:
            return np.array(dirs[key], float)
        if axes is not None and key in ("local1", "1"):
            return axes[0]
        if axes is not None and key in ("local2", "2"):
            return axes[1]
        if axes is not None and key in ("local3", "3"):
            return axes[2]
        return np.array((0, 0, -1), float)

    # ---- joint loads --------------------------------------------------------------
    for p in model.points.values():
        if "joint" not in kinds or (points is not None and p.name not in points):
            continue
        for ld in p.loads:
            if ld.pattern not in factors:
                continue
            fac = factors[ld.pattern]
            f = np.asarray(ld.force, float) * fac
            m = np.asarray(getattr(ld, "moment", (0, 0, 0)), float) * fac
            parts = [f"F{ax}={fmt_value(v * kF)}" for ax, v in zip("xyz", f) if v]
            if len(parts) == 1 and np.count_nonzero(f) == 1:
                parts = [f"{fmt_value(abs(float(f[np.nonzero(f)[0][0]])) * kF)} {u_force}"]
            elif parts:
                parts[-1] += f" {u_force}"
            mparts = [f"M{ax}={fmt_value(v * kM)}" for ax, v in zip("xyz", m) if v]
            if mparts:
                mparts[-1] += f" {u_moment}"
            text = tag(ld.pattern, "  ".join(parts + mparts))
            if np.linalg.norm(f) > 0:
                point_force((p.x, p.y, p.z), f, text)
            elif mparts:
                label((p.x, p.y, p.z), text)

    # ---- frame loads --------------------------------------------------------------
    from ..mesh.geometry import frame_axes
    derived: Dict[str, list] = {}
    if "applied" in kinds and getattr(model, "panel_loads", None):
        try:
            from ..mesh.panel_loads import panel_loads_to_members
            derived, _, _ = panel_loads_to_members(model)
        except Exception as exc:  # display must not fail on a bad panel
            print("panel load display:", exc)
    for fr in model.frames.values():
        if frames is not None and fr.name not in frames:
            continue
        a = np.array(model.points[fr.point_i].xyz)
        b = np.array(model.points[fr.point_j].xyz)
        length = float(np.linalg.norm(b - a))
        if length < 1e-12:
            continue
        axes = frame_axes(a, b, fr.angle)
        loads = (list(fr.loads) if "frame" in kinds else []) + derived.get(fr.name, [])
        dl = [ld for ld in derived.get(fr.name, []) if ld.pattern in factors]
        stacked = 0  # several distributed loads on one member: stack the diagrams
        for ld in loads:
            if ld.pattern not in factors or getattr(ld, "load_type", "Force") != "Force":
                continue
            fac = factors[ld.pattern]
            d = direction_vector(ld.direction, axes)
            rel = (lambda x: x / length) if getattr(ld, "absolute", False) else (lambda x: x)
            if ld.kind == "point":
                v = float(ld.value_a) * fac
                if v:
                    x = a + (b - a) * min(max(rel(float(ld.rel_a)), 0.0), 1.0)
                    point_force(x, d * np.sign(v), tag(ld.pattern, f"{fmt_value(abs(v) * kF)} {u_force}"))
                continue
            if ld.kind != "distributed":
                continue
            ra, rb = rel(float(ld.rel_a)), rel(float(ld.rel_b))
            va, vb = float(ld.value_a) * fac, float(ld.value_b) * fac
            vmax = max(abs(va), abs(vb))
            if vmax == 0:
                continue
            # the side the diagram is drawn on: against the load (arrows hit the
            # member); along the line of sight, turned into the view plane
            sgn = 1.0 if (va + vb) >= 0 else -1.0
            if along_sight(d):
                push = -side_of((b - a) / length)  # arrows "push" towards the member
            else:
                push = d * sgn
            off = push * stacked * L * 0.15
            H = L * 0.8
            n = int(max(2, min(10, round(length * abs(rb - ra) / (0.45 * L)))))
            base, top = [], []
            for k in range(n + 1):
                t = ra + (rb - ra) * k / n
                v = va + (vb - va) * k / n
                x = a + (b - a) * t - off
                h = H * abs(v) / vmax
                base.append(x)
                top.append(x - push * h)
                if abs(v) > 1e-12 * vmax:
                    arrow(x, push, h)
            poly_into(fill_coords, fills, base + top[::-1])
            for p0, p1 in zip(top[:-1], top[1:]):
                seg(p0, p1)
            seg(base[0], top[0])
            seg(base[-1], top[-1])
            stacked += 1
            if ld in dl:
                continue  # panel loads on the member are labelled once, below
            txt = tag(ld.pattern, f"{fmt_value(va * kL)} {u_line}" if va == vb
                      else f"{fmt_value(va * kL)} → {fmt_value(vb * kL)} {u_line}")
            mid = 0.5 * (base[0] + base[-1]) - push * H * 1.25
            label(mid, txt)
        if dl:  # one label per member for the panel loads: the peak intensity
            peak = max(max(abs(ld.value_a), abs(ld.value_b)) * abs(factors[ld.pattern]) for ld in dl)
            label(a + (b - a) * 0.5, f"max {fmt_value(peak * kL)} {u_line}")

    # ---- area and panel loads -------------------------------------------------------
    from ..mesh.panel_loads import panel_direction, polygon_frame, point_in_poly2
    tol = max(model.options.merge_tolerance, 1e-6) * 10
    for pl in getattr(model, "panel_loads", {}).values():
        # an area load (panel made from an area) shows with the area loads, a free panel as a panel
        if ("area" if pl.area else "panel") not in kinds:
            continue
        if pl.area and areas is not None and pl.area not in areas:
            continue
        if pl.area and pl.area in model.areas:
            P = np.array([model.points[n].xyz for n in model.areas[pl.area].points], float)
        else:
            P = np.asarray(pl.points, float)
        if len(P) < 3:
            continue
        if not pl.area and not _panel_in_view(P, view, level, tol):
            continue
        try:
            o, e1, e2, _ = polygon_frame(P)
        except ValueError:
            continue
        P2 = np.array([[(p - o) @ e1, (p - o) @ e2] for p in P])
        c2 = P2.mean(axis=0)
        c = o + c2[0] * e1 + c2[1] * e2
        for case in pl.loads:
            if case.pattern not in factors:
                continue
            fac = factors[case.pattern]
            try:
                d, _ = panel_direction(P, case.direction)
            except ValueError:
                d = np.array([0, 0, -1.0])
            v = (case.value if not case.varying else 0.5 * (case.value_lower + case.value_upper)) * fac
            if v == 0:
                continue
            dd = d * np.sign(v)
            if not along_sight(dd):
                # a few arrows over the panel (interior points of a 4 x 4 grid)
                lo2, hi2 = P2.min(axis=0), P2.max(axis=0)
                g = 4
                for i in range(1, g):
                    for j in range(1, g):
                        q2 = lo2 + (hi2 - lo2) * (i / g, j / g)
                        if point_in_poly2(q2, P2, 1e-6 * ext):
                            arrow(o + q2[0] * e1 + q2[1] * e2, dd, L * 0.6)
                at = c - dd * L * 0.75
            else:
                at = c
            value = tag(case.pattern, f"{fmt_value(abs(case.value * fac) * kA)} {u_area}" if not case.varying else
                        f"{fmt_value(case.value_lower * fac * kA)} → {fmt_value(case.value_upper * fac * kA)} {u_area}")
            dist = {"one_way": "1-way", "two_way": "2-way"}.get(pl.distribution, "")
            if pl.area and pl.distribution == "shells":
                label(at, value)  # an ordinary area load: just its value
            else:
                label(at, f"{pl.name}: {value}" + (f" ({dist})" if dist else ""))
    for ar in model.areas.values():  # legacy area loads (files older than schema 2.1)
        if "area" not in kinds or (areas is not None and ar.name not in areas):
            continue
        xyz = np.array([model.points[n].xyz for n in ar.points])
        c = xyz.mean(axis=0)
        for ld in ar.loads:
            if ld.pattern not in factors:
                continue
            d = direction_vector(ld.direction)
            v = float(ld.value) * factors[ld.pattern]
            if v == 0:
                continue
            dd = d * np.sign(v)
            if not along_sight(dd):
                for n in list(ar.points):
                    q = np.array(model.points[n].xyz)
                    arrow(c + (q - c) * 0.6, dd, L * 0.6)
                arrow(c, dd, L * 0.6)
                label(c - dd * L * 0.75, f"{fmt_value(abs(v) * kA)} {u_area}")
            else:
                label(c, f"{fmt_value(abs(v) * kA)} {u_area}")

    out: List[vtk.vtkProp] = []
    color = COLORS["load"]
    if fill_coords:
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points(np.array(fill_coords, float)))
        poly.SetPolys(fills)
        out.append(_actor_from_polydata(poly, color, opacity=gopacity("load_fill"), lighting=False))
    if lines_coords:
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points(np.array(lines_coords, float)))
        poly.SetLines(lines)
        out.append(_actor_from_polydata(poly, color, 2.0, lighting=False))
    if head_coords:
        poly = vtk.vtkPolyData()
        poly.SetPoints(_points(np.array(head_coords, float)))
        poly.SetPolys(heads)
        out.append(_actor_from_polydata(poly, color, lighting=False))
    if pts.GetNumberOfPoints():
        out.append(_text_labels(pts, texts, color, int(round(gsize("load_text"))), background=True))
    return out


# every build_* function computes the model-wide sizes once (see _memo_model)
for _name, _fn in list(globals().items()):
    if _name.startswith("build_") and callable(_fn):
        globals()[_name] = _memo_model(_fn)
del _name, _fn
