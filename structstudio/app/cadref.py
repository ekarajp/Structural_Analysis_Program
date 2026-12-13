"""CAD references (DXF drawings and PDF sheets to draw over) in the application.

* the drawing of a reference: read from the linked file or from the copy embedded in the
  model (:func:`drawing_of`), kept until the file is reloaded;
* its picture in a window (:func:`build_actor`): the visible layers as lines in the view
  plane, grey / in the drawing's colours, over or under the model;
* snapping to it (:class:`RefSnapper`): ends, midpoints, intersections, centres, the
  nearest point and the perpendicular foot on its lines;
* the commands: add, delete, change, move, turn, scale, align - each one undo step that
  keeps the analysis results (a reference is no part of the structure).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..io.curves import Curves
from ..io.dxf_read import K_ARC, PT_CENTER, PT_END, PT_INSERT, PT_POINT, Drawing, DxfError, layer_key, read_dxf
from ..io.pdf_read import is_pdf, read_pdf
from ..model import Model, ModelError
from ..model.references import Blob, CadReference, align_two_points

EMBED_LIMIT = 60 * 1024 * 1024  # bytes: a larger drawing stays linked
_CACHE: Dict[tuple, Tuple[Optional[Drawing], str]] = {}
_STAMPS: Dict[tuple, Tuple[int, int]] = {}


def read_drawing(source, page: int = 1) -> Drawing:
    """A drawing file (a path, or its bytes): a DXF file, or page ``page`` of a PDF - told
    by what the file holds, not by its name.  Raises DxfError with a message for the user."""
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        try:
            with open(source, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            raise DxfError(f"The file cannot be read: {exc}") from None
    drawing = read_pdf(data, page) if is_pdf(data) else read_dxf(data)
    drawing.source_sha256 = hashlib.sha256(data).hexdigest()
    return drawing


def first_drawing(source, page: int = 1, limit: int = 200) -> Drawing:
    """The drawing of a file as :func:`read_drawing` - except that a PDF whose page ``page``
    has no lines (a cover sheet, a blank page) gives the first page after it that has
    some; its ``note`` says which pages were passed over.  Raises DxfError as read_drawing
    when no page up to ``limit`` has lines."""
    if not isinstance(source, (bytes, bytearray)):
        with open(source, "rb") as fh:
            source = fh.read()
    try:
        return read_drawing(source, page)
    except DxfError as first:
        if not is_pdf(source) or "has no lines" not in str(first):
            raise
        k = page + 1
        while k <= page + limit:
            try:
                dwg = read_drawing(source, k)
            except DxfError as exc:
                if "has no lines" not in str(exc):
                    raise
                k += 1
                continue
            if dwg.page != k:  # (past the last page: the last again)
                break
            dwg.note = (f"Page {page} has no lines" if k == page + 1 else f"Pages {page} to {k - 1} have no lines") + \
                f": page {k} is shown (choose another page above)"
            return dwg
        raise first


def _file_key(path: str, page: int = 1) -> tuple:
    return ("file", os.path.normcase(os.path.abspath(path)), int(page))


def _remember(path: str, page: int, dwg: Optional[Drawing], why: str = "") -> None:
    key = _file_key(path, page)
    _CACHE[key] = (dwg, why)
    try:
        st = os.stat(path)
        _STAMPS[key] = (st.st_mtime_ns, st.st_size)
    except OSError:
        _STAMPS.pop(key, None)


def forget() -> None:
    """Another model was opened: no drawing read for the last one is kept."""
    _CACHE.clear()
    _STAMPS.clear()


# ----------------------------------------------------------------------- the drawing
def _beside(ref: CadReference, model_path: Optional[str]) -> Optional[str]:
    """The file the reference's relative path names from where the model file is (None:
    no relative path / no model file)."""
    if not (ref.rel_path and model_path):
        return None
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(model_path)),
                                         ref.rel_path.replace("\\", "/")))


def linked_path(ref: CadReference, model_path: Optional[str]) -> Optional[str]:
    """The file of a linked reference: the one its relative path names from the model
    file - the project's own, when a project (model and drawings) was moved or copied -
    else the one it was chosen from.  None when neither is there."""
    p = _beside(ref, model_path)
    if p is not None and os.path.isfile(p):
        return p
    if ref.path and os.path.isfile(ref.path):
        return ref.path
    return None


def other_file(ref: CadReference, model_path: Optional[str]) -> Optional[str]:
    """When the file beside the model is used and the one the reference was chosen from is
    there too and is another file (a copied project): that one (to say which is used)."""
    p = _beside(ref, model_path)
    if p is None or not os.path.isfile(p) or not ref.path or not os.path.isfile(ref.path):
        return None
    try:
        if os.path.samefile(p, ref.path):
            return None
    except OSError:
        return None
    return ref.path


def source_of(ref: CadReference, model: Model, model_path: Optional[str]) -> Tuple[str, Optional[str]]:
    """("file", path) | ("embedded", key) | ("missing", None): where the drawing is read
    from - the linked file first (it may be newer), then the copy in the model."""
    if ref.path or ref.rel_path:
        p = linked_path(ref, model_path)
        if p is not None:
            return "file", p
    blob = model.attachments.get(ref.embedded) if ref.embedded else None
    if blob is not None and blob.stored_size:
        return "embedded", blob.key
    return "missing", None


def drawing_of(ref: CadReference, model: Model, model_path: Optional[str] = None) -> Tuple[Optional[Drawing], str]:
    """(drawing, "") or (None, why it cannot be shown).  A file is read once; see
    :func:`reload`.  A linked file that cannot be read (damaged, being written) gives way
    to the copy in the model, when there is one."""
    kind, where = source_of(ref, model, model_path)
    if kind == "missing":
        return None, f"the file is not found ({ref.path or ref.rel_path or 'no file'})"
    page = int(getattr(ref, "page", 1) or 1)
    if kind == "file":
        key = _file_key(where, page)
        got = _CACHE.get(key)
        if got is None:
            try:
                got = (read_drawing(where, page), "")
            except DxfError as exc:
                got = (None, str(exc))
            _remember(where, page, *got)
        if got[0] is not None:
            return got
        blob = model.attachments.get(ref.embedded) if ref.embedded else None
        if blob is None or not blob.stored_size:
            return got
        where = blob.key  # (the linked file cannot be read: the copy in the model)
    key = ("embedded", where, page)
    got = _CACHE.get(key)
    if got is None:
        try:
            got = (read_drawing(model.attachments[where].data, page), "")
        except DxfError as exc:
            got = (None, str(exc))
        _CACHE[key] = got
    return got


def fallback_of(ref: CadReference, model: Model, model_path: Optional[str] = None) -> Optional[str]:
    """Why the linked file of a reference cannot be read, when the copy in the model is
    shown in its place (None: it is not).  The copy may be of an older version."""
    kind, where = source_of(ref, model, model_path)
    if kind != "file" or not ref.embedded:
        return None
    got = _CACHE.get(_file_key(where, int(getattr(ref, "page", 1) or 1)))
    if got is None or got[0] is not None:
        return None
    return f"{where}: {got[1]}"


def copy_age(ref: CadReference, model: Model) -> str:
    """When the copy in the model was taken ("" when that is not recorded)."""
    b = model.attachments.get(ref.embedded) if ref.embedded else None
    return getattr(b, "when", "") or "" if b is not None else ""


def changed_on_disk(ref: CadReference, model: Model, model_path: Optional[str] = None) -> bool:
    """The linked file was written again since it was read."""
    kind, where = source_of(ref, model, model_path)
    if kind != "file":
        return False
    old = _STAMPS.get(_file_key(where, int(getattr(ref, "page", 1) or 1)))
    if old is None:
        return False
    try:
        st = os.stat(where)
    except OSError:
        return False
    return (st.st_mtime_ns, st.st_size) != old


def reload(ref: Optional[CadReference] = None, model: Optional[Model] = None, model_path: Optional[str] = None) -> None:
    """Read the linked file(s) again at the next use (all files without ``ref``)."""
    if ref is None or model is None:
        for k in [k for k in _CACHE if k[0] == "file"]:
            _CACHE.pop(k, None)
        return
    kind, where = source_of(ref, model, model_path)
    if kind == "file":
        path = os.path.normcase(os.path.abspath(where))
        for k in [k for k in _CACHE if k[0] == "file" and k[1] == path]:
            _CACHE.pop(k, None)


def refresh_embedded(doc, names: Optional[Sequence[str]] = None, model_path: Optional[str] = None,
                     changes: Optional[Dict[str, dict]] = None, title: str = "Reload Reference") -> List[str]:
    """Reload of references that are linked *and* embedded: the copies in the model
    follow their files (else the model sent alone would show the old drawing).  Returns
    the names whose copy was replaced.  ``changes``: fields to set as well, per reference
    (what :func:`reload_check` found) - one undo step for all."""
    changes = {nm: ch for nm, ch in (changes or {}).items() if ch and nm in doc.model.references}
    m = doc.model
    fresh: Dict[str, Blob] = {}
    for name, ref in references_of(m).items():
        if (names is not None and name not in names) or not ref.embedded:
            continue
        kind, where = source_of(ref, m, model_path)
        if kind != "file":
            continue
        try:
            with open(where, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if len(data) > EMBED_LIMIT:
            continue
        blob = Blob(data, os.path.basename(where))
        if blob.key == ref.embedded:
            continue
        page = int(getattr(ref, "page", 1) or 1)
        drawing_of(ref, m, model_path)
        dwg = (_CACHE.get(_file_key(where, page)) or (None, ""))[0]
        if dwg is None:
            continue  # (the file cannot be read now: the copy that can is kept)
        _CACHE[("embedded", blob.key, page)] = (dwg, "")
        fresh[name] = blob
    if not fresh and not changes:
        return []

    def mutate(model: Model):
        for name, blob in fresh.items():
            model.attachments[blob.key] = blob
            model.references[name].embedded = blob.key
        for name, ch in changes.items():
            for k, v in ch.items():
                setattr(model.references[name], k, v)
        _prune_attachments(model)

    _edit(doc, mutate, title)
    return sorted(fresh)


def visible_layers(ref: CadReference, dwg: Drawing) -> np.ndarray:
    """True per layer of the drawing: shown."""
    return layers_on(dwg, ref.layers_off)


def layers_on(dwg: Drawing, layers_off) -> np.ndarray:
    """True per layer of the drawing that is not in ``layers_off`` (names as CAD compares
    them: in any case, \\U+0E41 as the letter - as a model saved before wrote some)."""
    off = {layer_key(n) for n in (layers_off or ())}
    return np.array([layer_key(name) not in off for name in dwg.layers], bool)


def seg_shown(dwg: Drawing, on: np.ndarray) -> np.ndarray:
    """True per segment that is drawn with the layers ``on``: its layer on - and the frozen
    layer of an insert it is in, when it is in one (CAD hides all of such a block)."""
    if not len(dwg.seg):
        return np.zeros(0, bool)
    m = on[dwg.seg_layer]
    h = getattr(dwg, "seg_host", None)
    if h is not None and len(h) == len(m):
        m &= (h < 0) | on[np.maximum(h, 0)]
    return m


def pts_shown(dwg: Drawing, on: np.ndarray) -> np.ndarray:
    """The same for the snap points."""
    if not len(dwg.pts):
        return np.zeros(0, bool)
    m = on[dwg.pts_layer]
    h = getattr(dwg, "pts_host", None)
    if h is not None and len(h) == len(m):
        m &= (h < 0) | on[np.maximum(h, 0)]
    return m


def text_layer(dwg: Drawing, k: int, lay: int) -> int:
    """The layer text ``k`` is shown with: that of the frozen insert it is in, else its own."""
    h = getattr(dwg, "text_host", None)
    if h and k < len(h) and h[k] >= 0:
        return int(h[k])
    return int(lay)


def plane_to_world(view: str, value: float, UV: np.ndarray) -> np.ndarray:
    UV = np.asarray(UV, float).reshape(-1, 2)
    out = np.empty((len(UV), 3))
    if view == "plan":
        out[:, 0], out[:, 1], out[:, 2] = UV[:, 0], UV[:, 1], value
    elif view == "xz":
        out[:, 0], out[:, 1], out[:, 2] = UV[:, 0], value, UV[:, 1]
    else:
        out[:, 0], out[:, 1], out[:, 2] = value, UV[:, 0], UV[:, 1]
    return out


def placed(ref: CadReference, length_unit: str, XY: np.ndarray) -> np.ndarray:
    """File points (N, 2) -> view plane (N, 2)."""
    (a, b, tx), (c, d, ty) = ref.matrix(length_unit)
    XY = np.asarray(XY, float).reshape(-1, 2)
    return np.column_stack([a * XY[:, 0] + b * XY[:, 1] + tx, c * XY[:, 0] + d * XY[:, 1] + ty])


def outline(ref: CadReference, dwg: Drawing, length_unit: str) -> Optional[np.ndarray]:
    """The four corners (view plane) of the box around the shown line work; None: nothing."""
    on = visible_layers(ref, dwg)
    m = seg_shown(dwg, on)
    pm = pts_shown(dwg, on)
    P = dwg.pts[pm & (dwg.pts_kind == PT_POINT)] if len(dwg.pts) else np.zeros((0, 2))  # (survey points too)
    if not m.any() and not len(P):
        return None
    s = dwg.seg[m]
    xs = [s[:, 0].min(), s[:, 2].min(), s[:, 0].max(), s[:, 2].max()] if len(s) else []
    ys = [s[:, 1].min(), s[:, 3].min(), s[:, 1].max(), s[:, 3].max()] if len(s) else []
    if len(P):
        xs += [P[:, 0].min(), P[:, 0].max()]
        ys += [P[:, 1].min(), P[:, 1].max()]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return placed(ref, length_unit, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))


# ------------------------------------------------------------------------ the picture
def _lum(rgb) -> float:
    return (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0


MAX_TEXT_SEGMENTS = 1_500_000
_GLYPH_PX = 100.0
_TEXT_PATHS: Dict[str, Tuple[np.ndarray, float]] = {}
_TEXT_FONT: list = []


def _text_path(string: str) -> Tuple[np.ndarray, float]:
    """(the outlines of ``string`` as segments (K, 4), y up, baseline at 0, letters _GLYPH_PX
    high as a font size; its width) - drawn with the program's font, so any script the
    computer has a font for is written (Thai too)."""
    got = _TEXT_PATHS.get(string)
    if got is not None:
        return got
    from PySide6 import QtGui
    if not _TEXT_FONT:
        font = QtGui.QFont()
        font.setFamilies(["Tahoma", "Segoe UI", "Arial", "DejaVu Sans"])
        font.setStyleHint(QtGui.QFont.SansSerif)
        font.setPixelSize(int(_GLYPH_PX))
        fm = QtGui.QFontMetricsF(font)
        _TEXT_FONT.extend([font, fm, float(fm.capHeight()) or 0.72 * _GLYPH_PX])
    font, fm = _TEXT_FONT[0], _TEXT_FONT[1]
    path = QtGui.QPainterPath()
    path.addText(0.0, 0.0, font, string)
    segs = []
    for poly in path.toSubpathPolygons():
        P = np.array([(q.x(), -q.y()) for q in poly], float)
        if len(P) < 2:
            continue
        # (a letter is read from far fewer points than its outline is made of)
        keep = [0]
        for k in range(1, len(P) - 1):
            if abs(P[k, 0] - P[keep[-1], 0]) + abs(P[k, 1] - P[keep[-1], 1]) >= 6.0:
                keep.append(k)
        keep.append(len(P) - 1)
        P = P[keep]
        segs.append(np.hstack([P[:-1], P[1:]]))
    out = (np.vstack(segs) if segs else np.zeros((0, 4)), float(fm.horizontalAdvance(string)))
    if len(_TEXT_PATHS) > 20000:
        _TEXT_PATHS.clear()
    _TEXT_PATHS[string] = out
    return out


def text_segments(dwg: Drawing) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The texts of a drawing as line work to draw (never to snap to): (segments (M, 4) in
    file coordinates, layer index per segment, RGB per segment).  Worked out once per
    drawing; empty without a display (no fonts to draw with)."""
    got = getattr(dwg, "_text_segments", None)
    if got is not None:
        return got
    empty = (np.zeros((0, 4)), np.zeros(0, np.int32), np.zeros((0, 3), np.uint8))
    if not getattr(dwg, "texts", None):
        return empty
    try:
        from PySide6 import QtGui
        if QtGui.QGuiApplication.instance() is None:
            return empty
    except ImportError:
        return empty
    segs, lays, cols = [], [], []
    total = 0
    for k_, (x, y, h, ang, string, lay, rgb, across, up, width, wf) in enumerate(dwg.texts):
        lay = text_layer(dwg, k_, lay)  # (the layer that shows it: see text_layer)
        U, w_px = _text_path(string)
        if not len(U) or not h > 0:
            continue
        cap = _TEXT_FONT[2]
        sy = h / cap
        sx = (width / w_px) if (width > 0 and w_px > 0) else sy * (wf or 1.0)
        dx = -0.5 * across * w_px * sx
        dy = {0: 0.0, 1: 0.22 * h, 2: -0.5 * h, 3: -h}.get(up, 0.0)
        a = math.radians(ang)
        c, sn = math.cos(a), math.sin(a)
        X1, Y1 = U[:, 0] * sx + dx, U[:, 1] * sy + dy
        X2, Y2 = U[:, 2] * sx + dx, U[:, 3] * sy + dy
        segs.append(np.column_stack([x + c * X1 - sn * Y1, y + sn * X1 + c * Y1, x + c * X2 - sn * Y2, y + sn * X2 + c * Y2]))
        lays.append(np.full(len(U), lay, np.int32))
        cols.append(np.broadcast_to(np.array(rgb, np.uint8), (len(U), 3)))
        total += len(U)
        if total > MAX_TEXT_SEGMENTS:
            break
    if not segs:
        return empty
    out = (np.vstack(segs), np.concatenate(lays), np.vstack(cols))
    try:
        dwg._text_segments = out
    except Exception:
        pass
    return out


def shown_lines(ref: Optional[CadReference], dwg: Drawing, layers_off=None, texts: bool = True,
                strings: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """(segments (N, 4), RGB (N, 3)) of what is drawn of a drawing as lines: the line work
    of the layers shown, then - with ``texts`` - the glyphs a PDF has as outlines and - with
    ``strings`` too - its texts as the outlines of the program's font."""
    on = layers_on(dwg, ref.layers_off if layers_off is None and ref is not None else (layers_off or ()))
    m = seg_shown(dwg, on)
    S, C = dwg.seg[m], dwg.seg_rgb[m]
    if texts and (ref is None or getattr(ref, "texts", True)):
        G = getattr(dwg, "text_seg", None)
        if G is not None and len(G):
            gm = on[dwg.text_seg_layer]
            S, C = np.vstack([S, G[gm]]), np.vstack([C, dwg.text_seg_rgb[gm]])
        if strings:
            T, tl, tc = text_segments(dwg)
            if len(T):
                tm = on[tl]
                S, C = np.vstack([S, T[tm]]), np.vstack([C, tc[tm]])
    return S, C


MIN_TEXT_PX = 3.0  # texts whose capitals are smaller on the screen are not drawn (a smudge, not a word)
MAX_TEXT_TRIANGLES = 3_000_000
_TEXT_FILL: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}


def _point_in_ring(ring: np.ndarray, x: float, y: float) -> bool:
    P, Q = ring, np.roll(ring, -1, axis=0)
    cross = (P[:, 1] <= y) != (Q[:, 1] <= y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = P[:, 0] + (y - P[:, 1]) * (Q[:, 0] - P[:, 0]) / (Q[:, 1] - P[:, 1])
    return bool(np.count_nonzero(cross & (x < xs)) % 2)


def _text_fill(string: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """The letters of ``string`` as filled triangles of the program's font: (points (P, 2), y
    up, baseline at 0, letters _GLYPH_PX high as a font size; triangles (T, 3); its width).
    A filled letter can be read where its outline is a smudge."""
    got = _TEXT_FILL.get(string)
    if got is not None:
        return got
    from PySide6 import QtGui
    from vtkmodules.util import numpy_support
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator
    _text_path("")  # (the font)
    font, fm = _TEXT_FONT[0], _TEXT_FONT[1]
    path = QtGui.QPainterPath()
    path.addText(0.0, 0.0, font, string)
    rings = []
    for poly in path.toSubpathPolygons():
        P = np.array([(q.x(), -q.y()) for q in poly], float)
        if len(P) > 1 and (P[0] == P[-1]).all():
            P = P[:-1]
        if len(P) > 3:  # (fewer points: a letter is read from far fewer than its outline is made of)
            keep = np.r_[True, np.abs(np.diff(P, axis=0)).sum(axis=1) >= 2.0]
            P = P[keep]
        if len(P) >= 3:
            a = 0.5 * float(P[:, 0] @ np.roll(P[:, 1], -1) - P[:, 1] @ np.roll(P[:, 0], -1))
            if abs(a) > 1e-6:
                rings.append((P, a))
    empty = (np.zeros((0, 2)), np.zeros((0, 3), np.int64), float(fm.horizontalAdvance(string)))
    if not rings:
        _TEXT_FILL[string] = empty
        return empty
    # outer outlines one way round, holes the other (fonts differ: Thai and Latin letters did)
    boxes = [(P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()) for P, _ in rings]
    fixed = []
    for i, (P, a) in enumerate(rings):
        x, y = P[0]
        depth = sum(1 for j, (Q, _) in enumerate(rings) if j != i and boxes[j][0] <= x <= boxes[j][2]
                    and boxes[j][1] <= y <= boxes[j][3] and _point_in_ring(Q, x, y))
        fixed.append(P if (a > 0) == (depth % 2 == 0) else P[::-1])
    X = np.vstack(fixed)
    sizes = np.array([len(P) for P in fixed], np.int64)
    first = np.cumsum(sizes) - sizes
    conn = np.concatenate([np.r_[np.arange(n) + f0, f0] for n, f0 in zip(sizes.tolist(), first.tolist())])
    offsets = np.r_[0, np.cumsum(sizes + 1)]
    pts = vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.column_stack([X, np.zeros(len(X))]), deep=True))
    lines = vtkCellArray()
    lines.SetData(numpy_support.numpy_to_vtkIdTypeArray(offsets.astype(np.int64), deep=True),
                  numpy_support.numpy_to_vtkIdTypeArray(conn.astype(np.int64), deep=True))
    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    tris = vtkCellArray()
    vtkContourTriangulator.TriangulateContours(pd, 0, lines.GetNumberOfCells(), tris, (0.0, 0.0, 1.0))
    T = numpy_support.vtk_to_numpy(tris.GetConnectivityArray()).reshape(-1, 3).astype(np.int64) \
        if tris.GetNumberOfCells() else np.zeros((0, 3), np.int64)
    out = (X, T, float(fm.horizontalAdvance(string)))
    if len(_TEXT_FILL) > 20000:
        _TEXT_FILL.clear()
    _TEXT_FILL[string] = out
    return out


def build_text_actors(ref: CadReference, dwg: Drawing, model: Model, view: str, value: float, background, ink):
    """The texts of a reference as filled letters in a window: [(actor, the height of its
    smallest capitals in model length)] - one actor per size (a factor 2 apart), so a window
    shows only the sizes that can be read at its zoom (see MIN_TEXT_PX)."""
    from . import vtk_lite as vtk
    from vtkmodules.util import numpy_support
    if not getattr(ref, "texts", True) or not getattr(dwg, "texts", None):
        return []
    try:
        from PySide6 import QtGui
        if QtGui.QGuiApplication.instance() is None:
            return []
    except ImportError:
        return []
    on = visible_layers(ref, dwg)
    unit = model.units.length
    f = ref.factor(unit)
    bands: Dict[int, list] = {}
    total = 0
    _text_path("")
    cap = _TEXT_FONT[2]
    for k_, (x, y, h, ang, string, lay, rgb, across, up, width, wf) in enumerate(dwg.texts):
        if not on[text_layer(dwg, k_, lay)] or not h > 0:
            continue
        P, T, w_px = _text_fill(string)
        if not len(T):
            continue
        sy = h / cap
        sx = (width / w_px) if (width > 0 and w_px > 0) else sy * (wf or 1.0)
        dx = -0.5 * across * w_px * sx
        dy = {0: 0.0, 1: 0.22 * h, 2: -0.5 * h, 3: -h}.get(up, 0.0)
        a = math.radians(ang)
        c, sn = math.cos(a), math.sin(a)
        U, V = P[:, 0] * sx + dx, P[:, 1] * sy + dy
        F = np.column_stack([x + c * U - sn * V, y + sn * U + c * V])
        band = int(math.floor(math.log2(h * f))) if h * f > 0 else 0
        bands.setdefault(band, []).append((F, T, rgb))
        total += len(T)
        if total > MAX_TEXT_TRIANGLES:
            break
    out = []
    for band, items in sorted(bands.items()):
        Fs, Ts, Cs = [], [], []
        n0 = 0
        for F, T, rgb in items:
            Fs.append(F)
            Ts.append(T + n0)
            Cs.append(np.broadcast_to(np.array(rgb, np.uint8), (len(T), 3)))
            n0 += len(F)
        F = np.vstack(Fs)
        T = np.vstack(Ts)
        X = plane_to_world(view, value, placed(ref, unit, F))
        pts = vtk.vtkPoints()
        pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(X, dtype=float), deep=True))
        cells = vtk.vtkCellArray()
        cells.SetData(numpy_support.numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(T) + 1, 3, dtype=np.int64), deep=True),
                      numpy_support.numpy_to_vtkIdTypeArray(np.ascontiguousarray(T.ravel()), deep=True))
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetPolys(cells)
        rgb, one = display_colors(ref, dwg, None, background, ink, rgb=np.vstack(Cs))
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        if rgb is not None:
            arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(rgb), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
            arr.SetName("rgb")
            poly.GetCellData().SetScalars(arr)
            mapper.SetScalarModeToUseCellData()
            mapper.SetColorModeToDirectScalars()
            mapper.ScalarVisibilityOn()
        else:
            mapper.ScalarVisibilityOff()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0.0, -66000.0 if ref.on_top else 66000.0)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*one)
        prop.LightingOff()
        actor.PickableOff()
        actor.UseBoundsOff()
        out.append((actor, 2.0 ** band))
    return out


def display_colors(ref: CadReference, dwg: Drawing, mask: np.ndarray, background, ink,
                   rgb: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], tuple]:
    """(per-segment RGB uint8 or None, the one colour 0..1): "gray" - the window's ink
    faded towards the background; "#rrggbb" - that colour; "layers" - the drawing's own
    colours, those too close to the background (white lines on a white window) in ink."""
    bg = np.array([float(v) for v in background[:3]])
    fg = np.array([float(v) for v in ink[:3]])
    k = min(max(float(ref.strength), 0.05), 1.0)
    mode = (ref.color or "gray").lower()
    if mode.startswith("#") and len(mode) == 7:
        try:
            c = np.array([int(mode[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
        except ValueError:
            c = fg
        return None, tuple((bg + (c - bg) * k).tolist())
    if mode != "layers":
        return None, tuple((bg + (fg - bg) * (0.25 + 0.6 * k)).tolist())
    rgb = (dwg.seg_rgb[mask] if rgb is None else rgb).astype(float) / 255.0
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    bg_l = float(bg @ np.array([0.299, 0.587, 0.114]))
    low = np.abs(lum - bg_l) < 0.28
    rgb[low] = fg
    if bg_l > 0.5:  # a light window: the bright CAD colours (yellow, cyan) darker
        bright = (~low) & (lum > 0.62)
        rgb[bright] *= 0.62
    rgb = bg + (rgb - bg) * k
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), (1.0, 1.0, 1.0)


def build_actor(ref: CadReference, dwg: Drawing, model: Model, view: str, value: float, background, ink,
                line_width: float = 1.0):
    """The lines of a reference in a window of ``view`` at plane ``value``; None when
    no layer is shown."""
    from . import vtk_lite as vtk
    from vtkmodules.util import numpy_support
    S, own = shown_lines(ref, dwg, strings=False)  # (the texts: filled letters of their own, build_text_actors)
    mask = None
    n = len(S)
    if not n:
        return None
    unit = model.units.length
    P = np.vstack([placed(ref, unit, S[:, 0:2]), placed(ref, unit, S[:, 2:4])])
    X = plane_to_world(view, value, P)
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(X, dtype=float), deep=True))
    conn = np.empty(2 * n, np.int64)
    conn[0::2] = np.arange(n)
    conn[1::2] = np.arange(n) + n
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_support.numpy_to_vtkIdTypeArray(np.arange(0, 2 * n + 1, 2, dtype=np.int64), deep=True),
                  numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetLines(cells)
    rgb, one = display_colors(ref, dwg, mask, background, ink, rgb=own)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    if rgb is not None:
        arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(rgb), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        arr.SetName("rgb")
        poly.GetCellData().SetScalars(arr)
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
    else:
        mapper.ScalarVisibilityOff()
    # over the model whatever is drawn at its level (extruded sections, filled floors),
    # or under it
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0.0, -66000.0 if ref.on_top else 66000.0)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*one)
    prop.SetLineWidth(line_width)
    prop.LightingOff()
    actor.PickableOff()
    actor.UseBoundsOff()  # (a drawing far away or in the wrong unit must not spoil the view's depth range)
    return actor


# -------------------------------------------------------------------------- snapping
CURVE_PAD = 0.07  # how far a curve may lie off its chord, as a share of the chord


class RefSnapper:
    """Snap points of the references a window shows.  Everything is worked out in the
    view plane: ``hits(uv, radius)`` gives what lies within ``radius`` (model length) of
    plane point ``uv``."""

    NEAR_LIMIT = 48  # lines near the cursor looked at for intersections
    CROSS_LIMIT = 16  # ... of each drawing, for the crossings with other drawings and the model

    def __init__(self, items: Sequence[Tuple[CadReference, Drawing]], length_unit: str):
        self.items = []
        for ref, dwg in items:
            if not ref.snap or dwg is None:
                continue
            on = visible_layers(ref, dwg)
            m = seg_shown(dwg, on)
            S = dwg.seg[m]
            pm = pts_shown(dwg, on)
            cid = getattr(dwg, "seg_cid", None)
            cid = cid[m] if cid is not None and len(cid) == len(dwg.seg) else np.zeros(len(S), np.int32)
            # a curve bulges past its chord (by 3.3 % of the chord at 7.5 degrees a chord): the boxes of
            # its chords are made that much larger, so that a point on the curve finds them
            pad = np.where(cid != 0, CURVE_PAD * np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]), 0.0) \
                if len(S) else np.zeros(0)
            self.items.append({
                "ref": ref, "dwg": dwg, "seg": S, "curve": dwg.seg_curve[m], "layer": dwg.seg_layer[m],
                "cid": cid, "curves": Curves(dwg), "pad": pad,
                "lo": np.minimum(S[:, 0:2], S[:, 2:4]) - pad[:, None] if len(S) else np.zeros((0, 2)),
                "hi": np.maximum(S[:, 0:2], S[:, 2:4]) + pad[:, None] if len(S) else np.zeros((0, 2)),
                "pts": dwg.pts[pm], "pkind": dwg.pts_kind[pm], "player": dwg.pts_layer[pm],
                "factor": ref.factor(length_unit)})
        self.unit = length_unit

    def __bool__(self) -> bool:
        return bool(self.items)

    def hits(self, uv, radius: float, previous=None, kinds: Optional[Sequence[str]] = None,
             midpoints: bool = True, intersections: bool = True, nearest: bool = False,
             perpendicular: bool = True, lines: Sequence[tuple] = ()) -> List[Tuple[Tuple[float, float], str, str]]:
        """[(plane point, kind, "REF1: layer")]: kind is end | midpoint | intersection |
        center | nearest | perpendicular.  ``kinds``: only these.  Intersections are found
        in one drawing, between two drawings, and with ``lines`` - [(plane point, plane
        point, name)]: members of the model near the cursor."""
        out: List[Tuple[Tuple[float, float], str, str]] = []
        want = (lambda k: True) if kinds is None else (lambda k: k in kinds)
        pool = []  # (item, A, B, curve ids, layers) of each drawing's lines near the cursor: for the crossings
        for it in self.items:
            ref, dwg, f = it["ref"], it["dwg"], it["factor"]
            if f <= 0:
                continue
            q = np.array(ref.to_file(uv, self.unit), float)
            r = radius / f
            S = it["seg"]
            cs = it["curves"]
            near = np.zeros(0, int)
            if len(S):
                box = np.flatnonzero((it["lo"][:, 0] <= q[0] + r) & (it["hi"][:, 0] >= q[0] - r) &
                                     (it["lo"][:, 1] <= q[1] + r) & (it["hi"][:, 1] >= q[1] - r))
                if len(box):
                    A, B = S[box, 0:2], S[box, 2:4]
                    D = B - A
                    L2 = np.maximum(np.einsum("ij,ij->i", D, D), 1e-300)
                    t = np.clip(np.einsum("ij,ij->i", q - A, D) / L2, 0.0, 1.0)
                    F = A + t[:, None] * D
                    d = np.hypot(F[:, 0] - q[0], F[:, 1] - q[1])
                    ok = d <= r + it["pad"][box]  # (a curve may come nearer than its chord)
                    order = np.argsort(d[ok], kind="stable")[:self.NEAR_LIMIT]
                    near = box[ok][order]
                    foot = F[ok][order]

            def name(layer_index) -> str:
                return f"{ref.name}: {dwg.layers[int(layer_index)]}"

            def add(xy, kind, layer_index):
                out.append((ref.to_plane((float(xy[0]), float(xy[1])), self.unit), kind, name(layer_index)))

            if len(near):
                A, B = S[near, 0:2], S[near, 2:4]
                straight = ~it["curve"][near]
                lay = it["layer"][near]
                cid = it["cid"][near].astype(np.int64)
                pool.append((it, A[:self.CROSS_LIMIT], B[:self.CROSS_LIMIT], cid[:self.CROSS_LIMIT],
                             lay[:self.CROSS_LIMIT]))

                def on_piece(k, p) -> bool:
                    """Whether point p of the curve of chord k lies along that chord (its part)."""
                    d_ = B[k] - A[k]
                    L = float(d_ @ d_)
                    if L <= 0:
                        return False
                    s_ = float((p - A[k]) @ d_) / L
                    return -1e-9 <= s_ <= 1 + 1e-9

                def corner(p, i, j) -> bool:
                    """p is where pieces i and j meet end to end (a corner, two chords of one curve)."""
                    meet = min(max(np.hypot(*(p - e1)), np.hypot(*(p - e2)))
                               for e1 in (A[i], B[i]) for e2 in (A[j], B[j]))
                    return meet <= 1e-9 * max(1.0, float(np.abs(p).max()))
                if want("end"):
                    for P in (A, B):
                        m = straight & (np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]) <= r)
                        for k in np.flatnonzero(m):
                            add(P[k], "end", lay[k])
                if midpoints and want("midpoint"):
                    M = 0.5 * (A + B)
                    m = straight & (np.hypot(M[:, 0] - q[0], M[:, 1] - q[1]) <= r)
                    for k in np.flatnonzero(m):
                        add(M[k], "midpoint", lay[k])
                if intersections and want("intersection") and len(near) > 1:
                    n = len(near)
                    found: List[Tuple[np.ndarray, int, int]] = []
                    for i in range(n):
                        d1 = B[i] - A[i]
                        for j in range(i + 1, n):
                            ci, cj = int(cid[i]), int(cid[j])
                            if ci and ci == cj:
                                continue  # (two chords of one curve)
                            d2 = B[j] - A[j]
                            den = d1[0] * d2[1] - d1[1] * d2[0]
                            par = abs(den) < 1e-14 * max(float(np.hypot(*d1) * np.hypot(*d2)), 1e-300)
                            if not ci and not cj:
                                if par:
                                    continue
                                w = A[j] - A[i]
                                t = (w[0] * d2[1] - w[1] * d2[0]) / den
                                u = (w[0] * d1[1] - w[1] * d1[0]) / den
                                if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
                                    found.append((A[i] + t * d1, i, j))
                                continue
                            # a curve: its own point, not the chords'
                            if ci and cj:
                                if par:
                                    continue
                                w = A[j] - A[i]
                                t = (w[0] * d2[1] - w[1] * d2[0]) / den
                                u = (w[0] * d1[1] - w[1] * d1[0]) / den
                                if not (-0.5 <= t <= 1.5 and -0.5 <= u <= 1.5):
                                    continue
                                x0 = A[i] + t * d1
                                g1, g2 = cs.guess(ci, x0), cs.guess(cj, x0)
                                if g1 is None or g2 is None:
                                    continue
                                got = cs.curve_curve(ci, cj, g1, g2)
                                if got is not None and on_piece(i, got[0]) and on_piece(j, got[0]):
                                    found.append((got[0], i, j))
                                continue
                            k, ln = (i, j) if ci else (j, i)  # k: the curve, ln: the line
                            ck = int(cid[k])
                            if ck & 3 == K_ARC and cs.guess(ck, A[k]) is not None:
                                for p in cs.line_arc(ck, A[ln], B[ln]):
                                    if on_piece(k, p):
                                        found.append((p, i, j))
                                continue
                            if par:
                                continue
                            w = A[j] - A[i]
                            t = (w[0] * d2[1] - w[1] * d2[0]) / den
                            u = (w[0] * d1[1] - w[1] * d1[0]) / den
                            if not (-0.5 <= t <= 1.5 and -0.5 <= u <= 1.5):
                                continue
                            x0 = A[i] + t * d1
                            g = cs.guess(ck, x0)
                            if g is None:
                                continue
                            dl = B[ln] - A[ln]
                            s0 = float((x0 - A[ln]) @ dl) / max(float(dl @ dl), 1e-300)
                            got = cs.line_curve(ck, A[ln], B[ln], g, s0)
                            if got is not None and -1e-9 <= got[2] <= 1 + 1e-9 and on_piece(k, got[0]):
                                found.append((got[0], i, j))
                    seen: List[np.ndarray] = []
                    for p, i, j in found:
                        if np.hypot(p[0] - q[0], p[1] - q[1]) > r:
                            continue
                        # (two lines that meet end to end - a corner, two chords of one curve - do
                        # not cross there: it is their end)
                        if corner(p, i, j):
                            continue
                        tol = 1e-9 * max(1.0, float(np.abs(p).max()))
                        if any(float(np.hypot(*(p - o))) <= tol for o in seen):
                            continue
                        seen.append(p)
                        add(p, "intersection", lay[i])
                if perpendicular and want("perpendicular") and previous is not None:
                    pq = np.array(ref.to_file(previous, self.unit), float)
                    done = set()
                    for k in np.flatnonzero(cid != 0):  # square to a curve: on the curve
                        ck = int(cid[k])
                        g = cs.guess(ck, foot[k])
                        if g is None:
                            continue
                        got = cs.foot(ck, pq, g)
                        if got is None or not on_piece(k, got[0]):
                            continue
                        p = got[0]
                        key = (ck, round(float(p[0]), 9), round(float(p[1]), 9))
                        if key in done:
                            continue
                        done.add(key)
                        if np.hypot(p[0] - q[0], p[1] - q[1]) <= r and np.hypot(*(p - pq)) > 1e-12:
                            add(p, "perpendicular", lay[k])
                    for k in np.flatnonzero(straight):
                        d1 = B[k] - A[k]
                        L2 = float(d1 @ d1)
                        if L2 <= 0:
                            continue
                        t = float((pq - A[k]) @ d1) / L2
                        if -1e-9 <= t <= 1 + 1e-9:
                            p = A[k] + t * d1
                            if np.hypot(p[0] - q[0], p[1] - q[1]) <= r and np.hypot(*(p - pq)) > 1e-12:
                                add(p, "perpendicular", lay[k])
                if nearest and want("nearest"):
                    p = foot[0]
                    if cid[0]:  # (on the curve, not on its chord)
                        g = cs.guess(int(cid[0]), p)
                        got = cs.foot(int(cid[0]), q, g) if g is not None else None
                        if got is not None and on_piece(0, got[0]):
                            p = got[0]
                    if np.hypot(p[0] - q[0], p[1] - q[1]) <= r:
                        add(p, "nearest", lay[0])
            P = it["pts"]
            if len(P) and (want("end") or want("center")):
                m = np.flatnonzero(np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]) <= r)
                for k in m:
                    kind = "center" if it["pkind"][k] == PT_CENTER else "end"
                    if want(kind):
                        add(P[k], kind, it["player"][k])
        if intersections and want("intersection") and pool and (len(pool) > 1 or lines):
            out += self._crossings(pool, uv, radius, lines)
        return out

    def _crossings(self, pool, uv, radius: float, lines) -> List[Tuple[Tuple[float, float], str, str]]:
        """Where a line of one drawing crosses a line of another, or a member of the model
        (``lines``): on the curve itself when one of them is a curve (worked out in the file
        of that drawing - lines stay lines from one drawing's coordinates to another's)."""
        unit = self.unit
        q = np.asarray(uv, float)
        found = []
        # every line in the plane: (A, B, name, the item it is of or None, its index there)
        plane = []
        for k, (it, A, B, cid, lay) in enumerate(pool):
            ref = it["ref"]
            for j in range(len(A)):
                plane.append((np.array(ref.to_plane(tuple(A[j]), unit)), np.array(ref.to_plane(tuple(B[j]), unit)),
                              f"{ref.name}: {it['dwg'].layers[int(lay[j])]}", k, j))
        for a_, b_, name in lines:
            plane.append((np.asarray(a_, float), np.asarray(b_, float), str(name), None, -1))

        def curve_cross(k: int, j: int, a_p, b_p):
            """Line a_p-b_p (plane) across curve chord j of pool item k: plane points."""
            it, A, B, cid, lay = pool[k]
            ref, cs, c = it["ref"], it["curves"], int(cid[j])
            fa, fb = np.array(ref.to_file(tuple(a_p), unit)), np.array(ref.to_file(tuple(b_p), unit))
            d_ = B[j] - A[j]
            L = float(d_ @ d_)

            def on(p):
                return L > 0 and -1e-9 <= float((p - A[j]) @ d_) / L <= 1 + 1e-9
            pts = []
            if c & 3 == K_ARC and cs.guess(c, A[j]) is not None:
                pts = [p for p in cs.line_arc(c, fa, fb) if on(p)]
            else:
                d2 = fb - fa
                den = d_[0] * d2[1] - d_[1] * d2[0]
                if abs(den) > 1e-14 * max(float(np.hypot(*d_) * np.hypot(*d2)), 1e-300):
                    w = fa - A[j]
                    t = (w[0] * d2[1] - w[1] * d2[0]) / den
                    if -0.5 <= t <= 1.5:
                        x0 = A[j] + t * d_
                        g = cs.guess(c, x0)
                        s0 = float((x0 - fa) @ d2) / max(float(d2 @ d2), 1e-300)
                        got = cs.line_curve(c, fa, fb, g, s0) if g is not None else None
                        if got is not None and -1e-9 <= got[2] <= 1 + 1e-9 and on(got[0]):
                            pts = [got[0]]
            return [np.array(ref.to_plane(tuple(p), unit)) for p in pts]

        n = len(plane)
        for i in range(n):
            a1, b1, n1, k1, j1 = plane[i]
            for j in range(i + 1, n):
                a2, b2, n2, k2, j2 = plane[j]
                if k1 is not None and k1 == k2:
                    continue  # (one drawing: its own crossings are found with it)
                if k1 is None and k2 is None:
                    continue  # (two members: the model's own snaps)
                c1 = int(pool[k1][3][j1]) if k1 is not None else 0
                c2 = int(pool[k2][3][j2]) if k2 is not None else 0
                if c1 and not c2:
                    pts = curve_cross(k1, j1, a2, b2)
                elif c2 and not c1:
                    pts = curve_cross(k2, j2, a1, b1)
                else:  # two lines (or chords of two curves of two drawings: the chords)
                    d1, d2 = b1 - a1, b2 - a2
                    den = d1[0] * d2[1] - d1[1] * d2[0]
                    if abs(den) < 1e-14 * max(float(np.hypot(*d1) * np.hypot(*d2)), 1e-300):
                        continue
                    w = a2 - a1
                    t = (w[0] * d2[1] - w[1] * d2[0]) / den
                    u = (w[0] * d1[1] - w[1] * d1[0]) / den
                    pts = [a1 + t * d1] if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9 else []
                for p in pts:
                    if np.hypot(*(p - q)) <= radius:
                        found.append(((float(p[0]), float(p[1])), "intersection", f"{n1} x {n2}"))
        seen: List[Tuple[float, float]] = []
        out = []
        for p, kind, name in found:
            tol = 1e-9 * max(1.0, abs(p[0]), abs(p[1]))
            if any(abs(p[0] - o[0]) <= tol and abs(p[1] - o[1]) <= tol for o in seen):
                continue
            seen.append(p)
            out.append((p, kind, name))
        return out

    def which(self, uv, radius: float) -> Optional[str]:
        """The reference with a line within ``radius`` of ``uv`` (the nearest)."""
        got = self.under(uv, radius)
        return got[0] if got else None

    def under(self, uv, radius: float) -> Optional[Tuple[str, str]]:
        """(reference, layer) of the line nearest ``uv`` within ``radius``."""
        best, best_d = None, None
        for it in self.items:
            ref, f, S = it["ref"], it["factor"], it["seg"]
            if f <= 0 or not len(S):
                continue
            q = np.array(ref.to_file(uv, self.unit), float)
            r = radius / f
            box = np.flatnonzero((it["lo"][:, 0] <= q[0] + r) & (it["hi"][:, 0] >= q[0] - r) &
                                 (it["lo"][:, 1] <= q[1] + r) & (it["hi"][:, 1] >= q[1] - r))
            if not len(box):
                continue
            A, B = S[box, 0:2], S[box, 2:4]
            D = B - A
            L2 = np.maximum(np.einsum("ij,ij->i", D, D), 1e-300)
            t = np.clip(np.einsum("ij,ij->i", q - A, D) / L2, 0.0, 1.0)
            F = A + t[:, None] * D
            dist = np.hypot(F[:, 0] - q[0], F[:, 1] - q[1])
            j = int(np.argmin(dist))
            d = float(dist[j]) * f
            if d <= radius and (best_d is None or d < best_d):
                best, best_d = (ref.name, it["dwg"].layers[int(it["layer"][box[j]])]), d
        return best


# -------------------------------------------------------------------------- commands
def _edit(doc, func, name: Optional[str] = None):
    """One undo step that keeps the analysis results and the lock."""
    prev = getattr(doc, "command_name", None)
    if name and not prev:
        doc.command_name = name
    try:
        doc.edit_design(func, "references")
    finally:
        if name and not prev:
            doc.command_name = prev


FOCUS_COLOR = "#ff8c1a"  # the drawing being adjusted (Adjust Reference)
_PLACE_ONLY = frozenset(("base", "origin", "rotation", "scale", "unit"))


def _place(doc, func, name: str):
    """Where a drawing lies (move / turn / resize / align): a step undone by Edit > Undo in
    the order of the work (the model and its analysis results are not touched)."""
    if hasattr(doc, "edit_placement"):
        doc.edit_placement(func, name)
    else:
        _edit(doc, func, name)


def references_of(model: Model) -> Dict[str, CadReference]:
    return getattr(model, "references", {})


def shown_in(model: Model, view: str, value: float, story: Optional[str]) -> List[CadReference]:
    """The references a window of ``view`` at plane ``value`` (plan: of ``story``) shows."""
    tol = max(model.options.merge_tolerance, 1e-6) * 10
    return [r for r in references_of(model).values() if r.shown_on(view, value, story, tol, model.stories)]


def add_reference(doc, path: str, view: str = "plan", stories: Sequence[str] = (), level: float = 0.0,
                  unit: Optional[str] = None, embed: bool = False, link: bool = True,
                  origin: Optional[Tuple[float, float]] = None, base: Optional[Tuple[float, float]] = None,
                  layers_off: Optional[Sequence[str]] = None, name: Optional[str] = None, page: int = 1,
                  scale: Optional[float] = None, rotation: float = 0.0) -> str:
    """Place the drawing of file ``path`` (a DXF file, or page ``page`` of a PDF) as a
    reference; returns its name.  ``embed``: a copy goes into the model file; ``link``:
    the file is read from where it is (and can be reloaded).  ``scale``: the plot scale
    of a PDF sheet (100 = 1:100; without it the scale the PDF states, else 100).  Raises
    ModelError when the file cannot be read."""
    mutate, made = _prepared(path, view, stories, level, unit, embed, link, origin, base, layers_off, name, page,
                             scale, rotation)
    _edit(doc, mutate, "Place Reference")
    return made[0]


def add_references(doc, specs: Sequence[dict], title: str = "Place References") -> List[str]:
    """Several references at once (one undo step): each spec has the arguments of
    :func:`add_reference` (``path`` and any of the others).  Every file is read before
    any is placed: one that cannot be read places none (ModelError, naming it)."""
    prepared = []
    for sp in specs:
        sp = dict(sp)
        path = sp.pop("path")
        try:
            prepared.append(_prepared(path, **sp))
        except ModelError as exc:
            raise ModelError(exc.code, f"{os.path.basename(path)}: {exc.message}") from None
    if not prepared:
        return []

    def mutate(model: Model):
        for fn, _ in prepared:
            fn(model)

    _edit(doc, mutate, title)
    return [made[0] for _, made in prepared]


def _prepared(path: str, view: str = "plan", stories: Sequence[str] = (), level: float = 0.0,
              unit: Optional[str] = None, embed: bool = False, link: bool = True,
              origin: Optional[Tuple[float, float]] = None, base: Optional[Tuple[float, float]] = None,
              layers_off: Optional[Sequence[str]] = None, name: Optional[str] = None, page: int = 1,
              scale: Optional[float] = None, rotation: float = 0.0):
    """(the change that places it, [its name once made]) - the file read, checked."""
    if not (embed or link):
        link = True
    path = os.path.abspath(path)
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise ModelError("REFERENCE_FILE", f"The file cannot be read: {exc}") from None
    try:
        dwg = read_drawing(data, page)
    except DxfError as exc:
        raise ModelError("REFERENCE_FILE", str(exc)) from None
    page = int(dwg.page)
    if scale is None:
        scale = (dwg.plot_scale or 100.0) if dwg.source == "pdf" else 1.0
    if not (scale > 0 and math.isfinite(scale)):
        raise ModelError("BAD_VALUE", "The scale must be a positive number")
    if embed and len(data) > EMBED_LIMIT:
        raise ModelError("REFERENCE_TOO_LARGE", f"The drawing is {len(data) / 1e6:.0f} MB - too large to keep a copy "
                                                 "in the model file. Link it instead.")
    blob = Blob(data, os.path.basename(path)) if embed else None
    _remember(path, page, dwg)
    if blob is not None:
        _CACHE[("embedded", blob.key, page)] = (dwg, "")
    made = []

    def mutate(model: Model):
        nm = name or model._next_name("REF", model.references)
        if nm in model.references:
            raise ModelError("DUPLICATE_NAME", f"Reference {nm!r} already exists")
        off = list(layers_off) if layers_off is not None else list(dwg.layers_off)
        ref = CadReference(nm, path=path if link else "", embedded=blob.key if blob else None, view=view,
                           stories=[s for s in stories if s in model.stories] if view == "plan" else [],
                           level=float(level), unit="mm" if dwg.source == "pdf" else (unit or dwg.guess_unit()),
                           layers_off=off, page=page, scale=float(scale))
        ref.kind, ref.file_unit, ref.file_scale = dwg.source, dwg.unit, dwg.plot_scale
        if view == "plan" and ref.stories:
            ref.level = model.stories[ref.stories[0]].elevation
        # file point ``base`` goes to plane point ``origin`` (both (0, 0): the drawing's own
        # coordinates are the model's)
        ref.base = tuple(float(v) for v in (base or (0.0, 0.0)))
        ref.origin = tuple(float(v) for v in (origin or (0.0, 0.0)))
        ref.rotation = float(rotation) % 360.0
        if blob is not None:
            model.attachments[blob.key] = blob
        model.references[nm] = ref
        made.append(nm)

    return mutate, made


# ------------------------------------------------------- one place for several drawings
PLACEMENT_FIELDS = ("base", "origin", "rotation", "scale", "unit")


def placement_of(ref: CadReference) -> dict:
    """Where a reference lies in its plane: the fields that put its drawing there."""
    return {"base": tuple(ref.base), "origin": tuple(ref.origin), "rotation": float(ref.rotation),
            "scale": float(ref.scale), "unit": ref.unit}


def copy_placement(doc, names: Sequence[str], source: str) -> List[str]:
    """References ``names`` take the place of reference ``source`` - the same base point,
    origin, rotation, scale and unit: drawings of one project drawn in the same coordinates
    (the plans of the stories, the elevations) lie as it does, aligned once.  Each keeps
    its own story / elevation.  Only drawings of the kind of the source (DXF or PDF) are
    changed - a sheet and a drawing in real units have nothing of a place in common.
    Pinned in place; one undo step.  Returns the names changed."""
    m = doc.model
    src = references_of(m).get(source)
    if src is None:
        raise ModelError("UNKNOWN_REFERENCE", f"No reference {source!r}")
    kind = kind_of(src, drawing_of(src, m)[0] if not src.kind else None)
    todo, other = [], []
    for nm in names:
        r = references_of(m).get(nm)
        if r is None or nm == source:
            continue
        (todo if kind_of(r, drawing_of(r, m)[0] if not r.kind else None) == kind else other).append(nm)
    if other and not todo:
        raise ModelError("REFERENCE_KIND", f"{', '.join(other)}: a {'DXF drawing' if kind == 'pdf' else 'PDF sheet'} "
                                           f"does not take the place of the {kind.upper()} {source}")
    if not todo:
        return []
    place = placement_of(src)

    def mutate(model: Model):
        for nm in todo:
            same_place(model.references[nm], place)

    _place(doc, mutate, f"Same Place as {source}")
    return todo


def physical_factor(unit: Optional[str], scale: float) -> float:
    """Metres of the real thing per drawing unit (a sheet: mm of paper x its plot scale)."""
    from ..model.references import UNIT_TO_M as _U
    return _U.get(unit or "m", 1.0) * float(scale or 1.0)


def same_place(ref: CadReference, place: dict) -> None:
    """``ref`` lies where the drawing of ``place`` (:func:`placement_of`) lies - point for
    point in real size: the same origin and angle, its own unit and scale (a file in m
    beside one in mm, a sheet 1:200 beside one 1:100 - each keeps the size it states), the
    base point the same real point of the project (scaled into its own units)."""
    k = physical_factor(place["unit"], place["scale"]) / physical_factor(ref.unit, ref.scale)
    ref.base = (float(place["base"][0]) * k, float(place["base"][1]) * k)
    ref.origin = tuple(place["origin"])
    ref.rotation = float(place["rotation"])


# ------------------------------------------------------- which file is of which story / grid line
_LEVEL_WORDS = {"l", "lv", "lvl", "level", "f", "fl", "flr", "floor", "story", "storey", "st", "s", "ชั้น"}
_TOKEN = re.compile(r"[0-9]+|[a-z]+|[\u0e00-\u0e7f]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN.findall(str(text).lower())


def _number_of(name: str) -> Optional[int]:
    """The number of a story's name (Story3, 2F, L02, Level 3, ชั้น 4); None: it has none."""
    nums = re.findall(r"\d+", str(name))
    return int(nums[-1]) if nums else None


def _level_numbers(tokens: List[str]) -> set:
    """The story numbers a text names: "LEVEL 2", "L02", "2F", "FL2", "2nd floor", "ชั้น 3" -
    a number next to a word of levels (sheet numbers, dimensions are no level)."""
    out = set()
    for k, t in enumerate(tokens):
        if not t.isdigit():
            continue
        before = tokens[k - 1] if k else ""
        after = tokens[k + 1] if k + 1 < len(tokens) else ""
        after2 = tokens[k + 2] if k + 2 < len(tokens) else ""
        # (Thai is written without spaces: "แปลนพื้นชั้น 2" - a run of letters ending in ชั้น)
        if before in _LEVEL_WORDS or before.endswith("ชั้น") or after in ("f", "fl", "flr", "floor") or \
                (after in ("st", "nd", "rd", "th") and after2 in ("floor", "fl", "flr", "level")):
            out.add(int(t))
    return out


def _names_in(tokens: List[str], name: str) -> bool:
    """The words of ``name`` one after another in ``tokens``."""
    want = _tokens(name)
    if not want:
        return False
    n = len(want)
    return any(tokens[k:k + n] == want for k in range(len(tokens) - n + 1))


def guess_rows(rows: Sequence[Tuple[str, str]], files: Sequence[str], kind: str = "plan",
               texts: Optional[Dict[Tuple[str, int], str]] = None) -> Dict[str, Tuple[str, int]]:
    """Which file (and page) goes with which row - a story (``kind`` "plan") or a grid line -
    from the names of the files (and with ``texts``: (file, page) -> the words written on
    that page, the title of a sheet): {row key: (file, page)}.  A name that fits two files,
    or a file that fits two rows, is left out (to be chosen by hand).

    ``rows``: [(key, name)].  Stories: their name in the file name ("Story2" in
    "Story2-plan.dxf"), else their number next to a word of levels ("L02", "2F", "LEVEL 2",
    "ชั้น 2").  Grid lines: their name as a word of the file name ("ELEV-A.dxf")."""
    sources = [((f, 1), _tokens(os.path.splitext(os.path.basename(f))[0])) for f in files]
    for (fk, words) in (texts or {}).items():
        sources.append((fk, _tokens(words)))
    out: Dict[str, Tuple[str, int]] = {}
    hits: Dict[str, List[Tuple[str, int]]] = {}
    for key, name in rows:
        found = []
        for fk, toks in sources:
            if _names_in(toks, name):
                found.append(fk)
        if not found and kind == "plan":
            n = _number_of(name)
            if n is not None:
                found = [fk for fk, toks in sources if n in _level_numbers(toks)]
        found = list(dict.fromkeys(found))
        if kind != "plan" and len(found) > 1:  # (a letter of a grid line is in many names: prefer elevations)
            pref = [fk for fk in found if {"elev", "elevation", "el", "section", "sect", "sec", "รูปด้าน",
                                           "รูปตัด"} & set(_tokens(os.path.basename(fk[0])) +
                                                           _tokens((texts or {}).get(fk, "")))]
            found = pref or found
        hits[key] = found
    used: Dict[Tuple[str, int], int] = {}
    for key, found in hits.items():
        if len(found) == 1:
            used[found[0]] = used.get(found[0], 0) + 1
    for key, found in hits.items():
        if len(found) == 1 and used[found[0]] == 1:
            out[key] = found[0]
    return out


def story_rows(model: Model) -> List[Tuple[str, str, float]]:
    """[(story, its name, elevation)] from the top - the rows of Place by Story."""
    return [(s.name, s.name, float(s.elevation)) for s in reversed(model.stories_bottom_up())]


def grid_rows(model: Model, view: str) -> List[Tuple[str, str, float]]:
    """[(key, grid line, ordinate)]: the elevations along the grid lines - "xz" (X-Z planes):
    the lines along X (at a y); "yz": the lines along Y (at an x)."""
    from ..model.grids import global_ordinate
    want = "Y" if view == "xz" else "X"
    out = []
    for g in model.grid_lines:
        if g.direction != want:
            continue
        v = global_ordinate(model, g)
        if v is not None:
            out.append((f"{g.system}:{g.name}", g.name, float(v)))
    out.sort(key=lambda t: t[2])
    return out


def _prune_attachments(model: Model) -> None:
    used = {r.embedded for r in model.references.values() if r.embedded}
    for k in [k for k in model.attachments if k not in used]:
        del model.attachments[k]


def delete_references(doc, names: Sequence[str]) -> int:
    names = [n for n in names if n in references_of(doc.model)]
    if not names:
        return 0

    def mutate(model: Model):
        for n in names:
            model.references.pop(n, None)
        _prune_attachments(model)

    _edit(doc, mutate, "Delete Reference")
    return len(names)


def change_reference(doc, name: str, title: str = "Reference", **changes) -> None:
    """Set fields of a reference (visible, snap, on_top, color, strength,
    layers_off, stories, level, unit, scale ...)."""
    def mutate(model: Model):
        ref = model.references[name]
        for k, v in changes.items():
            if not hasattr(ref, k):
                raise ModelError("UNKNOWN_FIELD", f"A reference has no {k!r}")
            setattr(ref, k, list(v) if isinstance(v, (list, tuple)) and k in ("stories", "layers_off") else v)
        if "stories" in changes and ref.view == "plan" and ref.stories and ref.stories[0] in model.stories:
            ref.level = model.stories[ref.stories[0]].elevation

    if changes and set(changes) <= _PLACE_ONLY:  # (its unit, scale ...: where the drawing lies)
        _place(doc, mutate, title)
        return
    _edit(doc, mutate, title)


def set_storage(doc, name: str, link: bool, embed: bool, model_path: Optional[str] = None) -> None:
    """Linked, embedded or both.  Embedding reads the drawing as it is now; dropping the
    link keeps only the copy; dropping the copy needs the file to be there."""
    m = doc.model
    ref = m.references[name]
    if not (link or embed):
        raise ModelError("REFERENCE_STORAGE", "A reference is linked, embedded or both")
    blob = None
    if embed and not ref.embedded:
        kind, where = source_of(ref, m, model_path)
        if kind != "file":
            raise ModelError("REFERENCE_FILE", "The file is not found: it cannot be embedded")
        with open(where, "rb") as fh:
            data = fh.read()
        if len(data) > EMBED_LIMIT:
            raise ModelError("REFERENCE_TOO_LARGE", f"The drawing is {len(data) / 1e6:.0f} MB - too large to embed")
        blob = Blob(data, os.path.basename(where))
    if not embed and linked_path(ref, model_path) is None:
        raise ModelError("REFERENCE_FILE", "The linked file is not found: the copy in the model is the only one - "
                                           "it is kept (choose the file again first)")
    if link and not (ref.path or ref.rel_path):
        raise ModelError("REFERENCE_FILE", "This reference has no file to link to (use Relink to choose one)")

    def mutate(model: Model):
        r = model.references[name]
        if blob is not None:
            model.attachments[blob.key] = blob
            r.embedded = blob.key
        if not embed:
            r.embedded = None
        if not link:
            r.path, r.rel_path = "", ""
        _prune_attachments(model)

    _edit(doc, mutate, "Reference Storage")


def relink(doc, name: str, path: str, model_path: Optional[str] = None, choice: Optional[str] = None, *,
           expected_sha256: Optional[str] = None) -> dict:
    """Another file for a reference (its place, layers and look stay).  An embedded copy
    becomes a copy of the new file.  Its unit and scale: as :func:`new_reading` says
    (``choice`` "follow" / "keep" where it asks; None: its default).  Returns the reading."""
    path = os.path.abspath(path)
    old = references_of(doc.model).get(name)
    if old is None:
        raise ModelError("UNKNOWN_REFERENCE", f"No reference {name!r}")
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise ModelError("REFERENCE_FILE", f"The file cannot be read: {exc}") from None
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ModelError("REFERENCE_CHANGED", "The drawing changed after preview. Choose the file again.")
    previous = drawing_of(old, doc.model, model_path)[0]
    page = int(getattr(old, "page", 1) or 1)
    try:
        dwg = read_drawing(data, page)
    except DxfError as exc:
        raise ModelError("REFERENCE_FILE", str(exc)) from None
    page = int(dwg.page)
    blob = None
    if old.embedded:
        if len(data) > EMBED_LIMIT:
            raise ModelError("REFERENCE_TOO_LARGE", f"The drawing is {len(data) / 1e6:.0f} MB - too large to keep a "
                                                     "copy in the model file. Untick Embedded first.")
        blob = Blob(data, os.path.basename(path))
        _CACHE[("embedded", blob.key, page)] = (dwg, "")
    _remember(path, page, dwg)

    # its unit and scale: see new_reading (the old drawing: as it was read, if it can be)
    reading = new_reading(old, previous, dwg, doc.model.units.length)
    changes = _changes_of(reading, choice)

    def mutate(model: Model):
        r = model.references[name]
        r.path, r.rel_path, r.page = path, "", page
        for k, v in changes.items():
            setattr(r, k, v)
        if blob is not None:
            model.attachments[blob.key] = blob
            r.embedded = blob.key
            _prune_attachments(model)

    _edit(doc, mutate, "Relink Reference")
    if model_path:
        update_rel_paths(doc.model, model_path)
    return reading


# ------------------------------------------------------- a new version, file or page
def _size(dwg: Optional[Drawing], unit: str, scale: float, length_unit: str) -> Optional[Tuple[float, float]]:
    if dwg is None or dwg.extents is None:
        return None
    from ..model.references import UNIT_TO_M as _U
    f = _U.get(unit, 1.0) / _U.get(length_unit, 1.0) * float(scale)
    w, h = dwg.size()
    return (w * f, h * f)


def kind_of(ref: CadReference, dwg: Optional[Drawing] = None) -> str:
    """"dxf" | "pdf": what the reference's file is (from what it was placed with, else from the
    drawing as read, else from the name of the file)."""
    if ref.kind in ("dxf", "pdf"):
        return ref.kind
    if dwg is not None:
        return dwg.source
    return "pdf" if (ref.path or "").lower().endswith(".pdf") else "dxf"


def new_reading(ref: CadReference, old: Optional[Drawing], new: Drawing, length_unit: str) -> dict:
    """What another reading of a reference's drawing - a new version of its file, another
    file, another page - means for its unit and scale.  The size it has before and after
    is part of the answer, for the person to see:

    * another kind of file (a PDF sheet for a DXF drawing or the other way round): its own
      unit and scale (the old ones mean nothing for it);
    * a DXF that states another unit than it did: follow the file (the author changed the
      unit) or keep the one it was placed with - asked; the default follows the file when
      the reference was in the unit the file stated before;
    * a PDF page that states another plot scale: the new one - asked when the reference was
      calibrated (its scale is not the one stated before); the same scale stated: the
      calibration is kept.

    Returns {"follow": the fields that follow the file, "keep": those that keep the reference
    as it was (None: nothing to choose), "default": "follow" | "keep", "ask": bool,
    "kind_changed": bool, "before": size (w, h) in model length, "sizes": {"follow": size,
    "keep": size}, "what": a sentence}."""
    old_kind = kind_of(ref, old)
    note = {"kind": new.source, "file_unit": new.unit, "file_scale": new.plot_scale}
    out = {"follow": note, "keep": None, "default": "follow", "ask": False, "kind_changed": new.source != old_kind,
           "before": _size(old, ref.unit, ref.scale, length_unit), "what": ""}
    if out["kind_changed"]:
        if new.source == "pdf":
            unit, scale = "mm", float(new.plot_scale or 100.0)
            out["what"] = (f"a PDF sheet instead of a DXF drawing: millimetres of the sheet at 1:{scale:g} "
                           + ("(as the page states)" if new.plot_scale else "(the page states no scale: check it)"))
        else:
            unit, scale = new.guess_unit(), 1.0
            out["what"] = (f"a DXF drawing instead of a PDF sheet: in {unit} "
                           + ("(as the file states)" if new.unit else "(the file does not say: check the size)"))
        out["follow"] = dict(note, unit=unit, scale=scale)
    elif new.source == "pdf":
        stated_old = ref.file_scale if ref.kind else (old.plot_scale if old is not None else None)
        stated = new.plot_scale
        same = stated is None or abs(stated - float(ref.scale)) <= 1e-9 * stated or \
            (stated_old is not None and abs(stated - stated_old) <= 1e-9 * stated)  # (the calibration stays)
        if not same:
            calibrated = stated_old is None or abs(float(ref.scale) - stated_old) > 1e-9 * stated_old
            out["follow"] = dict(note, scale=float(stated))
            out["keep"] = dict(note)
            out["ask"] = calibrated
            out["what"] = (f"the page states 1:{stated:g}; the reference is at 1:{float(ref.scale):g}"
                           + (" (set by hand or measured)" if calibrated else " (as the page before stated)"))
    else:
        stated_old = ref.file_unit if ref.kind else (old.unit if old is not None else None)
        stated = new.unit
        if not (stated is None or stated == stated_old or stated == ref.unit):
            out["follow"] = dict(note, unit=stated)
            out["keep"] = dict(note)
            out["default"] = "follow" if stated_old is None or ref.unit == stated_old else "keep"
            out["ask"] = True
            out["what"] = (f"the file now states {stated}" + (f" (it stated {stated_old})" if stated_old else "")
                           + f"; the reference is in {ref.unit}")
    out["sizes"] = {k: (None if out[k] is None else
                        _size(new, out[k].get("unit", ref.unit), out[k].get("scale", ref.scale), length_unit))
                    for k in ("follow", "keep")}
    return out


def _changes_of(reading: Optional[dict], choice: Optional[str]) -> dict:
    """The fields to set for a reading: its default, or ``choice`` "follow" / "keep"."""
    if not reading:
        return {}
    pick = choice if choice in ("follow", "keep") and reading.get(choice) is not None else reading["default"]
    return dict(reading[pick] or reading["follow"])


def relink_check(doc, name: str, path: str, model_path: Optional[str] = None) -> dict:
    """What choosing file ``path`` for reference ``name`` would do (see :func:`new_reading`)."""
    ref = references_of(doc.model).get(name)
    if ref is None:
        raise ModelError("UNKNOWN_REFERENCE", f"No reference {name!r}")
    try:
        new = read_drawing(os.path.abspath(path), int(getattr(ref, "page", 1) or 1))
    except DxfError as exc:
        raise ModelError("REFERENCE_FILE", str(exc)) from None
    old = drawing_of(ref, doc.model, model_path)[0]
    reading = new_reading(ref, old, new, doc.model.units.length)
    reading["sha256"] = new.source_sha256
    return reading


def page_check(doc, name: str, page: int, model_path: Optional[str] = None) -> dict:
    """What showing page ``page`` of reference ``name`` would do to its scale."""
    ref = references_of(doc.model).get(name)
    if ref is None:
        raise ModelError("UNKNOWN_REFERENCE", f"No reference {name!r}")
    new, why = drawing_of(replace(ref, page=int(page)), doc.model, model_path)
    if new is None:
        raise ModelError("REFERENCE_FILE", why)
    return new_reading(ref, drawing_of(ref, doc.model, model_path)[0], new, doc.model.units.length)


def reload_check(doc, names: Optional[Sequence[str]] = None, model_path: Optional[str] = None) -> Dict[str, dict]:
    """Read the linked files again (as :func:`reload`) and say, per reference whose new
    version states another unit / scale than before, what it means (:func:`new_reading`)."""
    m = doc.model
    olds: Dict[str, Optional[Drawing]] = {}
    for nm, ref in references_of(m).items():
        if names is not None and nm not in names:
            continue
        kind, where = source_of(ref, m, model_path)
        if kind == "file":
            olds[nm] = (_CACHE.get(_file_key(where, int(getattr(ref, "page", 1) or 1))) or (None, ""))[0]
            reload(ref, m, model_path)
    out = {}
    for nm, old in olds.items():
        ref = m.references[nm]
        kind, where = source_of(ref, m, model_path)
        if kind != "file":
            continue
        key = _file_key(where, int(getattr(ref, "page", 1) or 1))
        got = _CACHE.get(key)
        if got is None:
            try:
                got = (read_drawing(where, int(getattr(ref, "page", 1) or 1)), "")
            except DxfError as exc:
                got = (None, str(exc))
            _remember(where, int(getattr(ref, "page", 1) or 1), *got)
        new = got[0]
        if new is None:
            continue
        r = new_reading(ref, old, new, m.units.length)
        if r["ask"] or r["kind_changed"] or any(getattr(ref, k) != v for k, v in _changes_of(r, None).items()):
            r["old_drawing"] = old  # (a question cancelled: the drawing as it was read before)
            out[nm] = r
    return out


def keep_old_readings(doc, readings: Dict[str, dict], names: Sequence[str],
                      model_path: Optional[str] = None) -> None:
    """A reload cancelled for references ``names``: each shown as read before (its unit,
    size and the copy in the model unchanged) until it is reloaded again and answered."""
    m = doc.model
    for nm in names:
        r, ref = readings.get(nm) or {}, m.references.get(nm)
        old = r.get("old_drawing")
        if ref is None or old is None:
            continue
        kind, where = source_of(ref, m, model_path)
        if kind == "file":
            _CACHE[_file_key(where, int(getattr(ref, "page", 1) or 1))] = (old, "")


def settle_readings(doc, readings: Dict[str, dict], choices: Optional[Dict[str, str]] = None,
                    title: str = "Reload Reference") -> None:
    """Set what :func:`reload_check` found (each its default, or the choice "follow" /
    "keep"): one undo step."""
    choices = choices or {}
    todo = {nm: _changes_of(r, choices.get(nm)) for nm, r in readings.items()}
    todo = {nm: ch for nm, ch in todo.items() if ch and nm in doc.model.references}
    if not todo:
        return

    def mutate(model: Model):
        for nm, ch in todo.items():
            for k, v in ch.items():
                setattr(model.references[nm], k, v)

    _edit(doc, mutate, title)


def changes_for(readings: Dict[str, dict], choices: Optional[Dict[str, str]] = None) -> Dict[str, dict]:
    """The fields to set per reference for readings and the choices made."""
    choices = choices or {}
    return {nm: _changes_of(r, choices.get(nm)) for nm, r in readings.items() if choices.get(nm) != "cancel"}


def set_page(doc, name: str, page: int, model_path: Optional[str] = None, choice: Optional[str] = None) -> dict:
    """Another page of the PDF of a reference; its scale as :func:`new_reading` says
    (``choice`` where it asks).  Returns the reading."""
    ref = references_of(doc.model).get(name)
    if ref is None:
        raise ModelError("UNKNOWN_REFERENCE", f"No reference {name!r}")
    probe = replace(ref, page=int(page))
    dwg, why = drawing_of(probe, doc.model, model_path)
    if dwg is None:
        raise ModelError("REFERENCE_FILE", why)
    if dwg.page != int(page):
        raise ModelError("BAD_VALUE", f"The drawing has {dwg.pages} page(s)")
    reading = new_reading(ref, drawing_of(ref, doc.model, model_path)[0], dwg, doc.model.units.length)
    changes = _changes_of(reading, choice)

    def mutate(model: Model):
        r = model.references[name]
        r.page = int(page)
        for k, v in changes.items():
            setattr(r, k, v)

    _edit(doc, mutate, "Reference Page")
    return reading


def _movable(model: Model, name: str) -> CadReference:
    """The reference to move.  (No pin, 2026-11-29: a drawing lies where it is put - only the
    References commands move it, and the model's edits / Undo never do.)"""
    ref = references_of(model).get(name)
    if ref is None:
        raise ModelError("UNKNOWN_REFERENCE", f"No reference {name!r}")
    return ref


def _names(name) -> List[str]:
    """One reference (its name) or several (moved together: one step)."""
    return [name] if isinstance(name, str) else list(name)


def move_reference(doc, name, p_from, p_to) -> None:
    """Shift a reference (or several together: ``name`` a list) in its view plane: point
    ``p_from`` of its picture goes to ``p_to``."""
    du, dv = p_to[0] - p_from[0], p_to[1] - p_from[1]

    def mutate(model: Model):
        for n in _names(name):
            r = _movable(model, n)
            r.origin = (r.origin[0] + du, r.origin[1] + dv)

    _place(doc, mutate, "Move Reference")


def rotate_reference(doc, name, center, angle_deg: float) -> None:
    """Turn a reference (or several together) about plane point ``center``."""
    def mutate(model: Model):
        for n in _names(name):
            r = _movable(model, n)
            r.rebase(center, model.units.length)
            r.rotation = (r.rotation + float(angle_deg)) % 360.0

    _place(doc, mutate, "Rotate Reference")


def scale_reference(doc, name, fixed, factor: float) -> None:
    """Resize a reference (or several together) about plane point ``fixed`` (which stays
    where it is)."""
    if not (factor > 0 and math.isfinite(factor)):
        raise ModelError("BAD_VALUE", "The scale must be a positive number")

    def mutate(model: Model):
        for n in _names(name):
            r = _movable(model, n)
            r.rebase(fixed, model.units.length)
            r.scale = float(r.scale) * float(factor)

    _place(doc, mutate, "Scale Reference")


def scale_by_length(doc, name: str, p1, p2, real_length: float) -> float:
    """The picture's distance p1 - p2 is really ``real_length``: resize about p1.  Returns
    the factor applied."""
    L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if L <= 0:
        raise ModelError("BAD_VALUE", "The two points are the same point")
    if not (real_length > 0 and math.isfinite(real_length)):
        raise ModelError("BAD_VALUE", "The length must be a positive number")
    f = float(real_length) / L
    scale_reference(doc, name, p1, f)
    return f


def align_reference(doc, name: str, p1, q1, p2, q2, scale: bool = False) -> float:
    """Two points of the picture onto two points of the model (see
    :func:`structstudio.model.references.align_two_points`); returns |q1 q2| / |p1 p2|."""
    out = []

    def mutate(model: Model):
        r = _movable(model, name)
        out.append(align_two_points(r, model.units.length, p1, q1, p2, q2, scale))

    _place(doc, mutate, "Align Reference")
    return out[0] if out else 1.0


def update_rel_paths(model: Model, model_path: str, old_model_path: Optional[str] = None) -> None:
    """Before the model is saved (to ``model_path``; it was ``old_model_path``): where each
    linked file is from the model file, so the model and its drawings can move together -
    of the file that is used now (found beside the model where it was, else where it was
    chosen), not of where it was first chosen."""
    folder = os.path.dirname(os.path.abspath(model_path))
    for r in references_of(model).values():
        if not (r.path or r.rel_path):
            continue
        where = linked_path(r, old_model_path or model_path)
        if where is None:  # (not found: the relative path is kept, from the new place of the model)
            where = _beside(r, old_model_path or model_path) or r.path
            if not where:
                continue
        else:
            r.path = os.path.abspath(where)
        try:
            r.rel_path = os.path.relpath(where, folder).replace("\\", "/")
        except ValueError:  # another drive
            r.rel_path = ""


def file_fingerprint(path: Optional[str]) -> dict:
    """Which file this is, apart from its name: {"path", "bytes", "sha" (the first 12 hex digits
    of its SHA-256), "modified"} - {} when it cannot be read.  Two drawings called plan.dxf in
    two folders have the same name and nothing else in common (P-C, 2026-12-12)."""
    import datetime
    if not path or not os.path.isfile(path):
        return {}
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            start = os.fstat(fh.fileno())
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
            end = os.fstat(fh.fileno())
        st = os.stat(path)
        # A new file may have been published under the same name while we
        # read the old one. Do not combine two revisions in one preview.
        if any(not os.path.samestat(x, st) or x.st_size != st.st_size
               or x.st_mtime_ns != st.st_mtime_ns for x in (start, end)):
            return {}
    except OSError:
        return {}
    return {"path": os.path.abspath(path), "bytes": st.st_size, "sha": h.hexdigest()[:12], "sha256": h.hexdigest(),
            "modified": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(sep=" ", timespec="seconds")}


def source_info(ref: CadReference, model: Model, model_path: Optional[str] = None) -> dict:
    """The drawing a reference shows now: {"kind": "file" | "embedded" | "missing", "path",
    "bytes", "sha", "modified", "unit", "scale", "size" (w, h in the model's length unit or
    None), "other" (a file of the same reference that is there and not used)}."""
    kind, where = source_of(ref, model, model_path)
    out = {"kind": kind, "unit": ref.unit, "scale": float(ref.scale), "other": other_file(ref, model_path),
           "path": where if kind == "file" else None}
    dwg = drawing_of(ref, model, model_path)[0]
    if kind == "file":
        out.update(file_fingerprint(where))
    if dwg is not None and dwg.source_sha256:
        # The preview can deliberately be older than the file on disk. Do
        # not label its geometry as though it came from the newer file.
        if kind == "file" and out.get("sha256") != dwg.source_sha256:
            out["disk_sha"] = out.get("sha") or "unavailable"
            out.pop("bytes", None)
            out.pop("modified", None)
        out.update(sha=dwg.source_sha256[:12], sha256=dwg.source_sha256)
        if fallback_of(ref, model, model_path):
            out["fallback"] = True
    out["size"] = _size(dwg, ref.unit, ref.scale, model.units.length)
    return out


def source_text(info: dict, length_unit: str) -> str:
    """:func:`source_info` / :func:`file_fingerprint` in two lines: the path, then its size on
    disk, check code, unit, scale and size in the model."""
    if info.get("kind") == "missing":
        return "file not found"
    first = info.get("path") or "(the copy in the model)"
    parts = []
    if info.get("bytes") is not None:
        parts.append(f"{info['bytes']:,} bytes")
    if info.get("sha"):
        parts.append(f"check {info['sha']}")
    if info.get("modified"):
        parts.append(info["modified"])
    if info.get("unit"):
        parts.append(f"unit {info['unit']}")
    if info.get("scale") is not None:
        parts.append(f"scale {info['scale']:g}")
    if info.get("size"):
        parts.append(f"{info['size'][0]:,.4g} x {info['size'][1]:,.4g} {length_unit}")
    if info.get("fallback"):
        parts.append("showing embedded copy")
    if info.get("disk_sha"):
        parts.append(f"on disk: {info['disk_sha']} (reload before snapping)")
    return first + ("\n" + " · ".join(parts) if parts else "")


def describe(ref: CadReference, model: Model, model_path: Optional[str] = None) -> str:
    """One line for lists: where it is from and whether it can be shown."""
    kind, where = source_of(ref, model, model_path)
    link = bool(ref.path or ref.rel_path)
    how = "linked + embedded" if link and ref.embedded else "linked" if link else "embedded"
    if kind == "missing":
        return f"{how} - FILE NOT FOUND"
    if link and kind == "embedded":
        return f"{how} - file not found, the embedded copy is shown"
    if fallback_of(ref, model, model_path):
        return f"{how} - the file cannot be read, the embedded copy is shown"
    return how
