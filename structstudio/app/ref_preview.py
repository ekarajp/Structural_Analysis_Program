"""The picture of a drawing in the forms of the References menu.

Before a drawing is placed the user sees it: its lines in their colours, the layers
ticked (the picture follows every tick), the sheet of a PDF page, and how large it is
with the drawing unit / plot scale chosen - the overall width and height are written on
the picture.  Two clicks on the picture measure a length (the clicks snap to the ends of
lines), which is how a wrong unit or scale is seen at once and put right ("this bay is
really 6 m").

The wheel zooms about the cursor, dragging (any button) moves the picture, a double
click fits it again; a click without dragging picks a point to measure from.  The texts
of the drawing are drawn too (so a dimension can be read and measured against).

The picture's own buttons (top right): zoom in, zoom out, fit and full screen (the
window filling the screen, again: back).  Keys: + / - zoom, Home fits, F11 full screen,
F3 snapping on / off, Esc ends what is being done - a length half measured, then the
command itself; never the window.

Clicks snap as in the model window: to the ends of lines, their midpoints, crossings
(curves exactly), centres, the foot of a perpendicular from the first point (the distance
between two parallel lines, measured square to them) and the nearest point on a line -
each shown by its mark and name at the cursor.

The lines are drawn into an image with numpy (:func:`raster_lines`) - a drawing of some
hundred thousand lines is redrawn in a few hundredths of a second, where one painter
call per line would take seconds.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..io.dxf_read import Drawing

MAX_SAMPLES = 6_000_000  # pixels written for one picture


def raster_lines(P: np.ndarray, rgb: np.ndarray, width: int, height: int, background=(255, 255, 255)) -> np.ndarray:
    """Draw segments ``P`` (N, 4: x1, y1, x2, y2 in pixels, y down) with colours ``rgb``
    (N, 3 uint8, or one colour) into an image (height, width, 3) uint8.  One pixel wide,
    clipped to the image."""
    img = np.empty((max(int(height), 1), max(int(width), 1), 3), np.uint8)
    img[:] = np.asarray(background, np.uint8)
    P = np.asarray(P, float).reshape(-1, 4)
    if not len(P):
        return img
    one = np.ndim(rgb) == 1
    w, h = img.shape[1], img.shape[0]
    x1, y1, x2, y2 = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    keep = np.isfinite(P).all(axis=1) & (np.maximum(x1, x2) >= 0) & (np.minimum(x1, x2) <= w - 1) & \
        (np.maximum(y1, y2) >= 0) & (np.minimum(y1, y2) <= h - 1)
    if not keep.any():
        return img
    P = P[keep]
    col = None if one else np.asarray(rgb, np.uint8)[keep]
    x1, y1 = P[:, 0], P[:, 1]
    dx, dy = P[:, 2] - x1, P[:, 3] - y1
    # the part of each segment inside the image (Liang - Barsky): a long line seen from
    # close up is sampled only where it shows
    t0 = np.zeros(len(P))
    t1 = np.ones(len(P))
    with np.errstate(divide="ignore", invalid="ignore"):
        for p, q in ((-dx, x1), (dx, (w - 1) - x1), (-dy, y1), (dy, (h - 1) - y1)):
            r = q / p
            neg, pos = p < 0, p > 0
            t0 = np.where(neg, np.maximum(t0, r), t0)
            t1 = np.where(pos, np.minimum(t1, r), t1)
            t1 = np.where((p == 0) & (q < 0), -1.0, t1)
    ok = t1 >= t0
    if not ok.any():
        return img
    x1, y1, dx, dy, t0, t1 = x1[ok], y1[ok], dx[ok], dy[ok], t0[ok], t1[ok]
    if col is not None:
        col = col[ok]
    n = np.ceil(np.maximum(np.abs(dx), np.abs(dy)) * (t1 - t0)).astype(np.int64) + 1
    total = int(n.sum())
    if total > MAX_SAMPLES:  # (too much for one picture: every line thinner, none left out)
        n = np.maximum((n * (MAX_SAMPLES / total)).astype(np.int64), 1)
        total = int(n.sum())
    idx = np.repeat(np.arange(len(n)), n)
    first = np.cumsum(n) - n
    k = np.arange(total) - first[idx]
    span = np.maximum(n - 1, 1)[idx]
    t = t0[idx] + (t1 - t0)[idx] * (k / span)
    xs = np.rint(x1[idx] + t * dx[idx]).astype(np.int64)
    ys = np.rint(y1[idx] + t * dy[idx]).astype(np.int64)
    good = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if one:
        img[ys[good], xs[good]] = np.asarray(rgb, np.uint8)
    else:
        img[ys[good], xs[good]] = col[idx[good]]
    return img


def _ink_colours(rgb: np.ndarray, background, ink) -> np.ndarray:
    """The drawing's colours as they can be seen on ``background``: those too near it
    (white lines on a white form, black on a dark one) in ``ink``."""
    c = rgb.astype(float)
    lum = c @ np.array([0.299, 0.587, 0.114])
    bg = float(np.asarray(background, float) @ np.array([0.299, 0.587, 0.114]))
    out = rgb.copy()
    out[np.abs(lum - bg) < 70.0] = np.asarray(ink, np.uint8)
    if bg > 128:  # a light form: the bright CAD colours (yellow, cyan) darker
        bright = (np.abs(lum - bg) >= 70.0) & (lum > 160)
        out[bright] = (c[bright] * 0.62).astype(np.uint8)
    return out


def _length_text(metres: float) -> str:
    v = abs(metres)
    if v >= 1000:
        return f"{metres / 1000:,.3f} km"
    if v >= 1:
        return f"{metres:,.3f} m"
    if v >= 0.01:
        return f"{metres * 100:,.2f} cm"
    return f"{metres * 1000:,.2f} mm"


class DrawingPreview(QtWidgets.QWidget):
    """The picture of a :class:`Drawing` (see the module text)."""

    measured = QtCore.Signal(float)  # the distance of the two points clicked, in file units
    picked = QtCore.Signal()  # a point to place the drawing by was clicked (see places())
    mode_changed = QtCore.Signal(str)  # (Esc ended the command: "none")
    SNAP_PX = 9.0
    # the kinds of snap points and which wins when several are near: the ends of lines,
    # crossings, centres and points first, then midpoints, the foot of a perpendicular,
    # the nearest point on a line
    SNAP_KINDS = ("end", "intersection", "center", "midpoint", "perpendicular", "nearest")
    SNAP_TIER = {"end": 0, "intersection": 0, "center": 0, "midpoint": 1, "perpendicular": 2, "nearest": 3}
    SNAP_NAMES = {"end": "Endpoint", "intersection": "Intersection", "center": "Center", "midpoint": "Midpoint",
                  "perpendicular": "Perpendicular", "nearest": "Nearest"}
    ZOOM_STEP = 1.5

    def __init__(self, parent=None, measuring: bool = True):
        super().__init__(parent)
        self.dwg: Optional[Drawing] = None
        self._off: set = set()
        self._metres = 1.0  # metres per file unit (the drawing unit x scale) - for the texts
        self._measuring = bool(measuring)
        self._image: Optional[QtGui.QImage] = None
        self._buf = None
        self._scale = 1.0  # pixels per file unit
        self._centre = (0.0, 0.0)  # the file point in the middle of the widget
        self._fitted = True
        self._drag = None
        self._press = None  # a left press that may become a click (a pick) or a drag (a move)
        self._pick: list = []  # file points clicked (0, 1 or 2)
        # what a click does (measuring previews): "measure" a length - clicked at its two ends or
        # dragged from one to the other - or "pick" the points the drawing is placed by (1, 2)
        self._mode = "measure"
        self._places: list = []
        # point 1 before any is picked (shown from the start: a click moves it - see default_place)
        self._place_default: Optional[Tuple[float, float]] = None
        self.show_places = True  # (the form: only while the drawing is placed by points)
        self._cursor: Optional[Tuple[float, float]] = None  # the drawing's coordinates under the mouse
        self.coord_unit = ""  # the unit its coordinates are in ("mm"; a sheet: "mm on the sheet")
        self._dim = None  # the start of a dimension being dragged
        self._hover: Optional[Tuple[float, float]] = None
        self._hover_kind: Optional[str] = None
        self._shown = 0
        self.snap_on = True
        self.snap_kinds = set(self.SNAP_KINDS)
        self._snapper = None
        self._full = None  # (the window's state before Full Screen)
        self._buttons = {}
        for key, text, tip in (("in", "+", "Zoom in (+)"), ("out", "\u2212", "Zoom out (-)"),
                               ("fit", "\u2922", "Fit the drawing (Home, or double click)"),
                               ("full", "\u26f6", "Full screen: the window fills the screen - again: back (F11)")):
            b = QtWidgets.QToolButton(self)
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(False)
            b.setFixedSize(28, 28)
            b.setFocusPolicy(QtCore.Qt.NoFocus)
            f = b.font()
            f.setPointSizeF(f.pointSizeF() + 3)
            b.setFont(f)
            self._buttons[key] = b
        self._buttons["in"].clicked.connect(lambda: self.zoom(self.ZOOM_STEP))
        self._buttons["out"].clicked.connect(lambda: self.zoom(1.0 / self.ZOOM_STEP))
        self._buttons["fit"].clicked.connect(self.fit)
        self._buttons["full"].clicked.connect(self.toggle_full_screen)
        self.setMinimumSize(360, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.WheelFocus)
        self.setCursor(QtCore.Qt.CrossCursor if measuring else QtCore.Qt.OpenHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    # ------------------------------------------------------------- what is shown
    def set_drawing(self, dwg: Optional[Drawing], layers_off: Sequence[str] = (), metres_per_unit: float = 1.0):
        self.dwg = dwg
        self._off = set(layers_off)
        self._metres = float(metres_per_unit) if metres_per_unit and metres_per_unit > 0 else 1.0
        self._pick, self._hover = [], None
        self._mask = None
        self._snapper = None
        self._places = []
        self._place_default = self.default_place() if dwg is not None else None
        self.fit()

    def set_highlight(self, layers: Sequence[str] = ()):
        """Draw the lines of these layers (when shown) in a colour of their own."""
        hl = set(layers)
        if hl != (getattr(self, "_highlight", None) or set()):
            self._highlight = hl
            self._redraw()

    def set_layers_off(self, layers_off: Sequence[str]):
        if set(layers_off) != self._off:
            self._off = set(layers_off)
            self._mask = None
            self._snapper = None
            self._redraw()

    def set_metres_per_unit(self, metres: float):
        metres = float(metres) if metres and metres > 0 else 1.0
        if metres != self._metres:
            self._metres = metres
            self.update()

    def measured_length(self) -> Optional[float]:
        """The distance of the two points clicked (file units); None: not two yet."""
        if len(self._pick) < 2:
            return None
        return math.dist(self._pick[0], self._pick[1])

    def clear_measure(self):
        self._pick = []
        self.update()

    def shown_segments(self) -> int:
        return self._shown

    # ------------------------------------------------------------- the view
    def _visible(self) -> np.ndarray:
        d = self.dwg
        m = getattr(self, "_mask", None)
        if m is None:
            from . import cadref
            m = cadref.seg_shown(d, cadref.layers_on(d, self._off))
            self._mask = m
        return m

    def _box(self) -> Optional[Tuple[float, float, float, float]]:
        """What Fit shows: the sheet of a PDF page, else the lines shown (all of them when
        every layer is off)."""
        d = self.dwg
        if d is None:
            return None
        if d.sheet:
            return (0.0, 0.0, float(d.sheet[0]), float(d.sheet[1]))
        if not len(d.seg):
            return None
        s = d.seg[self._visible()]
        if not len(s):
            s = d.seg
        return (float(min(s[:, 0].min(), s[:, 2].min())), float(min(s[:, 1].min(), s[:, 3].min())),
                float(max(s[:, 0].max(), s[:, 2].max())), float(max(s[:, 1].max(), s[:, 3].max())))

    def fit(self):
        b = self._box()
        self._fitted = True
        if b is not None:
            w, h = max(self.width() - 56, 20), max(self.height() - 56, 20)
            bw, bh = max(b[2] - b[0], 1e-12), max(b[3] - b[1], 1e-12)
            self._scale = min(w / bw, h / bh)
            self._centre = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
        self._redraw()

    def zoom(self, factor: float, at: Optional[Tuple[float, float]] = None):
        """Zoom by ``factor`` about widget point ``at`` (the middle of the picture)."""
        if self.dwg is None or not factor or factor <= 0:
            return
        px, py = at if at is not None else (self.width() * 0.5, self.height() * 0.5)
        before = self.to_file(px, py)
        self._scale = min(max(self._scale * factor, 1e-12), 1e12)
        after = self.to_file(px, py)
        self._centre = (self._centre[0] + before[0] - after[0], self._centre[1] + before[1] - after[1])
        self._fitted = False
        self._redraw()

    def toggle_full_screen(self):
        """The window the picture is in fills the screen (again: back as it was)."""
        w = self.window()
        if self._full is None:
            self._full = w.saveGeometry()
            w.showMaximized()
            self._buttons["full"].setToolTip("Back to the window's own size (F11)")
        else:
            w.showNormal()
            w.restoreGeometry(self._full)
            self._full = None
            self._buttons["full"].setToolTip("Full screen: the window fills the screen - again: back (F11)")

    def is_full_screen(self) -> bool:
        return self._full is not None

    def _place_buttons(self):
        x = self.width() - 6
        for key in ("full", "fit", "out", "in"):
            b = self._buttons[key]
            x -= b.width()
            b.move(x, 6)
            x -= 3

    def to_widget(self, xy) -> Tuple[float, float]:
        return (self.width() * 0.5 + (xy[0] - self._centre[0]) * self._scale,
                self.height() * 0.5 - (xy[1] - self._centre[1]) * self._scale)

    def to_file(self, px, py) -> Tuple[float, float]:
        return (self._centre[0] + (px - self.width() * 0.5) / self._scale,
                self._centre[1] - (py - self.height() * 0.5) / self._scale)

    def _colours(self):
        pal = self.palette()
        bg = pal.color(QtGui.QPalette.Base)
        ink = pal.color(QtGui.QPalette.Text)
        return (bg.red(), bg.green(), bg.blue()), (ink.red(), ink.green(), ink.blue())

    def _redraw(self):
        d = self.dwg
        w, h = max(self.width(), 1), max(self.height(), 1)
        bg, ink = self._colours()
        if d is None or not len(d.seg):
            self._image, self._shown = None, 0
            self.update()
            return
        from . import cadref
        self._shown = int(self._visible().sum())
        # (the glyphs a PDF has as outlines are lines; the texts are written in paintEvent)
        s, colours = cadref.shown_lines(None, d, self._off, texts=True, strings=False)
        hl = getattr(self, "_highlight", None)
        if hl:  # (the lines of these layers drawn again over the rest, in orange: to be seen and checked)
            on = cadref.layers_on(d, self._off) & np.array([n in hl for n in d.layers], bool)
            H = d.seg[cadref.seg_shown(d, on)]
            if len(H):
                s = np.vstack([s, H])
                colours = np.vstack([_ink_colours(colours, bg, ink) if len(colours) else np.zeros((0, 3), np.uint8),
                                     np.tile(np.array([[255, 140, 0]], np.uint8), (len(H), 1))])
                self._inked = True
        cx, cy = self._centre
        k = self._scale
        P = np.empty((len(s), 4))
        P[:, 0] = w * 0.5 + (s[:, 0] - cx) * k
        P[:, 1] = h * 0.5 - (s[:, 1] - cy) * k
        P[:, 2] = w * 0.5 + (s[:, 2] - cx) * k
        P[:, 3] = h * 0.5 - (s[:, 3] - cy) * k
        if getattr(self, "_inked", False):
            self._inked = False
            img = raster_lines(P, colours, w, h, bg)
        else:
            img = raster_lines(P, _ink_colours(colours, bg, ink) if len(s) else np.zeros((0, 3), np.uint8), w, h, bg)
        self._buf = np.ascontiguousarray(img)
        self._image = QtGui.QImage(self._buf.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        self.update()

    # ------------------------------------------------------------- snapping in the picture
    def _snap(self, px: float, py: float, previous=None) -> Tuple[float, float]:
        """The snap point within a few pixels of the cursor (see the module text), else the
        point under it."""
        return self.snap_hit(px, py, previous)[0]

    def _the_snapper(self):
        if self._snapper is None and self.dwg is not None:
            from ..model.references import CadReference
            from . import cadref
            # (the drawing as a reference lying at its own coordinates: one file unit = one "m")
            ref = CadReference("preview", unit="m", layers_off=sorted(self._off), pinned=False)
            self._snapper = cadref.RefSnapper([(ref, self.dwg)], "m")
        return self._snapper

    def snap_hit(self, px: float, py: float, previous=None) -> Tuple[Tuple[float, float], Optional[str]]:
        """(point, kind): kind one of SNAP_KINDS, None: no snap point near."""
        q = self.to_file(px, py)
        d = self.dwg
        if d is None or not len(d.seg) or not self.snap_on or not self.snap_kinds:
            return q, None
        sn = self._the_snapper()
        if not sn:
            return q, None
        r = self.SNAP_PX / self._scale
        kinds = self.snap_kinds
        try:
            hits = sn.hits(q, r, previous=previous, kinds=tuple(kinds), midpoints="midpoint" in kinds,
                           intersections="intersection" in kinds, nearest="nearest" in kinds,
                           perpendicular="perpendicular" in kinds and previous is not None)
        except Exception:  # (a snap point is a help: a bad one never stops the picking)
            return q, None
        best, key = None, None
        for (u, v), kind, _what in hits:
            if kind not in kinds:
                continue
            dist = math.hypot(u - q[0], v - q[1])
            if dist > r * 1.000001:
                continue
            k = (self.SNAP_TIER.get(kind, 4), dist)
            if key is None or k < key:
                best, key = ((float(u), float(v)), kind), k
        return best if best is not None else (q, None)

    def set_snap(self, on: bool):
        self.snap_on = bool(on)
        self._hover_kind = None
        self.update()

    def escape(self) -> str:
        """Esc: a length half measured (or being dragged) is dropped; with nothing half done
        the command ends ("none": clicks do nothing, the picture still moves).  What was
        ended: "measure" (the half length) | "command" | "" (nothing)."""
        if self._dim is not None or len(self._pick) == 1 or self._press is not None:
            self._dim, self._press = None, None
            if len(self._pick) == 1:
                self._pick = []
            self.update()
            return "measure"
        if self._mode != "none":
            self.set_mode("none")
            self.mode_changed.emit("none")
            return "command"
        return ""

    # ------------------------------------------------------------- events
    def resizeEvent(self, ev):
        self._place_buttons()
        if self._fitted:
            self.fit()
        else:
            self._redraw()

    def wheelEvent(self, ev):
        if self.dwg is None:
            return
        steps = ev.angleDelta().y() / 120.0
        if not steps:
            return
        pos = ev.position()
        self.zoom(1.25 ** steps, (pos.x(), pos.y()))
        ev.accept()

    def keyPressEvent(self, ev):
        k = ev.key()
        if k == QtCore.Qt.Key_Escape and not self._measuring:  # (a picture only looked at: the form's own Esc)
            super().keyPressEvent(ev)
            return
        if k in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal):
            self.zoom(self.ZOOM_STEP)
        elif k in (QtCore.Qt.Key_Minus, QtCore.Qt.Key_Underscore):
            self.zoom(1.0 / self.ZOOM_STEP)
        elif k == QtCore.Qt.Key_Home:
            self.fit()
        elif k == QtCore.Qt.Key_F11:
            self.toggle_full_screen()
        elif k == QtCore.Qt.Key_F3:
            self.set_snap(not self.snap_on)
        elif k == QtCore.Qt.Key_Escape:
            self.escape()  # (never the window: the form's Cancel closes it)
        else:
            super().keyPressEvent(ev)
            return
        ev.accept()

    def set_mode(self, mode: str):
        """"measure" (a length) | "pick" (the points to place the drawing by) | "none"
        (clicks do nothing: the picture is only looked at and moved)."""
        self._mode = mode if mode in ("pick", "none") else "measure"
        self._pick, self._dim = [], None
        self.update()

    def mode(self) -> str:
        return self._mode

    def places(self) -> list:
        """The points (file coordinates) to place the drawing by: one or two - the point 1
        offered at first (see default_place) until one is picked; none only when there is
        no drawing (or the offer was taken away: set_default_place(None))."""
        if self._places:
            return list(self._places)
        return [self._place_default] if self._place_default is not None else []

    def picked_places(self) -> list:
        """Only the points clicked (not the one offered)."""
        return list(self._places)

    def clear_places(self):
        """Back to the point offered at first."""
        self._places = []
        self.update()

    def set_default_place(self, xy: Optional[Tuple[float, float]]):
        self._place_default = None if xy is None else (float(xy[0]), float(xy[1]))
        self.update()

    def default_place(self) -> Optional[Tuple[float, float]]:
        """The point 1 offered before any is picked: the drawing's own 0, 0 when it lies on
        the drawing, else its lower left corner - each moved onto the end of a line or a
        crossing near it, when there is one."""
        d = self.dwg
        if d is None or not len(d.seg):
            return None
        s = d.seg[self._visible()]
        if not len(s):
            s = d.seg
        x0, y0 = float(min(s[:, 0].min(), s[:, 2].min())), float(min(s[:, 1].min(), s[:, 3].min()))
        x1, y1 = float(max(s[:, 0].max(), s[:, 2].max())), float(max(s[:, 1].max(), s[:, 3].max()))
        size = max(x1 - x0, y1 - y0, 1e-12)
        pad = 0.05 * size
        c = (0.0, 0.0) if (x0 - pad <= 0.0 <= x1 + pad and y0 - pad <= 0.0 <= y1 + pad) else (x0, y0)
        hits = []
        try:
            sn = self._the_snapper()
            for reach in (0.04, 0.1, 0.25):  # (the nearest crossing - a grid crossing, usually - or end)
                hits = sn.hits(c, reach * size, kinds=("end", "intersection"), midpoints=False, intersections=True,
                               nearest=False, perpendicular=False) if sn else []
                if hits:
                    break
        except Exception:
            hits = []
        best = min(hits, key=lambda h: (0 if h[1] == "intersection" else 1, math.dist(h[0], c)), default=None)
        return (float(best[0][0]), float(best[0][1])) if best is not None else c

    def mousePressEvent(self, ev):
        pos = ev.position()
        pan = ev.button() in (QtCore.Qt.MiddleButton, QtCore.Qt.RightButton) or \
            (ev.button() == QtCore.Qt.LeftButton and not self._measuring)
        if pan:
            self._drag = (pos.x(), pos.y(), self._centre)
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif ev.button() == QtCore.Qt.LeftButton:
            self._press = (pos.x(), pos.y())

    def _place_at(self, px: float, py: float):
        if self.dwg is None:
            return
        if len(self._places) >= 2:
            self._places = []
        p = self._snap(px, py, self._places[0] if len(self._places) == 1 else None)
        if not self._places or math.dist(self._places[0], p) > 0:
            self._places.append(p)
        self.picked.emit()
        self.update()

    def _pick_at(self, px: float, py: float):
        if self.dwg is None:
            return
        p = self._snap(px, py, self._pick[0] if len(self._pick) == 1 else None)
        if len(self._pick) >= 2:
            self._pick = []
        self._pick.append(p)
        if len(self._pick) == 2:
            if math.dist(*self._pick) <= 0:
                self._pick.pop()
            else:
                self.measured.emit(math.dist(*self._pick))
        self.update()

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if self.dwg is not None:
            self._cursor = self.to_file(pos.x(), pos.y())
            if self._drag is None and not (self._measuring and self._mode != "none"):
                self.update()  # (the coordinates written follow the mouse)
        if self._press is not None and self._mode == "none":  # (no command: a drag moves the picture)
            if abs(pos.x() - self._press[0]) + abs(pos.y() - self._press[1]) > 5:
                self._drag = (self._press[0], self._press[1], self._centre)
                self._press = None
                self.setCursor(QtCore.Qt.ClosedHandCursor)
        if self._press is not None and self._drag is None and self._dim is None and \
                abs(pos.x() - self._press[0]) + abs(pos.y() - self._press[1]) > 5:
            if self._mode == "measure" and self.dwg is not None:
                # the left button dragged in measuring: a dimension from where it was pressed
                self._dim = self._snap(*self._press)
                self._pick = [self._dim]
                self._press = None
            else:  # (picking: the picture moves; a click without dragging picks)
                self._drag = (self._press[0], self._press[1], self._centre)
                self._press = None
                self.setCursor(QtCore.Qt.ClosedHandCursor)
        if self._drag is not None:
            x0, y0, c = self._drag
            self._centre = (c[0] - (pos.x() - x0) / self._scale, c[1] + (pos.y() - y0) / self._scale)
            self._fitted = False
            self._redraw()
        elif self._measuring and self.dwg is not None and self._mode != "none":
            prev = self._dim if self._dim is not None else (self._pick[0] if len(self._pick) == 1 else None)
            if self._mode == "pick":
                prev = self._places[0] if len(self._places) == 1 else None
            self._hover, self._hover_kind = self.snap_hit(pos.x(), pos.y(), prev)
            self.update()
        elif self._hover is not None:
            self._hover, self._hover_kind = None, None
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._dim is not None and ev.button() == QtCore.Qt.LeftButton:
            pos = ev.position()
            end = self._snap(pos.x(), pos.y(), self._dim)
            start, self._dim = self._dim, None
            self._pick = [start]
            if math.dist(start, end) > 0:
                self._pick.append(end)
                self.measured.emit(math.dist(start, end))
            self.update()
            return
        if self._press is not None and ev.button() == QtCore.Qt.LeftButton:
            x, y = self._press
            self._press = None
            if self._mode == "pick":
                self._place_at(x, y)
            elif self._mode == "measure":
                self._pick_at(x, y)
            return
        if self._drag is not None:
            self._drag = None
            self.setCursor(QtCore.Qt.CrossCursor if self._measuring else QtCore.Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, ev):
        self._press, self._dim = None, None
        if len(self._pick) == 1:
            self._pick = []
        self.fit()

    def leaveEvent(self, ev):
        self._hover = None
        self._cursor = None
        self.update()

    # ------------------------------------------------------------- painting
    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        pal = self.palette()
        bg, ink = pal.color(QtGui.QPalette.Base), pal.color(QtGui.QPalette.Text)
        if self._image is not None:
            p.drawImage(0, 0, self._image)
        else:
            p.fillRect(self.rect(), bg)
        d = self.dwg
        if d is None:
            p.setPen(ink)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "No drawing")
            p.end()
            return
        self._paint_texts(p, bg, ink)
        soft = QtGui.QColor(ink)
        soft.setAlpha(110)
        accent = pal.color(QtGui.QPalette.Highlight)
        f = p.font()
        f.setPointSizeF(max(f.pointSizeF() - 0.5, 7.0))
        p.setFont(f)
        if d.sheet:  # the sheet of a PDF page
            a, b = self.to_widget((0.0, 0.0)), self.to_widget(d.sheet)
            p.setPen(QtGui.QPen(soft, 1, QtCore.Qt.DashLine))
            p.drawRect(QtCore.QRectF(QtCore.QPointF(a[0], b[1]), QtCore.QPointF(b[0], a[1])))
        e = self._extent()
        if e is not None:  # the overall size, written under and beside the lines
            (x0, y0), (x1, y1) = self.to_widget((e[0], e[1])), self.to_widget((e[2], e[3]))
            p.setPen(QtGui.QPen(accent, 1))
            # (above the line of hints at the foot of the picture: the two never on each other)
            yb = min(y0 + 14, self.height() - self.HINT_BAND - 16)
            xl = max(x0 - 14, 16)
            p.drawLine(QtCore.QPointF(x0, yb), QtCore.QPointF(x1, yb))
            p.drawLine(QtCore.QPointF(xl, y0), QtCore.QPointF(xl, y1))
            for x in (x0, x1):
                p.drawLine(QtCore.QPointF(x, yb - 4), QtCore.QPointF(x, yb + 4))
            for y in (y0, y1):
                p.drawLine(QtCore.QPointF(xl - 4, y), QtCore.QPointF(xl + 4, y))
            self._label(p, (0.5 * (x0 + x1), yb + 10), _length_text((e[2] - e[0]) * self._metres), accent, bg)
            self._label(p, (xl, 0.5 * (y0 + y1)), _length_text((e[3] - e[1]) * self._metres), accent, bg, upright=True)
        # the length being measured
        pts = list(self._pick)
        if len(pts) == 1 and self._hover is not None:
            pts.append(self._hover)
        red = QtGui.QColor(214, 40, 40)
        if self._measuring and self._hover is not None:
            self._paint_snap(p, self.to_widget(self._hover), self._hover_kind, bg)
        if pts:
            p.setPen(QtGui.QPen(red, 2))
            w0 = self.to_widget(pts[0])
            p.drawEllipse(QtCore.QPointF(*w0), 3.5, 3.5)
            if len(pts) == 2:
                w1 = self.to_widget(pts[1])
                p.drawLine(QtCore.QPointF(*w0), QtCore.QPointF(*w1))
                p.drawEllipse(QtCore.QPointF(*w1), 3.5, 3.5)
                self._label(p, (0.5 * (w0[0] + w1[0]), 0.5 * (w0[1] + w1[1]) - 12),
                            _length_text(math.dist(pts[0], pts[1]) * self._metres), red, bg)
        # the points to place it by: numbered (point 1 offered at first: dashed, "click to move it")
        blue = QtGui.QColor(20, 110, 220)
        if self.show_places and self._measuring and not self._places and self._place_default is not None:
            wq = self.to_widget(self._place_default)
            p.save()
            p.setRenderHint(QtGui.QPainter.Antialiasing, True)
            p.setPen(QtGui.QPen(blue, 2, QtCore.Qt.DashLine))
            p.drawEllipse(QtCore.QPointF(*wq), 9.0, 9.0)
            p.setPen(QtGui.QPen(blue, 2))
            p.drawLine(QtCore.QPointF(wq[0] - 14, wq[1]), QtCore.QPointF(wq[0] + 14, wq[1]))
            p.drawLine(QtCore.QPointF(wq[0], wq[1] - 14), QtCore.QPointF(wq[0], wq[1] + 14))
            p.restore()
            text = "1  (offered - click a point to move it there)"
            self._label(p, (wq[0] + 22 + 0.5 * p.fontMetrics().horizontalAdvance(text), wq[1] - 16), text, blue, bg)
        for n, q in enumerate(self._places if self.show_places else [], 1):
            wq = self.to_widget(q)
            p.setPen(QtGui.QPen(blue, 2))
            p.drawEllipse(QtCore.QPointF(*wq), 6.0, 6.0)
            p.drawLine(QtCore.QPointF(wq[0] - 9, wq[1]), QtCore.QPointF(wq[0] + 9, wq[1]))
            p.drawLine(QtCore.QPointF(wq[0], wq[1] - 9), QtCore.QPointF(wq[0], wq[1] + 9))
            self._label(p, (wq[0] + 14, wq[1] - 12), str(n), blue, bg)
        if len(self._places) == 2 and self.show_places:
            p.setPen(QtGui.QPen(blue, 1, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(*self.to_widget(self._places[0])), QtCore.QPointF(*self.to_widget(self._places[1])))
        self._paint_origin(p, bg)
        self._paint_coordinates(p, bg, ink)
        p.setPen(soft)
        hint = "wheel: zoom   right drag: move   double click: fit"
        if self._measuring:
            hint = {"pick": "click a point (and a second) to place the drawing by   ",
                    "measure": "drag (or click two points) to measure a length   ",
                    "none": "drag: move   "}[self._mode] + hint
            if self._mode != "none":
                hint += f"   snap {'on' if self.snap_on else 'off'} (F3)   Esc: end"
        p.drawText(QtCore.QRectF(6, self.height() - 18, self.width() - 12, 16),
                   QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, hint)
        p.end()

    def _number(self, v: float) -> str:
        a = abs(v)
        digits = 0 if a >= 1000 else 1 if a >= 100 else 2 if a >= 10 else 3
        return f"{v:,.{digits}f}"

    def _paint_origin(self, p: QtGui.QPainter, bg):
        """The drawing's own 0, 0: its axes (X red, Y green) where it is on the picture."""
        x, y = self.to_widget((0.0, 0.0))
        if not (-2 <= x <= self.width() + 2 and -2 <= y <= self.height() + 2):
            return
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        L = 34.0
        for (dx, dy), colour, name in (((L, 0.0), QtGui.QColor(210, 40, 40), "X"),
                                       ((0.0, -L), QtGui.QColor(20, 150, 60), "Y")):
            p.setPen(QtGui.QPen(colour, 2))
            p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x + dx, y + dy))
            ux, uy = (dx / L, dy / L)
            tip = QtCore.QPointF(x + dx, y + dy)
            p.setBrush(colour)
            p.drawPolygon(QtGui.QPolygonF([tip, QtCore.QPointF(tip.x() - 7 * ux - 3.5 * uy, tip.y() - 7 * uy + 3.5 * ux),
                                           QtCore.QPointF(tip.x() - 7 * ux + 3.5 * uy, tip.y() - 7 * uy - 3.5 * ux)]))
            p.drawText(QtCore.QPointF(x + dx + 4 * ux + (2 if name == "X" else -4), y + dy + 4 * uy + (4 if name == "X" else -2)),
                       name)
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(QtGui.QPen(QtGui.QColor(60, 60, 60), 1.5))
        p.drawRect(QtCore.QRectF(x - 3, y - 3, 6, 6))
        p.restore()
        self._label(p, (x - 22, y + 14), "0, 0", QtGui.QColor(60, 60, 60), bg)

    def _paint_coordinates(self, p: QtGui.QPainter, bg, ink):
        """Top left: the drawing's coordinates under the mouse (the snap point when one is
        shown), and where its 0, 0 is when it is off the picture."""
        lines = []
        q = self._hover if (self._hover is not None and self._measuring and self._mode != "none") else self._cursor
        unit = f" {self.coord_unit}" if self.coord_unit else ""
        if q is not None:
            lines.append(f"X = {self._number(q[0])}   Y = {self._number(q[1])}{unit}")
            if self.dwg is not None and self.dwg.sheet and self._metres:  # (a sheet: and in the real size)
                lines.append(f"real: {self._number(q[0] * self._metres)}, {self._number(q[1] * self._metres)} m")
        x, y = self.to_widget((0.0, 0.0))
        if self.dwg is not None and not (0 <= x <= self.width() and 0 <= y <= self.height()):
            h = "left" if x < 0 else "right" if x > self.width() else ""
            v = "above" if y < 0 else "below" if y > self.height() else ""
            arrow = {("left", ""): "\u2190", ("right", ""): "\u2192", ("", "above"): "\u2191", ("", "below"): "\u2193",
                     ("left", "above"): "\u2196", ("right", "above"): "\u2197", ("left", "below"): "\u2199",
                     ("right", "below"): "\u2198"}.get((h, v), "")
            lines.append(f"0, 0 of the drawing: off the picture {arrow} ({' and '.join(w for w in (h, v) if w)})")
        if not lines:
            return
        fm = p.fontMetrics()
        w = max(fm.horizontalAdvance(t) for t in lines) + 12
        hgt = fm.height() * len(lines) + 6
        box = QtCore.QRectF(6, 6, w, hgt)
        back = QtGui.QColor(bg)
        back.setAlpha(225)
        p.fillRect(box, back)
        p.setPen(QtGui.QPen(QtGui.QColor(ink), 1))
        for k, t in enumerate(lines):
            p.drawText(QtCore.QPointF(12, 6 + fm.ascent() + 3 + k * fm.height()), t)

    def _paint_snap(self, p: QtGui.QPainter, at, kind: Optional[str], bg):
        """The mark of a snap point as CAD draws it, and its name."""
        x, y = at
        c = QtGui.QColor(0, 150, 60) if kind else QtGui.QColor(214, 40, 40)
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.setPen(QtGui.QPen(c, 2))
        p.setBrush(QtCore.Qt.NoBrush)
        r = 6.0
        P = QtCore.QPointF
        if kind == "end":
            p.drawRect(QtCore.QRectF(x - r, y - r, 2 * r, 2 * r))
        elif kind == "midpoint":
            p.drawPolygon(QtGui.QPolygonF([P(x, y - r), P(x + r, y + r * 0.8), P(x - r, y + r * 0.8)]))
        elif kind == "intersection":
            p.drawLine(P(x - r, y - r), P(x + r, y + r))
            p.drawLine(P(x - r, y + r), P(x + r, y - r))
        elif kind == "center":
            p.drawEllipse(P(x, y), r, r)
        elif kind == "perpendicular":
            p.drawLine(P(x - r, y + r), P(x + r, y + r))
            p.drawLine(P(x - r, y + r), P(x - r, y - r))
            p.drawLine(P(x - r, y), P(x, y))
            p.drawLine(P(x, y), P(x, y + r))
        elif kind == "nearest":
            p.drawPolygon(QtGui.QPolygonF([P(x - r, y - r), P(x + r, y - r), P(x - r, y + r), P(x + r, y + r)]))
        else:  # (no snap point: the point under the cursor)
            p.setPen(QtGui.QPen(c, 1))
            p.drawRect(QtCore.QRectF(x - 4, y - 4, 8, 8))
        p.restore()
        if kind:
            self._label(p, (x + 12 + 4 * len(self.SNAP_NAMES[kind]), y + 18), self.SNAP_NAMES[kind], c, bg)

    MIN_TEXT_PX = 5.0  # smaller letters cannot be read: not written
    HINT_BAND = 20  # px at the foot kept for the hints
    MAX_TEXTS_DRAWN = 4000

    def _paint_texts(self, p: QtGui.QPainter, bg, ink):
        """The texts of the layers shown, written as text (readable at any zoom, where the
        letters are large enough to read)."""
        d = self.dwg
        texts = getattr(d, "texts", None)
        if not texts:
            return
        k = self._scale
        w, h = self.width(), self.height()
        on = [n not in self._off for n in d.layers]
        back = (bg.red(), bg.green(), bg.blue())
        dark = (ink.red(), ink.green(), ink.blue())
        font = QtGui.QFont(p.font())
        font.setFamilies(["Tahoma", "Segoe UI", "Arial", "DejaVu Sans"])
        drawn = 0
        p.save()
        p.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
        for (x, y, height, ang, string, lay, rgb, across, up, width, wf) in texts:
            px = height * k / 0.72  # the size of the font for capitals ``height`` high
            if px < self.MIN_TEXT_PX / 0.72 or not on[lay]:
                continue
            wx, wy = w * 0.5 + (x - self._centre[0]) * k, h * 0.5 - (y - self._centre[1]) * k
            reach = px * (len(string) + 2)
            if wx < -reach or wx > w + reach or wy < -reach or wy > h + reach:
                continue
            font.setPixelSize(max(int(round(px)), 1))
            fm = QtGui.QFontMetricsF(font)
            adv = fm.horizontalAdvance(string) or 1.0
            sx = (width * k / adv) if width > 0 else (wf or 1.0)
            c = _ink_colours(np.array([rgb], np.uint8), back, dark)[0]
            p.save()
            p.translate(wx, wy)
            p.rotate(-ang)
            p.scale(sx, 1.0)
            p.setFont(font)
            p.setPen(QtGui.QColor(int(c[0]), int(c[1]), int(c[2])))
            cap = height * k
            dy = {0: 0.0, 1: -0.22 * cap, 2: 0.5 * cap, 3: cap}.get(up, 0.0)
            p.drawText(QtCore.QPointF(-0.5 * across * adv, dy), string)
            p.restore()
            drawn += 1
            if drawn >= self.MAX_TEXTS_DRAWN:
                break
        p.restore()
        self._texts_drawn = drawn

    def _extent(self) -> Optional[Tuple[float, float, float, float]]:
        d = self.dwg
        if d is None or not len(d.seg):
            return None
        s = d.seg[self._visible()]
        if not len(s):
            return None
        return (float(min(s[:, 0].min(), s[:, 2].min())), float(min(s[:, 1].min(), s[:, 3].min())),
                float(max(s[:, 0].max(), s[:, 2].max())), float(max(s[:, 1].max(), s[:, 3].max())))

    @staticmethod
    def _label(p: QtGui.QPainter, at, text: str, colour, background, upright: bool = False):
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 8, fm.height() + 2
        p.save()
        p.translate(at[0], at[1])
        if upright:
            p.rotate(-90)
        r = QtCore.QRectF(-w * 0.5, -h * 0.5, w, h)
        back = QtGui.QColor(background)
        back.setAlpha(225)
        p.fillRect(r, back)
        p.setPen(colour)
        p.drawText(r, QtCore.Qt.AlignCenter, text)
        p.restore()


def render(dwg: Drawing, width: int = 1400, height: int = 1000, layers_off: Sequence[str] = (),
           background=(255, 255, 255), ink=(20, 20, 20)) -> np.ndarray:
    """The picture of a drawing as an image array (for checks and tests; no widget)."""
    from . import cadref
    s, colours = cadref.shown_lines(None, dwg, layers_off)
    if dwg.sheet:
        b = (0.0, 0.0, float(dwg.sheet[0]), float(dwg.sheet[1]))
    elif len(s):
        b = (s[:, (0, 2)].min(), s[:, (1, 3)].min(), s[:, (0, 2)].max(), s[:, (1, 3)].max())
    else:
        return raster_lines(np.zeros((0, 4)), np.zeros((0, 3), np.uint8), width, height, background)
    k = min((width - 20) / max(b[2] - b[0], 1e-12), (height - 20) / max(b[3] - b[1], 1e-12))
    cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    P = np.column_stack([width * 0.5 + (s[:, 0] - cx) * k, height * 0.5 - (s[:, 1] - cy) * k,
                         width * 0.5 + (s[:, 2] - cx) * k, height * 0.5 - (s[:, 3] - cy) * k])
    return raster_lines(P, _ink_colours(colours, background, ink), width, height, background)
