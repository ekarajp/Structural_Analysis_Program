"""Putting a CAD reference in place on screen (References menu), CAD style:

* **Move** - a base point and where it goes (clicked, or typed: a distance toward the
  cursor, ``dx,dy``).
* **Rotate** - a centre, a start direction and an end direction (or the angle typed).
  Start on a point of the drawing and end on a point of the model (both snapped to
  points): when they are not as far from the centre the command says by how much and
  asks whether to resize the drawing too.

(Align (2 Points) - move and turn in one - is no longer a command of its own, 2026-11-29:
Import by points does it when a drawing comes in, Move then Rotate afterwards; its tool
remains, under the clicks that put an imported drawing in place.)
* **Scale by a Known Length** - two points of the drawing whose real distance is known,
  then that distance typed: the drawing is resized about the first point.  (Only the
  typed length resizes: a stray third click does nothing.)

Each tool works in the plan / elevation window that shows the reference.  With several
references in the window the first click chooses the one whose line is clicked.  A
pinned reference asks before it is moved, and is pinned again when it is in place.
When the reference is changed under a command that is half done (Undo, the Manage
form), the command starts again rather than go on from points that no longer fit.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from .numbers import parse_number
from . import cadref
from ..model import ModelError
from .tools import TOOLS, Preview, SnapResult, Tool, next_step

XYZ = Tuple[float, float, float]


class RefTool(Tool):
    """Base of the reference tools: which reference, the pinned question, the outline."""

    views = ("plan", "xz", "yz")
    takes_typed_points = True
    target: Optional[str] = None  # the reference worked on (None: chosen by the first click)
    together = False  # several drawings can be worked on at once (Move, Rotate)

    def activate(self, state) -> None:
        self.state = state
        self.ref: Optional[str] = None
        self.others: List[str] = []  # (moved / turned together with self.ref)
        self._confirmed = False
        self._seen = None
        self._generation = getattr(self.doc, "generation", None)
        want = getattr(state, "reference_target", None)
        self._fixed = want in cadref.references_of(self.model)  # (started for one drawing: it stays chosen)
        if self._fixed:
            self.ref = want
            self._focus()
        state.reference_target = None

    # ---- the drawing(s) worked on, drawn in full colour
    @property
    def names(self) -> List[str]:
        return ([self.ref] if self.ref else []) + [n for n in getattr(self, "others", []) if n != self.ref]

    def _focus(self, names=None) -> None:
        st = getattr(self, "state", None)
        if st is None:
            return
        names = self.names if names is None else names
        st.reference_focus = list(names) or None
        redraw = getattr(st, "reference_redraw", None)
        if callable(redraw):
            try:
                redraw()
            except RuntimeError:
                pass

    def _release(self) -> None:
        """Done: the next click chooses again (unless the command was started for one)."""
        if not getattr(self, "_fixed", False):
            self.ref, self.others = None, []
            self._confirmed = False
            self._focus([])

    def cancel(self):
        super().cancel()
        self._release()

    # ---- the reference as this command last left it
    def _stamp(self):
        ref = cadref.references_of(self.model).get(self.ref) if self.ref else None
        if ref is None:
            return None
        return (tuple(ref.base), tuple(ref.origin), ref.rotation, ref.scale, ref.unit, ref.view, ref.level,
                getattr(ref, "page", 1))

    def _mark(self) -> None:
        self._seen = self._stamp()

    def _fresh(self) -> bool:
        """False: the reference was moved / deleted by something else since the last
        click of this command (Undo ...) - the command starts again (said in the status)."""
        if not self.points or self._seen == self._stamp():
            return True
        self.points = []
        self._raw_last = None
        self._confirmed = False
        if self.ref not in cadref.references_of(self.model):
            self.ref = None
        self.state.status.emit(f"{self.title}: the reference was changed meanwhile - start again: {self.step()}")
        return False

    # ---- which reference
    def _shown(self) -> List[str]:
        pl = self.plane
        if pl.kind == "3d" or getattr(self.state, "references_hidden_here", False):
            return []
        return [r.name for r in cadref.shown_in(self.model, pl.kind, pl.value, pl.story)]

    def _choose(self, p: XYZ) -> bool:
        """Make sure ``self.ref`` is a reference of this window; False: not yet (told why)."""
        shown = self._shown()
        if self.ref in shown:
            return True
        if self.ref is not None and self.ref in cadref.references_of(self.model):
            raise ModelError("REFERENCE_NOT_HERE", f"Reference {self.ref} is not shown in this window - click in a "
                                                   "window of its story / elevation")
        if not shown:
            if getattr(self.state, "references_hidden_here", False) and self.plane.kind != "3d":
                raise ModelError("NO_REFERENCE", "The references are hidden in this window - References > Show in "
                                                 "This Window")
            raise ModelError("NO_REFERENCE", "This window shows no reference (References > Import Drawing, or "
                                             "switch to the story / elevation it is on)")
        if len(shown) == 1:
            self.ref = shown[0]
            self._focus()
            return True
        near = self._near(p, shown)
        if len(near) == 1 and not self.together:
            self.ref, self.others = near[0], []
            self._focus()
            return True
        # which one - Move / Rotate always ask when the window shows several (the line clicked
        # may be of another drawing than the one to move): the list, the one clicked first
        # and ready (Enter); else where lines of several meet - or on none
        if self.together:
            picked = self.ask_which(near + [n for n in shown if n not in near], bool(near),
                                    clicked=near[0] if len(near) == 1 else None)
        else:
            picked = self.ask_which(near or shown, bool(near))
        if not picked:
            self.state.status.emit(f"{self.title}: click a line of the drawing to work on (or choose it from the list)")
            self._focus([])
            return False
        self.ref, self.others = picked[0], list(picked[1:])
        self._focus()
        return True

    def _near(self, p: XYZ, shown: List[str]) -> List[str]:
        """The drawings with a line near point ``p``."""
        m = self.model
        tol = float(min(self.tolerance, 1e6))
        out = []
        for n in shown:
            ref = m.references[n]
            dwg, _ = cadref.drawing_of(ref, m, getattr(self.doc, "path", None))
            if dwg is None:
                continue
            sn = cadref.RefSnapper([(cadref.replace(ref, snap=True), dwg)], m.units.length)
            if sn.which(self.plane.to2(p), tol) is not None:
                out.append(n)
        return out

    def ask_which(self, names: List[str], near: bool, clicked: Optional[str] = None) -> Optional[List[str]]:
        """Which drawing(s): a list at the cursor - each drawn in full colour while the
        mouse is on it (``clicked``: the one whose line was clicked, first and ready - Enter);
        Move / Rotate: all of them together too.  None: none chosen."""
        from PySide6 import QtGui, QtWidgets
        m = self.model
        menu = QtWidgets.QMenu()
        head = menu.addAction(f"{self.title}: which drawing?" if clicked or not near else
                              "Lines of several drawings here - which one?")
        head.setEnabled(False)
        menu.addSeparator()
        acts = {}
        first = None
        for n in names:
            r = m.references[n]
            where = ", ".join(r.stories) if (r.view == "plan" and r.stories) else ""
            a = menu.addAction(f"{n}   {r.source_label()}" + (f"   ({where})" if where else "") +
                               ("   - the line clicked" if n == clicked else ""))
            acts[a] = [n]
            if n == clicked:
                first = a
                f = a.font()
                f.setBold(True)
                a.setFont(f)
        if self.together and len(names) > 1:
            menu.addSeparator()
            a = menu.addAction(f"All {len(names)} together")
            acts[a] = list(names)
        menu.hovered.connect(lambda a: a in acts and self._focus(acts[a]))
        if first is not None:
            menu.setActiveAction(first)
            self._focus(acts[first])
        got = menu.exec(QtGui.QCursor.pos(), first)
        return acts.get(got)

    def _unpin(self) -> bool:
        """A pinned reference (one of those worked on): ask once.  True: go on (they are
        unpinned by the command)."""
        refs = cadref.references_of(self.model)
        pinned = [n for n in self.names if n in refs and refs[n].pinned]
        # (Pin is no command of its own any longer, 2026-11-29: a drawing chosen to be moved is
        # moved - the list asks which one first; the question is left for scripts that ask it)
        if not pinned or self._confirmed or not getattr(self, "ask_pinned", False):
            return True
        if self.confirm_unpin(", ".join(pinned)):
            self._confirmed = True
            return True
        self._release()
        return False

    def confirm_unpin(self, name: str) -> bool:
        from PySide6 import QtWidgets
        box = QtWidgets.QMessageBox
        return box.question(None, self.title, f"Reference {name} is pinned in place.\n\nUnpin it and go on?",
                            box.Yes | box.No, box.Yes) == box.Yes

    def _uv(self, p) -> Tuple[float, float]:
        return self.plane.to2(p)

    def _outline(self, shift=(0.0, 0.0), turn: float = 0.0, about=None, factor: float = 1.0):
        """The box of the reference(s) moved / turned / resized, as preview lines."""
        m = self.model
        out = []
        for name in self.names:
            ref = cadref.references_of(m).get(name)
            if ref is None:
                continue
            dwg, _ = cadref.drawing_of(ref, m, getattr(self.doc, "path", None))
            if dwg is None:
                continue
            box = cadref.outline(ref, dwg, m.units.length)
            if box is None:
                continue
            c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            ax, ay = about if about is not None else (0.0, 0.0)
            pts = []
            for u, v in box.tolist():
                du, dv = (u - ax) * factor, (v - ay) * factor
                pts.append(self.plane.to3((ax + c * du - s * dv + shift[0], ay + s * du + c * dv + shift[1])))
            out += [(pts[k], pts[(k + 1) % 4]) for k in range(4)]
        return out

    def _who(self) -> str:
        n = self.names
        return f"Reference {n[0]}" if len(n) <= 1 else f"References {', '.join(n)}"

    def hint(self, state=None) -> str:
        return next_step(self.title, self.step(), "Esc = cancel")

    def step(self) -> str:
        return self.prompt

    def double_click(self, pt) -> bool:
        return False

    def _done(self, text: str) -> bool:
        self.points = []
        self._raw_last = None
        # (where a drawing lies has a history of its own, apart from the model's)
        self.state.status.emit(text + ("  (Ctrl+Z in Adjust Reference undoes it)" if getattr(self.doc, "reference_lock", None)
                                       else "  (References > Undo Drawing Position, Ctrl+Alt+Z, undoes it)"))
        return True

    def _carry(self) -> str:
        """The drawings placed to follow this one (Place by Story: align the first, the others
        go with it) take its place now.  Returns a few words for the status ("" : none)."""
        follow = getattr(self.state, "reference_followers", None) or {}
        names = follow.pop(self.ref, None) if self.ref else None
        if not names:
            return ""
        try:
            done = cadref.copy_placement(self.doc, names, self.ref)
        except ModelError:
            return ""
        return f"; {', '.join(done)} in the same place" if done else ""


class MoveRefTool(RefTool):
    name = "ref_move"
    title = "Move Reference"
    together = True

    def step(self) -> str:
        if not self.points:
            return "click a point of the drawing (the base point)"
        return "click where that point goes (or type a distance / dx,dy + Enter)"

    def click(self, pt, snap: Optional[SnapResult] = None) -> bool:
        p = self._p3(pt)
        if not self._fresh():
            return False
        if not self.points:
            if not self._choose(p) or not self._unpin():
                return False
            self.points = [p]
            self._raw_last = p
            self._mark()
            return False
        a = self.points[0]
        who = self._who()
        cadref.move_reference(self.doc, self.names, self._uv(a), self._uv(p), force=True, pin=True)
        done = self._done(f"{who} moved")
        self._release()
        return done

    def preview(self, cursor) -> Preview:
        pv = Preview(marker=None if cursor is None else self._p3(cursor))
        if cursor is None or not self.points:
            return pv
        a, b = self.points[0], self._p3(cursor)
        (u0, v0), (u1, v1) = self._uv(a), self._uv(b)
        pv.guides = [(a, b)]
        pv.lines = self._outline((u1 - u0, v1 - v0))
        pv.text = f"move {math.hypot(u1 - u0, v1 - v0):.3f}"
        return pv


class AlignRefTool(RefTool):
    name = "ref_align"
    title = "Align Reference"
    SAME = 0.005  # the two distances agree within this (0.5 %): no question about the scale

    def step(self) -> str:
        n = len(self.points)
        if n == 0:
            return "click a point of the drawing (for example a grid crossing of the drawing)"
        if n == 1:
            return "click where that point is in the model (the same grid crossing)"
        if n == 2:
            return "click a second point of the drawing, far from the first  [Enter / right-click = moved only]"
        return "click where the second point is in the model"

    def cancel(self):
        if len(getattr(self, "points", ())) >= 2 and getattr(self, "ref", None) and \
                self._generation == getattr(self.doc, "generation", None) and self._seen == self._stamp():
            self._pin()  # the first pair is done: it is in place
            self._carry()
        super().cancel()

    def finish(self) -> bool:
        if len(self.points) >= 2 and self._fresh():
            self._pin()
            return self._done(f"Reference {self.ref} moved" + self._carry())
        return False

    def _pin(self):
        ref = cadref.references_of(self.model).get(self.ref)
        if ref is not None and not ref.pinned:
            cadref.change_reference(self.doc, self.ref, "Pin Reference", pinned=True)

    def ask_scale(self, drawn: float, real: float) -> Optional[bool]:
        """The two distances differ: True = resize the drawing, False = turn it only,
        None = cancel."""
        from PySide6 import QtWidgets
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, self.title,
                                    f"The two points are {drawn:.4g} apart on the drawing but {real:.4g} apart in the "
                                    f"model ({(real / drawn - 1) * 100:+.2f} %).\n\nThe drawing unit may be wrong, or "
                                    "the drawing is not to scale.")
        yes = box.addButton(f"Resize the drawing (x {real / drawn:.5g})", QtWidgets.QMessageBox.AcceptRole)
        no = box.addButton("Turn only (keep its size)", QtWidgets.QMessageBox.NoRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.exec()
        return True if box.clickedButton() is yes else False if box.clickedButton() is no else None

    def click(self, pt, snap: Optional[SnapResult] = None) -> bool:
        p = self._p3(pt)
        if not self._fresh():
            return False
        n = len(self.points)
        if n == 0:
            if not self._choose(p) or not self._unpin():
                return False
            self.points = [p]
            self._mark()
            return False
        if n == 1:
            cadref.move_reference(self.doc, self.ref, self._uv(self.points[0]), self._uv(p), force=True)
            self.points = [p, p]  # (the drawing's first point is now at p)
            self._mark()
            return False
        if n == 2:
            if math.dist(self._uv(p), self._uv(self.points[1])) <= 1e-9:
                raise ModelError("BAD_VALUE", "The second point is the first point - click another point of the drawing")
            self.points.append(p)
            return False
        q1, p2, q2 = self._uv(self.points[1]), self._uv(self.points[2]), self._uv(p)
        drawn, real = math.dist(q1, p2), math.dist(q1, q2)
        if real <= 1e-9:
            raise ModelError("BAD_VALUE", "The second point is at the first point - click its place in the model")
        scale = False
        if abs(real / drawn - 1.0) > self.SAME:
            answer = self.ask_scale(drawn, real)
            if answer is None:
                self.points = self.points[:3]
                return False
            scale = bool(answer)
        cadref.align_reference(self.doc, self.ref, q1, q1, p2, q2, scale=scale, force=True, pin=True)
        return self._done(f"Reference {self.ref} aligned" + (f", resized x {real / drawn:.5g}" if scale else "") +
                          "" + self._carry())

    def preview(self, cursor) -> Preview:
        pv = Preview(marker=None if cursor is None else self._p3(cursor))
        if cursor is None or not self.points:
            return pv
        c = self._p3(cursor)
        n = len(self.points)
        if n == 1:
            (u0, v0), (u1, v1) = self._uv(self.points[0]), self._uv(c)
            pv.guides = [(self.points[0], c)]
            pv.lines = self._outline((u1 - u0, v1 - v0))
        elif n == 3:
            q1, p2, q2 = self._uv(self.points[1]), self._uv(self.points[2]), self._uv(c)
            pv.guides = [(self.points[1], self.points[2]), (self.points[1], c)]
            if math.dist(q1, q2) > 1e-9 and math.dist(q1, p2) > 1e-9:
                ang = math.degrees(math.atan2(q2[1] - q1[1], q2[0] - q1[0]) - math.atan2(p2[1] - q1[1], p2[0] - q1[0]))
                pv.lines = self._outline(turn=ang, about=q1)
                pv.text = f"turn {((ang + 180) % 360) - 180:.2f}°   drawing {math.dist(q1, p2):.3f} / model {math.dist(q1, q2):.3f}"
        return pv


class RotateRefTool(RefTool):
    name = "ref_rotate"
    title = "Rotate Reference"
    together = True

    @property
    def typed_is_angle(self) -> bool:
        return bool(self.points)

    def step(self) -> str:
        n = len(self.points)
        if n == 0:
            return "click the centre of rotation"
        if n == 1:
            return "click the start direction (or type the angle + Enter)"
        return "click the end direction (or type the angle + Enter)"

    def _angle(self, p) -> float:
        c, q = self._uv(self.points[0]), self._uv(p)
        return math.degrees(math.atan2(q[1] - c[1], q[0] - c[0]))

    # (a point clicked on, not a direction only: the start and end then say a size too)
    POINT_KINDS = ("joint", "end", "midpoint", "grid", "intersection", "center", "point")
    SAME = 0.005  # the two distances agree within this (0.5 %): no question about the size

    def _turn(self, ang: float, factor: Optional[float] = None) -> bool:
        c = self._uv(self.points[0])
        names, who = self.names, self._who()
        cadref.rotate_reference(self.doc, names, c, ang, force=True, pin=True)
        said = f"{who} turned by {((ang + 180) % 360) - 180:.2f}°"
        if factor:
            cadref.scale_reference(self.doc, names, c, factor, force=True, pin=True)
            said += f" and resized x {factor:.5g}"
        done = self._done(said + "" + self._carry())
        self._release()
        return done

    def ask_scale(self, drawn: float, real: float) -> Optional[bool]:
        """The start (on the drawing) and the end (in the model) are not as far from the
        centre: True = resize the drawing too, False = turn only, None = cancel."""
        from PySide6 import QtWidgets
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, self.title,
                                    f"From the centre the start point is {drawn:.4g} away, the end point {real:.4g} "
                                    f"({(real / drawn - 1) * 100:+.2f} %).\n\nThe drawing unit may be wrong, or the "
                                    "drawing is not to scale.")
        yes = box.addButton(f"Turn and resize the drawing (x {real / drawn:.5g})", QtWidgets.QMessageBox.AcceptRole)
        no = box.addButton("Turn only (keep its size)", QtWidgets.QMessageBox.NoRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.exec()
        return True if box.clickedButton() is yes else False if box.clickedButton() is no else None

    def click(self, pt, snap: Optional[SnapResult] = None) -> bool:
        p = self._p3(pt)
        if not self._fresh():
            return False
        if not self.points:
            if not self._choose(p) or not self._unpin():
                return False
            self.points = [p]
            self._mark()
            return False
        if len(self.points) == 1:
            self.points.append(p)
            self._start_kind = getattr(snap, "kind", None)
            return False
        factor = None
        if getattr(self, "_start_kind", None) in self.POINT_KINDS and getattr(snap, "kind", None) in self.POINT_KINDS:
            # (from a point of the drawing to a point of the model, as Align did: is the size right?)
            c = self._uv(self.points[0])
            drawn = math.dist(c, self._uv(self.points[1]))
            real = math.dist(c, self._uv(p))
            if drawn > 1e-9 and real > 1e-9 and abs(real / drawn - 1.0) > self.SAME:
                ans = self.ask_scale(drawn, real)
                if ans is None:
                    self.state.status.emit("Rotate Reference: cancelled - nothing changed")
                    return False
                factor = real / drawn if ans else None
        return self._turn(self._angle(p) - self._angle(self.points[1]), factor)

    def typed(self, text: str, toward=None):
        if not self._fresh() or not self.points:
            raise ValueError("Click the centre of rotation first")
        try:
            angle = parse_number(text.replace("°", "").strip())
        except ValueError:
            raise ValueError("Type the angle in degrees as one number") from None
        self._turn(angle)
        return None

    def preview(self, cursor) -> Preview:
        pv = Preview(marker=None if cursor is None else self._p3(cursor))
        if cursor is None or not self.points:
            return pv
        c = self._p3(cursor)
        pv.guides = [(self.points[0], c)]
        if len(self.points) == 2:
            ang = self._angle(c) - self._angle(self.points[1])
            pv.guides.append((self.points[0], self.points[1]))
            pv.lines = self._outline(turn=ang, about=self._uv(self.points[0]))
            pv.text = f"angle {((ang + 180) % 360) - 180:.2f}°"
        return pv


class ScaleRefTool(RefTool):
    name = "ref_scale"
    title = "Scale Reference"

    def step(self) -> str:
        n = len(self.points)
        if n == 0:
            return "click the first end of a line of the drawing whose real length you know"
        if n == 1:
            return "click the other end of that line"
        L = math.dist(self._uv(self.points[0]), self._uv(self.points[1]))
        return f"that line is {self._shown_length(L)} long now - type its real length + Enter"

    def _shown_length(self, L: float) -> str:
        try:
            from ..display_units import DisplayUnits
            du = DisplayUnits.of(self.model)
            return f"{L * du.factor('coordinates'):.4g} {du.label('coordinates')}"
        except Exception:
            return f"{L:.4g} {self.model.units.length}"

    def click(self, pt, snap: Optional[SnapResult] = None) -> bool:
        p = self._p3(pt)
        if not self._fresh():
            return False
        if not self.points:
            if not self._choose(p) or not self._unpin():
                return False
            self.points = [p]
            self._mark()
            return False
        if len(self.points) == 1:
            if math.dist(self._uv(p), self._uv(self.points[0])) <= 1e-9:
                raise ModelError("BAD_VALUE", "That is the same point - click the other end of the line")
            self.points.append(p)
            return False
        # (a third click resizes nothing: a click meant for the window would give the
        # drawing a chance size; Align (2 Points) fits it to points of the model)
        self.state.status.emit(f"{self.title}: {self.step()}")
        return False

    def _scale(self, real: float) -> bool:
        if len(self.points) < 2:
            raise ValueError("Click the two ends of a line of the drawing first")
        f = cadref.scale_by_length(self.doc, self.ref, self._uv(self.points[0]), self._uv(self.points[1]), real,
                                   force=True, pin=True)
        return self._done(f"Reference {self.ref} resized x {f:.6g}")

    def typed(self, text: str, toward=None):
        if not self._fresh():
            raise ValueError("Click the two ends of a line of the drawing first")
        if len(self.points) < 2:
            return super().typed(text, toward)
        try:
            real = parse_number(text)
        except ValueError:
            raise ValueError("Type the real length of the line as one number") from None
        self._scale(real)
        return None

    def preview(self, cursor) -> Preview:
        pv = Preview(marker=None if cursor is None else self._p3(cursor))
        if cursor is None or not self.points:
            return pv
        c = self._p3(cursor)
        if len(self.points) == 1:
            pv.lines = [(self.points[0], c)]
            pv.text = f"L = {self._shown_length(math.dist(self._uv(self.points[0]), self._uv(c)))}"
        else:
            pv.lines = [(self.points[0], self.points[1])]
            pv.text = "type the real length + Enter"
        return pv


class PutRefTool(AlignRefTool):
    """Import Drawing, placed by points: the point(s) picked on the drawing in the Import
    form are known - the person clicks where they are in the model: the first moves it
    there, the second turns it (and asks about the size when the distances differ)."""

    name = "ref_put"
    title = "Place Reference"

    def activate(self, state) -> None:
        super().activate(state)
        self._preset: List[Tuple[float, float]] = []
        put = getattr(state, "reference_put", None) or {}
        pts = put.pop(self.ref, None) if self.ref else None
        if pts:
            self._preset = [(float(q[0]), float(q[1])) for q in pts][:2]
            self._confirmed = True  # (just imported: no question about the pin)

    def _ensure(self) -> None:
        """The first point picked on the drawing, as it lies now in this window."""
        if not self._preset or len(self.points) > 1:
            return
        ref = cadref.references_of(self.model).get(self.ref)
        if ref is None:
            self._preset = []
            return
        self.points = [self.plane.to3(ref.to_plane(self._preset[0], self.model.units.length))]
        self._mark()

    def step(self) -> str:
        if not self._preset:
            return super().step()
        if len(self.points) <= 1:
            return "click where point 1 of the drawing is in the model"
        return "click where point 2 of the drawing is in the model  [Enter / right-click = moved only]"

    def click(self, pt, snap: Optional[SnapResult] = None) -> bool:
        if not self._preset:
            return super().click(pt, snap)
        if not self._fresh():
            return False
        self._ensure()
        if len(self.points) == 1:
            super().click(pt, snap)  # (moved: the first point is where it was clicked)
            if len(self._preset) < 2:
                self._pin()
                return self._end(self._done(f"Reference {self.ref} placed" + self._carry()))
            ref = cadref.references_of(self.model)[self.ref]
            self.points.append(self.plane.to3(ref.to_plane(self._preset[1], self.model.units.length)))
            return False
        done = super().click(pt, snap)
        if done or not self.points:  # (aligned - or the question about the size said no)
            return self._end(done)
        return done

    def finish(self) -> bool:
        """Enter / right-click after point 1: moved only (pinned) - and the command ends."""
        done = super().finish()
        if getattr(self, "_preset", None) and (done or not self.points):
            return self._end(done)
        return done

    def cancel(self):
        """Esc: the command ends - the drawing stays where it is (after point 1: moved there,
        pinned; before: where it was imported, not pinned - Move / Rotate put it in place)."""
        moved = len(getattr(self, "points", ())) >= 2
        super().cancel()
        if getattr(self, "_preset", None):
            self.state.status.emit(f"Reference {self.ref}: " + ("moved to point 1" if moved else
                                   "left where it is - References > Move / Rotate put it in place"))
            self._end(False)

    def _end(self, result: bool) -> bool:
        """Placed (or Esc): the points picked are used up and the window goes back to Select -
        no further click moves the drawing again."""
        self._preset = []
        self.points = []
        state = self.state

        def back():
            if state.tool is self:
                state.set_tool("select")
        try:
            from PySide6 import QtCore
            QtCore.QTimer.singleShot(0, back)
        except Exception:  # (no Qt: at once)
            back()
        return result

    def preview(self, cursor) -> Preview:
        if self._preset and len(self.points) <= 1:
            try:
                self._ensure()
            except Exception:  # (no plane yet)
                pass
        return super().preview(cursor)


class AdjustRefTool(RefTool):
    """What a click does while Adjust Reference is open: the model is locked (nothing of it
    is selected or changed) - a click on a line of a drawing makes it the one adjusted."""

    name = "ref_adjust"
    title = "Adjust Reference"
    prompt = "click a line of a drawing to adjust it - the model is locked; close Adjust Reference to edit it"
    views = ("plan", "xz", "yz", "3d")
    takes_typed_points = False

    def hint(self, state=None) -> str:
        return next_step(self.title, self.prompt, "arrows / Page Up / Page Down in the panel = move / turn")

    def click(self, pt, snap: Optional[SnapResult] = None) -> bool:
        if self.plane.kind == "3d":
            self.state.status.emit("Adjust Reference: the drawings are adjusted in plan and elevation windows")
            return False
        self.ref = None
        try:
            got = self._choose(pt)
        except ModelError as exc:
            self.state.status.emit(exc.message)
            return False
        chosen = getattr(self.state, "reference_chosen", None)
        if got and self.ref and callable(chosen):
            chosen(self.ref)
        return False

    def finish(self) -> bool:
        return False

    def cancel(self) -> None:
        self.points = []


TOOLS.update({"ref_move": MoveRefTool, "ref_align": AlignRefTool, "ref_rotate": RotateRefTool,
              "ref_scale": ScaleRefTool, "ref_put": PutRefTool, "ref_adjust": AdjustRefTool})
REF_TOOLS = ("ref_align", "ref_move", "ref_rotate", "ref_scale", "ref_put")
LOCKED_TOOLS = REF_TOOLS + ("ref_adjust",)  # what can run while Adjust Reference locks the model
