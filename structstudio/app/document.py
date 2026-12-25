"""Document: the model being edited, its file, undo/redo and results."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import pickle
import sys
import weakref
from typing import Callable, Dict, List, Optional, Tuple

from ..model import Model
from ..model.model import nonfinite_points
from ..model.base import ModelError
from ..results import Results


def _stamp(path: str, *, required: bool = False) -> Optional[tuple]:
    """Check content too: synchronisation can preserve both mtime and size."""
    try:
        with open(path, "rb") as fh:
            st = os.fstat(fh.fileno())
            digest = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        if required:
            raise
        return None
    return (os.path.normcase(os.path.abspath(path)), st.st_mtime_ns, st.st_size, digest.digest())



def _touch_later(path: str, before: tuple) -> Optional[tuple]:
    """Give the file a later time than ``before`` has (see Document.save)."""
    for step in (1, 2_000_000_000, 4_000_000_000):  # ns; drives keeping 2 s need the larger ones
        try:
            st = os.stat(path)
            os.utime(path, ns=(st.st_atime_ns, before[1] + step))
        except OSError:
            break
        now = _stamp(path)
        if now != before:
            return now
    return _stamp(path)


def _mark_identities(model, source=None) -> None:
    """Every joint, frame and area has a number of its own (model.base.identity) before the
    model goes into the history: the object an undo / redo brings back is known to be the
    one it was - or, with ``source`` (the same model made again, e.g. display units only),
    takes the number its name has there."""
    from ..model.base import _UIDS
    for table in ("points", "frames", "areas"):
        objs = getattr(model, table, None) or {}
        had = getattr(source, table, None) if source is not None else None
        for name, o in objs.items():
            d = o.__dict__
            if "_uid" in d:
                continue
            was = had.get(name) if had else None
            uid = was.__dict__.get("_uid") if was is not None else None
            d["_uid"] = uid if uid is not None else next(_UIDS)


def _copy_ref(r):
    import copy
    return copy.deepcopy(r)


def _deleted(owner) -> bool:
    """A window that Qt has deleted (closed) while something still holds its Python side."""
    shiboken = sys.modules.get("shiboken6")
    return shiboken is not None and isinstance(owner, shiboken.Object) and not shiboken.isValid(owner)


class Document:
    MAX_UNDO = 100

    def __init__(self, model: Optional[Model] = None):
        self.model: Model = model or Model("Untitled", "kN m")
        self.path: Optional[str] = None
        self.dirty = False
        self.results_lost = False
        self.results = None
        self._undo: List[str] = []
        # what each undo step was (Undo Move): the command running (set by the menus) or
        # the drawing / editing tool (``name_hint``); id of a snapshot -> its name
        self.command_name: Optional[str] = None
        self.name_hint: Optional[Callable[[], Optional[str]]] = None
        self._names: Dict[int, str] = {}
        # which state of the model is on screen, and which one is in the file: Undo / Redo
        # back to the saved state clear the star (id of a snapshot -> its state)
        self._state = 0
        self._state_count = 0
        self._saved_state: Optional[int] = 0
        self._state_before = 0
        self._states: Dict[int, int] = {}
        self._redo: List[str] = []
        self._listeners: List[Callable[[str], None]] = []
        self._keepers: List[Callable[[], Callable[[], None]]] = []  # (keep_with)
        # ETABS: after an analysis the model is locked (the results belong to it); an edit asks
        # to unlock, which deletes the results.  While the analysis runs nothing can be edited.
        self.locked = False
        self.busy = False
        self.ask_unlock: Optional[Callable[[], bool]] = None  # the window's "unlock?" question
        # revision: +1 on every change of the model object or its content (edit, undo / redo,
        # units, new / open / import) - caches key on it, never on the undo stack length.
        # generation: +1 when another document replaces this one (new / open / import):
        # anything pending from the old one (a half-drawn line, picks) must be dropped.
        self.revision = 0
        self.generation = 0
        self._file_stamp: Optional[tuple] = None  # the model file as this document last read / wrote it
        self.suggested_path: Optional[str] = None
        self._blob_hold: Dict[str, object] = {}  # the embedded copies the undo history refers to
        self.notes: List[Tuple[str, str]] = []  # (level, text) said by the last command
        self.springs_moved: List[dict] = []  # (what became of the spring values the file's objects held themselves)
        self._moved_in = None  # (the model that list is of)
        # duplicate / overlapping members made by the last command (drawing, copy, move,
        # mirror ...): the window warns and offers to undo it
        self.check_duplicates = True
        self.duplicates: list = []
        # Edit > Move Objects with Grid Lines (off: moving a grid line moves only the line -
        # on screen in Grid Mode or a new ordinate in the grid form)
        self.glue_grids = False
        self.stories_carry = True  # X-Y-Story: objects move with their stories
        self.active_tower = None  # several towers: the tower of the active window (new objects go there)
        self._geometry_before = None
        # where the drawings of the references lie (move / turn / resize / align): kept apart
        # from the model's snapshots (a move keeps the model, its lock and its results) - but
        # undone / redone with them in the order of the work (see edit_placement, undo)
        self._place_undo: List[tuple] = []  # (title, {reference: its placement before})
        self._place_redo: List[tuple] = []
        # one Undo for all (2026-12-02): every step - of the model or of where a drawing lies -
        # gets the number of when it was done; Undo takes back the latest of the two histories,
        # Redo brings back the earliest undone
        self._seq: Dict[int, int] = {}
        self._tick = 0
        # snapshots whose step is a change of units only (undone / redone without unlocking:
        # the structure and the analysis results are the same, in other units)
        self._units_only: Dict[int, bytes] = {}  # id -> the snapshot itself (an id is reused once freed)
        self._place_diff: Dict[int, dict] = {}  # id of a model snapshot -> placements that step changed
        self._place_before: Optional[dict] = None
        self._saved_places: dict = {}
        # Adjust Reference open: the model is locked (only the drawings change) and Undo / Redo
        # take back what was done to the drawings
        self.reference_lock: Optional[str] = None
        self._saved_places = self._placements()

    # ------------------------------------------------------------- placements
    PLACE_FIELDS = ("base", "origin", "rotation", "scale", "unit")

    def _placements(self, model: Optional[Model] = None) -> dict:
        refs = getattr(model if model is not None else self.model, "references", None) or {}
        out = {}
        for n, r in refs.items():
            v = []
            for f in self.PLACE_FIELDS:
                x = getattr(r, f, None)
                v.append(tuple(x) if isinstance(x, (list, tuple)) else x)
            out[n] = tuple(v)
        return out

    def _set_placements(self, model: Model, places: dict, only: Optional[dict] = None) -> None:
        """Put ``places`` ({reference: placement}) on the references of ``model`` that
        exist; ``only``: {reference: fields not to touch} (a step's own changes)."""
        refs = getattr(model, "references", None) or {}
        for n, v in places.items():
            r = refs.get(n)
            if r is None:
                continue
            skip = (only or {}).get(n, ())
            for f, x in zip(self.PLACE_FIELDS, v):
                if f not in skip:
                    setattr(r, f, x)

    def _dirty_now(self) -> bool:
        return self._state != self._saved_state or self._placements() != self._saved_places

    def _check_reference_lock(self):
        if self.reference_lock:
            raise ModelError("ADJUSTING_REFERENCE", "The model is locked while Adjust Reference is open - only the "
                                                    "drawings change; close it to edit the model")

    def edit_placement(self, func: Callable[[Model], None], title: str = "Move Reference") -> bool:
        """Where the drawings of the references lie, changed by ``func``: a step undone by Undo
        in the order it was done (one history with the model's edits) - the model, its lock
        and its analysis results stay as they are.  False: nothing changed."""
        if self.busy:
            raise ModelError("ANALYSIS_RUNNING", "The analysis is running - wait for it to finish or press Cancel")
        before = self._placements()
        keep = self.model.references
        saved = {n: _copy_ref(r) for n, r in keep.items()}
        try:
            func(self.model)
            bad = nonfinite_points(self.model)
            if bad:
                raise ModelError("NONFINITE_COORDINATE", "A coordinate is not a finite number; nothing was changed")
            after = self._placements()
            if set(after) != set(before):
                raise ModelError("BAD_VALUE", "A change of where drawings lie cannot add or delete references")
        except BaseException:
            self.model.references.clear()
            self.model.references.update(saved)
            raise
        changed = {n: before[n] for n in before if after.get(n) != before[n]}
        if not changed:
            return False
        entry = (title, changed)
        self._place_undo.append(entry)
        self._stamp(entry)
        if len(self._place_undo) > 4 * self.MAX_UNDO:
            self._place_undo.pop(0)
        self._place_redo.clear()
        self._redo.clear()  # (one history: a new step ends what could be redone, of both)
        self.dirty = True
        self.revision += 1
        self._emit("references")
        return True

    def _place_step(self, source: list, target: list) -> bool:
        if not source:
            return False
        if self.busy:
            raise ModelError("ANALYSIS_RUNNING", "The analysis is running - wait for it to finish or press Cancel")
        was = source.pop()
        title, places = was
        now = self._placements()
        entry = (title, {n: now[n] for n in places if n in now})
        target.append(entry)
        self._seq[id(entry)] = self._seq.pop(id(was), 0)
        self._set_placements(self.model, places)
        self.dirty = self._dirty_now()
        self.revision += 1
        self._emit("references")
        return True

    def _mark_units_only(self, snap) -> None:
        live = {id(x) for x in self._undo + self._redo}
        self._units_only = {k: v for k, v in self._units_only.items() if k in live and v is not None}
        self._units_only[id(snap)] = snap

    def _scale_place_history(self, r: float) -> None:
        """The drawing moves in the history expressed in new model units (``r``: new
        coordinates = old x r) - the origins; base, angle, scale and unit are the drawing's."""
        if r == 1.0:
            return
        i = self.PLACE_FIELDS.index("origin")
        for _title, places in self._place_undo + self._place_redo:
            for n, v in list(places.items()):
                if v is not None and v[i] is not None:
                    v = list(v)
                    v[i] = tuple(float(c) * r for c in v[i])
                    places[n] = tuple(v)

    def placement_mark(self) -> int:
        """A mark for :meth:`merge_placements_since` (the steps done after it)."""
        return self._tick

    def merge_placements_since(self, mark: int, title: Optional[str] = None) -> bool:
        """The drawing moves done since ``mark`` (one placement of several drawings: the first
        put in place, the others following it) become one Undo step - when nothing else was
        done in between.  True: merged."""
        model_after = self._undo and self._seq.get(id(self._undo[-1]), 0) > mark
        k = 0
        while k < len(self._place_undo) and self._seq.get(id(self._place_undo[-1 - k]), 0) > mark:
            k += 1
        if k < 2 or model_after:
            return False
        steps = self._place_undo[-k:]
        merged: Dict[str, tuple] = {}
        for _t, before in steps:  # (oldest first: the first "before" of a drawing is the one to go back to)
            for n, v in before.items():
                merged.setdefault(n, v)
        entry = (title or steps[0][0], merged)
        seq = self._seq.get(id(steps[0]), 0)
        for s in steps:
            self._seq.pop(id(s), None)
        del self._place_undo[-k:]
        self._place_undo.append(entry)
        self._seq[id(entry)] = seq
        self._emit("references")
        return True

    def _stamp(self, entry) -> None:
        self._tick += 1
        self._seq[id(entry)] = self._tick
        if len(self._seq) > 8 * self.MAX_UNDO + 100:
            live = {id(x) for x in self._undo + self._redo + self._place_undo + self._place_redo}
            self._seq = {k: v for k, v in self._seq.items() if k in live}

    def _note_home(self, snap) -> None:
        """Where the model file was when this step of the history was written: its linked
        drawings are named from there (see _rebase_references)."""
        homes = self.__dict__.setdefault("_snap_home", {})
        if len(homes) > 4 * self.MAX_UNDO + 50:
            live = {id(x) for x in self._undo} | {id(x) for x in self._redo}
            for k in [k for k in homes if k not in live]:
                del homes[k]
        homes[id(snap)] = self.path

    def _rebase_references(self, model: Model, snap) -> None:
        """A model brought back by undo / redo names its linked drawings from where the model
        file was when the step was written.  The file is elsewhere now (Save As to another
        folder): the links are put from there, to the SAME files - a drawing of the same name
        beside the new model file is another drawing (CW04, 2026-12-12: undo of a joint turned
        the 4 m plan into the other project's 14 m one, and Save kept it)."""
        refs = getattr(model, "references", None)
        home = self.__dict__.get("_snap_home", {}).get(id(snap), self.path)
        if not refs or not home or not self.path:
            return
        if os.path.normcase(os.path.abspath(home)) == os.path.normcase(os.path.abspath(self.path)):
            return
        from .cadref import update_rel_paths
        update_rel_paths(model, self.path, home)

    def _latest_is_placement(self, redo: bool = False) -> bool:
        """Undo (redo False): is the step to take back now a drawing's (not the model's)?
        Redo: is the step to bring back a drawing's?"""
        model, place = (self._redo, self._place_redo) if redo else (self._undo, self._place_undo)
        if not place:
            return False
        if not model:
            return True
        a, b = self._seq.get(id(model[-1]), 0), self._seq.get(id(place[-1]), 0)
        return b < a if redo else b > a

    def undo_placement(self) -> bool:
        """Take back the last move / turn / resize / pin of a drawing."""
        return self._place_step(self._place_undo, self._place_redo)

    def redo_placement(self) -> bool:
        return self._place_step(self._place_redo, self._place_undo)

    @property
    def can_undo_placement(self) -> bool:
        return bool(self._place_undo)

    @property
    def can_redo_placement(self) -> bool:
        return bool(self._place_redo)

    def placement_undo_name(self) -> Optional[str]:
        return self._place_undo[-1][0] if self._place_undo else None

    def placement_redo_name(self) -> Optional[str]:
        return self._place_redo[-1][0] if self._place_redo else None

    # snapshots for undo / redo: a pickle of the model is ~10x faster to make than
    # its JSON (the snapshot is taken before every edit) and gives the same model back
    def _snapshot(self, model: Model) -> bytes:
        # (an embedded drawing goes into the snapshot by its key: the copy itself is held here for
        # as long as this document's undo history may bring it back - see Blob)
        att = getattr(model, "attachments", None)
        if att:
            self._blob_hold.update(att)
        _mark_identities(model)
        return pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def _restore(snap) -> Model:
        if isinstance(snap, (bytes, bytearray)):
            return pickle.loads(snap)
        return Model.from_json(snap)  # older snapshots (JSON text)

    # ------------------------------------------------------------- events
    def on_change(self, callback: Callable[[str], None], weak: bool = False):
        """``callback(what)`` at every change.  ``weak``: a method of a window that comes and goes - it does not
        keep the window (22 Dec 2026: each one opened stayed in memory, with its picture, as long as the program)."""
        if weak:
            ref = weakref.WeakMethod(callback)

            def call(what):
                cb = ref()
                if cb is None or _deleted(cb.__self__):
                    if call in self._listeners:
                        self._listeners.remove(call)
                else:
                    cb(what)
            self._listeners.append(call)
            return
        self._listeners.append(callback)

    def keep_with(self, keeper: Callable[[], Callable[[], None]]) -> None:
        """``keeper()`` is called before another model takes this one's place and returns what puts back all its owner shows, for
        when that fails (see :meth:`_taking_over`)."""
        self._keepers.append(keeper)

    @contextlib.contextmanager
    def _taking_over(self):
        """(25 Dec 2026, Codex P0-02) Another model takes this one's place: wholly or not at all.  Whatever fails on the way - a
        value the model window cannot draw, a window's own fault - the document is what it was: model, file, undo and redo, results,
        lock, unsaved or not, selection and what each window shows; and the fault goes on to who opened the file.  (Before, the
        message said the file was not opened, and the file was there, half drawn, to be run and saved.)"""
        same = ("_listeners", "_keepers")
        was = {k: copy.copy(v) if isinstance(v, (list, dict, set)) else v for k, v in self.__dict__.items() if k not in same}
        back = [keep() for keep in self._keepers]
        try:
            yield
        except BaseException as exc:
            now = self.revision, self.generation
            for k in [k for k in self.__dict__ if k not in was and k not in same]:
                del self.__dict__[k]
            self.__dict__.update(was)
            self.revision, self.generation = now[0] + 1, now[1] + 1  # (what was worked out meanwhile is of neither)
            for what in ("model", "results"):
                for cb in list(self._listeners):
                    self._put_back(lambda cb=cb, what=what: cb(what), exc)
            for undo in back:
                self._put_back(undo, exc)
            raise

    @staticmethod
    def _put_back(do: Callable[[], None], exc: BaseException) -> None:
        """One part of going back; a fault in it is told with the first one and does not keep the others from going back."""
        try:
            do()
        except Exception as more:  # noqa: BLE001
            exc.add_note(f"and going back: {type(more).__name__}: {more}")

    def _emit(self, what: str):
        if what in ("model", "units", "replaced"):
            self.revision += 1
        for cb in list(self._listeners):
            cb(what)

    def note(self, text: str, level: str = "info"):
        """A command tells the user something about what it did (shown by the window
        after the edit: ``info`` in the log / status bar, ``warning`` in a message)."""
        self.notes.append((level, text))

    def _replaced(self):
        """Another document took this one's place (new / open / import)."""
        self.generation += 1
        self.results_lost = False  # (another project: it has no results yet, it did not lose any)
        if self._moved_in is not self.model:  # (the list is of the model it was made for)
            self.springs_moved = []
        self.suggested_path = None  # (where Save As starts for a model opened as a copy)
        self._blob_hold = {}  # (the last model's embedded copies: let go - the new one holds its own)
        self._place_undo, self._place_redo, self._place_diff = [], [], {}
        self.reference_lock = None
        try:  # (the drawings read for the last model's references)
            from . import cadref
            cadref.forget()
        except Exception:
            pass
        self._emit("replaced")

    # --------------------------------------------------------------- edits
    def check_editable(self):
        """Raise ModelError when the model cannot be changed now (analysis running, or
        locked after the analysis and the user keeps the lock)."""
        if self.busy:
            raise ModelError("ANALYSIS_RUNNING", "The analysis is running - wait for it to finish or press Cancel")
        if self.locked:
            if self.ask_unlock is not None and self.ask_unlock():
                self.unlock()
                return
            raise ModelError("MODEL_LOCKED", "The model is locked after the analysis: Analyze > Unlock Model "
                                             "(the analysis results are deleted) to change it")

    def lock(self):
        if not self.locked:
            self.locked = True
            self._emit("lock")

    def unlock(self):
        """Unlock the model; its analysis results are deleted (they no longer match)."""
        if self.locked or self.results is not None:
            self.locked = False
            self.results = None
            self._emit("lock")
            self._emit("results")

    def begin_edit(self, check: bool = True):
        """Snapshot before a change (call before mutating the model)."""
        if check:
            self.check_editable()
        self.notes = []
        self.duplicates = []
        self._geometry_before = self._geometry() if self.check_duplicates else None
        # the frames load panels and groups name: followed when an edit divides / joins them
        tracked = self.model.tracked_frames()
        self._tracked_before = (tracked, set(self.model.frames)) if tracked else None
        self._place_before = self._placements()
        snap = self._snapshot(self.model)
        self._undo.append(snap)
        self._stamp(snap)
        self._note_home(snap)
        if len(self._undo) > self.MAX_UNDO:
            self._undo.pop(0)
        self._redo.clear()
        self._states[id(snap)] = self._state
        self._state_before = self._state
        self._state_count += 1
        self._state = self._state_count
        name = self.command_name
        if not name and self.name_hint is not None:
            try:
                name = self.name_hint()
            except Exception:  # (a name must never break an edit)
                name = None
        if len(self._names) > 4 * self.MAX_UNDO + 50:  # (every new snapshot is named when made)
            live = {id(x) for x in self._undo} | {id(x) for x in self._redo}
            self._names = {k: v for k, v in self._names.items() if k in live}
        self._names[id(snap)] = name or "Edit"

    def named(self, name: str):
        """``with doc.named("Column Rebar"): doc.edit(...)`` - the undo step of an edit made
        from a form is called by the form's name (Undo Column Rebar) when no command names it
        (such steps were all "Undo Edit" - 13 Dec 2026)."""
        import contextlib

        @contextlib.contextmanager
        def scope():
            prev, hint = self.command_name, self.name_hint
            if not prev:
                self.command_name, self.name_hint = name, None
            try:
                yield
            finally:
                self.command_name, self.name_hint = prev, hint
        return scope()

    def undo_name(self) -> Optional[str]:
        """What Undo takes back (None: nothing)."""
        if self.reference_lock or self._latest_is_placement():
            return self.placement_undo_name()
        return self._names.get(id(self._undo[-1])) if self._undo else None

    def redo_name(self) -> Optional[str]:
        if self.reference_lock or self._latest_is_placement(redo=True):
            return self.placement_redo_name()
        return self._names.get(id(self._redo[-1])) if self._redo else None

    def _geometry(self):
        m = self.model
        P = {n: p.xyz for n, p in m.points.items()}
        frames = {n: (f.point_i, f.point_j, P.get(f.point_i), P.get(f.point_j)) for n, f in m.frames.items()}
        areas = {n: (tuple(a.points), tuple(P.get(q) for q in a.points)) for n, a in m.areas.items()}
        return frames, areas

    def _find_duplicates(self):
        """Duplicate / overlapping members among the frames and shells this edit made
        or moved."""
        before = self._geometry_before
        self._geometry_before = None
        if before is None:
            return
        try:
            from ..model.checks import drawing_issues
            fb, ab = before
            fa, aa = self._geometry()
            frames = [n for n, v in fa.items() if fb.get(n) != v]
            areas = [n for n, v in aa.items() if ab.get(n) != v]
            if frames or areas:
                self.duplicates = drawing_issues(self.model, frames, areas)
        except Exception:  # a check must never break an edit
            self.duplicates = []

    def _note_place_diff(self):
        """The placements the edit just made changed (a model step that also moved a
        drawing - a new reading of its file): that step's own, undone / redone with it."""
        before, self._place_before = self._place_before, None
        if before is None or not self._undo:
            return
        self._place_redo.clear()  # (a step kept: one history - the drawings' undone moves end too)
        after = self._placements()
        diff = {}
        for n in set(before) & set(after):
            fs = [f for f, a, b in zip(self.PLACE_FIELDS, before[n], after[n]) if a != b]
            if fs:
                diff[n] = fs
        if diff:
            self._place_diff[id(self._undo[-1])] = diff
        if len(self._place_diff) > 4 * self.MAX_UNDO + 50:
            live = {id(x) for x in self._undo} | {id(x) for x in self._redo}
            self._place_diff = {k: v for k, v in self._place_diff.items() if k in live}

    def one_step(self):
        """``with doc.one_step(): ...`` - the edits made inside are one undo step (an error
        half way puts the model back as it was before the first of them)."""
        import contextlib

        @contextlib.contextmanager
        def scope():
            undo, redo, n = list(self._undo), list(self._redo), len(self._undo)
            last = self._undo[-1] if self._undo else None
            state = self._state

            def made():
                """Where the snapshots of the edits made here start (the history may have dropped
                its oldest steps meanwhile)."""
                if last is None:
                    return 0
                k = next((i for i in range(len(self._undo) - 1, -1, -1) if self._undo[i] is last), -1)
                return k + 1
            try:
                yield
            except BaseException:
                k = made()
                if k < len(self._undo) and (len(self._undo) != n or last is None or self._undo[-1] is not last):
                    restored = self._restore(self._undo[k])
                    self.model.__dict__.clear()
                    self.model.__dict__.update(restored.__dict__)
                    self._undo, self._redo, self._state = undo, redo, state
                    self._emit("model")
                raise
            k = made()
            del self._undo[k + 1:]
        return scope()

    def end_edit(self, what: str = "model"):
        self._note_place_diff()
        self._find_duplicates()
        tracked, self._tracked_before = getattr(self, "_tracked_before", None), None
        if tracked:  # (before prune_groups: a divided member's pieces join its group)
            try:
                self.model.follow_split_frames(*tracked)
            except Exception:  # (never break an edit - Validate reports a panel's missing frames)
                pass
        self.model.sync_panels()  # area-load panels follow the edited areas
        from ..model.deck import refresh_decks
        refresh_decks(self.model)  # a deck's weight follows its concrete (material edits)
        self.model.prune_groups()  # groups keep no object that is gone
        self.dirty = True
        self.results = None  # model edits invalidate results
        if what not in ("model", "units", "replaced"):
            self.revision += 1  # an edit is an edit whatever the windows are told
        self._emit(what)

    def edit(self, func: Callable[[Model], None], what: str = "model"):
        """One command = one undo step.  If ``func`` fails half way the model is
        put back exactly as it was (no partial edit, no extra undo step)."""
        self._check_reference_lock()
        undo, redo = list(self._undo), list(self._redo)  # full history (begin_edit may drop the oldest)
        # a locked model (analysis results on screen): the command is worked out first and
        # the "unlock? the results are deleted" question comes only when it changes something
        # (OK in a form that was only looked at asked it, and threw the results away)
        locked = self.locked and not self.busy
        self.begin_edit(check=not locked)
        try:
            # several towers: new objects go to the tower of the window drawn in
            self.model.active_tower = getattr(self, "active_tower", None)
            before = {t: set(getattr(self.model, t)) for t in ("points", "frames", "areas")}
            design = self.model.design
            sets_before = None
            if design.beam_reinforcement or design.column_reinforcement:
                from ..model.reinforcement import tagged_state
                sets_before = tagged_state(self.model)
            try:
                func(self.model)
            finally:
                self.model.active_tower = None
            # what the command made gets the next labels (a model that uses labels)
            from .commands import label_new_objects
            label_new_objects(self.model, before)
            if sets_before is not None:  # a rebar set is one place: copies of its frames get copies of it
                from ..model.reinforcement import keep_sets_apart
                made = keep_sets_apart(self.model, sets_before)
                if made:
                    olds = sorted({o for _k, o, _n, _f in made})
                    self.note(f"Rebar sets: {', '.join(olds)} would be at more than one place - each further "
                              f"place got a copy with the same bars ({', '.join(n for _k, _o, n, _f in made)})", "info")
            bad = nonfinite_points(self.model)
            if bad:  # never commit a model with inf / NaN coordinates (refused, never clamped)
                p = self.model.points[bad[0]]
                raise ModelError("NONFINITE_COORDINATE",
                                 f"The command would put point {bad[0]} at ({p.x!r}, {p.y!r}, {p.z!r}) - a coordinate "
                                 f"is not a finite number (or is more than 1e9 m from the origin); nothing was changed")
            if self._unchanged(self._undo[-1], thorough=locked):
                # nothing changed: no undo step, the redo history, the results and the
                # "saved" state stay as they were
                self._undo, self._redo = undo, redo
                self._state = self._state_before
                self._geometry_before = None
                return
            if locked:
                self.check_editable()  # asks; refused: MODEL_LOCKED, the model is put back
        except BaseException:
            self._rollback(undo, redo)
            raise
        self.end_edit(what)

    def _unchanged(self, before, thorough: bool = False) -> bool:
        """The model is as it was at the snapshot ``before``.  The pickles of an untouched
        model are equal byte for byte; ``thorough`` also sees a model whose objects were
        made again with the same values (a form that rebuilds what it shows)."""
        if not isinstance(before, (bytes, bytearray)):
            return False
        try:
            if self._snapshot(self.model) == bytes(before):
                return True
            return thorough and self._restore(before).to_dict() == self.model.to_dict()
        except Exception:  # (a check must never break an edit)
            return False

    def _rollback(self, undo: List[str], redo: List[str]):
        """Put the model back as it was before a failed command, with the undo / redo
        history exactly as it was (also when the history was full and begin_edit had
        dropped its oldest step - audit G05)."""
        # put back INTO the same model object: whatever holds it (the analysis results of a
        # locked model, a form that is still open) sees the model as it was, not the
        # half-changed one
        restored = self._restore(self._undo[-1])
        self.model.__dict__.clear()
        self.model.__dict__.update(restored.__dict__)
        self._undo, self._redo = undo, redo
        self._state = self._state_before

    def edit_design(self, func: Callable[[Model], None], what: str = "design"):
        """A change of design data only (design preferences, Cd / Ie of the load cases,
        slab design data): undoable, but the model stays locked and the analysis results
        are kept - they do not depend on it (as ETABS keeps them for design overwrites)."""
        if what != "references":
            self._check_reference_lock()
        if self.busy:
            raise ModelError("ANALYSIS_RUNNING", "The analysis is running - wait for it to finish or press Cancel")
        res = self.results
        undo, redo = list(self._undo), list(self._redo)  # full history (begin_edit may drop the oldest)
        self.begin_edit(check=False)
        try:
            func(self.model)
            bad = nonfinite_points(self.model)
            if bad:
                raise ModelError("NONFINITE_COORDINATE", "A coordinate is not a finite number; nothing was changed")
            if self._unchanged(self._undo[-1], thorough=True):
                self._undo, self._redo = undo, redo  # nothing changed: no undo step
                self._state = self._state_before
                self._geometry_before = None
                return
        except BaseException:
            self._rollback(undo, redo)
            raise
        self._geometry_before = None
        self._note_place_diff()
        self.dirty = True
        self.results = res
        self._emit(what)

    # what the analysis does not depend on: design preferences, design strips, the
    # project information, the groups - undoing / redoing a change of these keeps the results
    DESIGN_KEYS = ("design", "design_strips", "info", "label_rules", "references", "attachments", "groups")

    def _analysis_part(self, model) -> dict:
        """The model as the analysis sees it: no design data (the bars of the members
        among it), and no labels of joints / frames / shells (display names)."""
        d = {k: v for k, v in model.to_dict().items() if k not in self.DESIGN_KEYS}
        for table in ("points", "frames", "areas", "panel_loads"):
            d[table] = {n: {f: v for f, v in o.items() if f not in ("label", "reinforcement", "rebar", "group")}
                        if isinstance(o, dict) else o
                        for n, o in (d.get(table) or {}).items()}
        return d

    def _design_only(self, other) -> bool:
        """``other`` (a model) differs from the current model in design data only."""
        if self.results is None and not self.locked:
            return False
        try:
            return self._analysis_part(other) == self._analysis_part(self.model)
        except Exception:  # (a check must never break undo)
            return False

    def replace_model(self, model: Model, what: str = "model"):
        """Swap in a new model (e.g. converted units) as one undoable edit."""
        self._check_reference_lock()
        self.begin_edit()
        self.model = model
        self.end_edit(what)

    def change_units(self, units, display: Optional[dict] = None) -> None:
        """Express the model in other units (Options > Display Units, the units
        button): every value is converted, nothing in the structure changes, the
        analysis results are kept (shown in the new units).  Undoable.  Emits
        "units" (windows rescale their views) and then "model"."""
        from ..units import UnitSystem
        units = units if isinstance(units, UnitSystem) else UnitSystem.parse(units)
        if units == self.model.units and (display is None or dict(display) == self.model.display_units):
            return
        old = self.model.units
        new = self.model.convert_units(units) if units != old else Model.from_dict(self.model.to_dict())
        _mark_identities(new, self.model)  # (the same objects, shown in other units)
        if display is not None:  # what each kind of value is shown in (display only)
            from ..display_units import force_label
            new.display_units = {k: force_label(v) for k, v in dict(display).items() if v}
        res = self.results
        if self.busy:
            raise ModelError("ANALYSIS_RUNNING", "The analysis is running - wait for it to finish or press Cancel")
        self._check_reference_lock()
        self.begin_edit(check=False)  # units: the same structure (the results are kept, converted)
        self._mark_units_only(self._undo[-1])
        self.model = new
        # (where the drawings lie, in the new units: the step's own; their earlier moves - in
        # the history - put in the new units too, not thrown away)
        self._note_place_diff()
        self._scale_place_history(old.factor("length") / units.factor("length"))
        self.model.sync_panels()
        self.dirty = True
        self.results = res.in_units(new) if res is not None else None
        self.units_ratio = old.factor("length") / units.factor("length")  # new coordinates = old x this
        self.units_change = (old, units)
        self._emit("units")
        self._emit("model")

    def undo(self) -> bool:
        """Take back the last step - a model edit or a move / turn / resize of a drawing,
        whichever was done last (one history, 2026-12-02)."""
        if self.reference_lock or self._latest_is_placement():  # (Adjust Reference open: the drawings only)
            return self.undo_placement()
        if not self._undo:
            return False
        return self._step(self._undo, self._redo)

    def redo(self) -> bool:
        if self.reference_lock or self._latest_is_placement(redo=True):
            return self.redo_placement()
        if not self._redo:
            return False
        return self._step(self._redo, self._undo)

    def _step(self, source: list, target: list) -> bool:
        """Undo (source = the undo stack) or redo: a step that changed design data only
        (design strips, design preferences) keeps the analysis results and the lock."""
        if self.busy:
            raise ModelError("ANALYSIS_RUNNING", "The analysis is running - wait for it to finish or press Cancel")
        other = self._restore(source[-1])
        self._rebase_references(other, source[-1])
        # the drawings stay where they are now (the moves after this step are undone already -
        # one history), but for what this step itself changed of them
        own = self._place_diff.get(id(source[-1]), {})
        units_only = self._units_only.get(id(source[-1])) is source[-1]
        if other.units == self.model.units:
            self._set_placements(other, self._placements(), own)
        else:  # (a change of units undone / redone: the drawings as that model has them, in its
            # units - the moves in the history put in them too)
            self._scale_place_history(self.model.units.factor("length") / other.units.factor("length"))
        # a change of units only: the same structure - no unlock, the results kept (converted);
        # (asked to unlock and the history of the drawings lost when the answer was No)
        keep = units_only or self._design_only(other)
        if not keep:
            self.check_editable()
        res = self.results
        units_before = self.model.units
        snap = self._snapshot(self.model)
        name = self._names.get(id(source[-1]), "Edit")
        target.append(snap)
        self._note_home(snap)
        self._seq[id(snap)] = self._seq.get(id(source[-1]), 0)
        if units_only:
            self._mark_units_only(snap)
        self._names[id(snap)] = name
        if own:
            self._place_diff[id(snap)] = own
        self._states[id(snap)] = self._state
        back = self._states.get(id(source[-1]))
        source.pop()
        self.model = other
        if units_only and res is not None:
            try:
                res = res.in_units(other)
            except Exception:
                res = None
        self.results = res if keep else None
        if keep and res is not None:
            try:
                res.model = other  # (the results read the model they belong to)
            except Exception:
                pass
        if back is None:  # (a step from before the states were kept)
            self._state_count += 1
            back = self._state_count
        self._state = back
        self.dirty = self._dirty_now()  # back at what is in the file: no star
        if units_before != other.units:  # (a change of units undone / redone: the windows rescale too -
            # the 3D Cut, a plane at a typed level: the same place of the structure)
            self.units_ratio = units_before.factor("length") / other.units.factor("length")
            self.units_change = (units_before, other.units)
            self._emit("units")
        self._emit("model")
        return True

    @property
    def can_undo(self) -> bool:
        return bool(self._place_undo) if self.reference_lock else bool(self._undo or self._place_undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._place_redo) if self.reference_lock else bool(self._redo or self._place_redo)

    # ---------------------------------------------------------------- files
    def new(self, units: str = "kN m"):
        model = Model("Untitled", units)
        with self._taking_over():
            self.model = model
            self.locked = False
            self.path = None
            self.dirty = False
            self._mark_saved()
            self.results = None
            self._undo.clear()
            self._redo.clear()
            self._replaced()
            self.project_serial = getattr(self, "project_serial", 0) + 1  # another project: its own problems
            self._emit("model")

    def open(self, path: str, as_copy: bool = False, suggested: Optional[str] = None,
             *, recovery_entry: Optional[dict] = None, gather_springs: bool = False):
        """Open a Structural Studio model, or import an ETABS / SAP2000 / SAFE file
        (text, tables, or native files converted by the installed CSI program).
        ``as_copy``: the file is one of the program's own that is not a project to work in -
        a backup (``.ssj.json.bak``) or a recovery point: its model is opened as a new,
        unsaved one (Save asks for a name, starting at ``suggested``) and the file itself is
        never written (CW03 / P-B, 2026-12-12).
        ``gather_springs`` (the main window): the spring values joints and shells hold themselves
        become spring properties, see :meth:`_springs_to_properties`."""
        if path.lower().endswith(".json") or as_copy:
            # Take the guard before loading. A concurrent save while parsing
            # must not become the baseline for the older model in memory.
            stamp = None
            if recovery_entry is not None:
                from .recovery import recover
                if not as_copy or recovery_entry["path"] != path:
                    raise ValueError("A recovery point must be opened as its own copy")
                model = recover(recovery_entry)
            else:
                if not as_copy:
                    stamp = _stamp(path, required=True)
                model = Model.from_json(path)
            with self._taking_over():
                self._opened(model, path, stamp, as_copy, suggested, recovery_entry, gather_springs)
            return ""
        from ..io.importers import import_model
        res = import_model(path)
        return self.set_imported(res.model, res.report, gather_springs)

    def _opened(self, model: Model, path: str, stamp, as_copy: bool, suggested: Optional[str], recovery_entry: Optional[dict],
                gather_springs: bool) -> None:
        """``model``, read from ``path``, in this document's place."""
        self.model = model
        low = path.lower()
        # The recovery file lives in a separate directory. Resolve drawings
        # beside the project, where the recovered copy is suggested.
        reference_home = path
        if as_copy and not low.endswith(".bak"):
            if recovery_entry is not None:
                reference_home = recovery_entry.get("project") or path
            elif suggested and os.path.isabs(suggested):
                reference_home = suggested
        self.locked = False
        self.path = path
        self._file_stamp = stamp
        self.dirty = False
        self._mark_saved()
        empty = getattr(self.model, "empty_values", None) or []
        if empty:
            self.note(f"Values that were empty (null) in the file were read as not given (a joint without supports: free): "
                      f"{', '.join(empty[:4])}{f' and {len(empty) - 4} more' if len(empty) > 4 else ''}")
        for mname, tie in getattr(self.model, "retired_confinement", None) or []:
            had = ", ".join(f"{t} = {tie[k]:g}" for k, t in (("fyh", "fyh"), ("rho_s", "ρs"), ("ke", "ke"),
                                                            ("eps_su", "εsu")) if k in tie)
            self.note(f"Material {mname}: its confined concrete (Mander) curve is no longer a material curve - "
                      f"confinement belongs to the ties of a section. The material has the unconfined curve now"
                      f"{' (it had: ' + had + ', model units)' if had else ''}. The file changes when it is saved",
                      "warning")
        for text in getattr(self.model, "older_hinges", None) or []:
            self.note(f"Hinges: {text}", "warning")
        gone = getattr(self.model, "dropped_values", None) or []
        if gone:
            self.note("Lengths given by hand that were not numbers were taken out (the code's lengths are "
                      f"used): {'; '.join(gone[:8])}{' ...' if len(gone) > 8 else ''}. The file changes when "
                      "it is saved", "warning")
        mig = getattr(self.model, "migrated_rebar_sections", None) or []
        if mig:
            self.note("Reinforcement: a beam rebar set has the sections 1-5 only now; bars kept by beam size "
                      "or for a cantilever apart were kept by giving them sets of their own - " +
                      "; ".join(f"{o} -> {n} ({why}: {', '.join(f)})" for o, n, f, why in mig) +
                      ". No bars were changed; the file changes when it is saved", "warning")
        split = getattr(self.model, "split_rebar_sets", None) or []
        if split:
            olds = sorted({f"{k.lower()} {o}" for k, o, _n, _f in split})
            self.note(f"Reinforcement: a rebar set is one place now (a run of spans or columns); "
                      f"{', '.join(olds)} were given to several places, so each other place got a copy "
                      f"({', '.join(n for _k, _o, n, _f in split)}), with the old name as their tag (the name in "
                      f"the drawings). The file changes when it is saved", "info")
        if self.model.design.beam_reinforcement or any(
                f.reinforcement for f in self.model.frames.values() if f.type != "Column"):
            from ..model.beam_rebar import convert_beam_sets
            self.note(beam_sets_note(convert_beam_sets(self.model)), "info")
        if self.model.design.column_reinforcement or any(
                f.reinforcement for f in self.model.frames.values() if f.type == "Column"):
            from ..model.column_rebar import convert_column_sets
            self.note(column_sets_note(convert_column_sets(self.model)), "info")
        if gather_springs:
            self._springs_to_properties()
        if getattr(self.model, "references", None):  # linked drawings that are not there
            from . import cadref
            cadref.reload()
            for ref in self.model.references.values():
                if cadref.source_of(ref, self.model, reference_home)[0] == "missing":
                    self.note(f"Reference {ref.name}: the drawing file is not found ({ref.path or ref.rel_path}) "
                              "- References > Manage References > Choose File", "warning")
                other = cadref.other_file(ref, reference_home)
                if other:  # (a copied project: its own drawing is used, not the original's)
                    self.note(f"Reference {ref.name}: the drawing beside the model is used "
                              f"({cadref.linked_path(ref, reference_home)}); the file it was placed from is there too, "
                              f"not used ({other})", "info")
        self.results = None
        self._undo.clear()
        self._redo.clear()
        self._replaced()
        self.project_serial = getattr(self, "project_serial", 0) + 1
        self.suggested_path = None
        if as_copy:
            if getattr(self.model, "references", None):  # (its drawings: the files they are now)
                from .cadref import linked_path, update_rel_paths
                update_rel_paths(self.model, reference_home, reference_home)
                # Until the first Save As there is no project directory.
                # Keep the resolved drawing instead of accidentally rebasing
                # the old relative link onto an unrelated file at Save As.
                for ref in self.model.references.values():
                    resolved = linked_path(ref, reference_home)
                    if resolved is not None:
                        ref.path = os.path.abspath(resolved)
                        ref.rel_path = ""
            self.path = None
            self._file_stamp = None
            self._state_count += 1
            self._state = self._state_count
            self._saved_state = None
            self.dirty = True
            self.suggested_path = suggested
        self._emit("model")

    def _springs_to_properties(self) -> None:
        """Spring values that joints and shells hold themselves -> spring properties (one place for them), said; what
        became of each: ``springs_moved`` (Define > Spring Properties > Moved Values), while this model is open."""
        from ..model.springs import own_values, own_values_to_properties
        m = self.model
        if not any(own_values(k, o) for k, t in (("point", m.points), ("frame", m.frames), ("area", m.areas)) for o in t.values()):
            return
        from ..api import mesh_signature
        checked = m.options.fine_mesh_signature  # (the same springs: a mesh check that stood still stands)
        stood = bool(checked) and checked == mesh_signature(m)
        res = own_values_to_properties(m)
        if stood:
            m.options.fine_mesh_signature = mesh_signature(m)
        self.springs_moved, self._moved_in = res["rows"], m
        for text, level in springs_notes(res):
            self.note(text, level)

    def changed_outside(self) -> None:
        """The model was changed without an undo step (an analysis setting such as Use fine
        mesh): unsaved - and still so after an edit and its undo (the state is a new one)."""
        self._state_count += 1
        self._state = self._state_count
        self.dirty = True

    def set_new(self, model: Model) -> None:
        """A model made by the New Model form: in no file yet, so unsaved when it holds
        anything (Close / New / Open ask before it is thrown away)."""
        with self._taking_over():
            self.model = model
            self.locked = False
            self.path = None
            self.results = None
            self._undo.clear()
            self._redo.clear()
            if model.points or model.frames or model.areas or model.grid_lines:
                self.dirty = True
                self._state_count += 1
                self._state = self._state_count
                self._saved_state = None
            else:
                self.dirty = False
                self._mark_saved()
            self._replaced()
            self.project_serial = getattr(self, "project_serial", 0) + 1  # another project: its own problems
            self._emit("model")

    def set_imported(self, model: Model, report: str = "", gather_springs: bool = False) -> str:
        """Replace the model by an imported one (unsaved, no undo history).  ``gather_springs``: as :meth:`open`."""
        model.convert_area_loads()
        with self._taking_over():
            self.model = model
            if gather_springs:
                self._springs_to_properties()
            self.locked = False
            self.path = None
            self.dirty = True
            self._state_count += 1
            self._state = self._state_count
            self._saved_state = None  # (an imported model is not in any file of ours)
            self.results = None
            self._undo.clear()
            self._redo.clear()
            self._replaced()
            self.project_serial = getattr(self, "project_serial", 0) + 1  # another project: its own problems
            self._emit("model")
        return report

    def file_changed(self, path: Optional[str] = None) -> bool:
        """The model's file was written by someone else (another window, another program, a
        colleague on a shared folder) since this document opened or saved it."""
        path = path or self.path
        if not path or not self._file_stamp or os.path.normcase(os.path.abspath(path)) != self._file_stamp[0]:
            return False
        return _stamp(path) != self._file_stamp

    def save(self, path: Optional[str] = None, force: bool = False):
        """Save the model to ``path`` (else its file).  ModelError FILE_CHANGED when its file
        was written by someone else since it was opened / saved here (unless ``force``):
        their work would be lost.  When the file cannot be written (no such folder, no
        permission, the disk full) OSError - and the document is as it was."""
        path = path or self.path
        if not path:
            raise ValueError("no file name")
        bad = nonfinite_points(self.model)
        if bad:  # a file Open would refuse is not written (the file on disk stays as it was)
            from ..model.model import coordinate_limit
            p = self.model.points[bad[0]]
            raise ModelError("NONFINITE_COORDINATE",
                             f"Not saved: point {bad[0]} is at ({p.x:.6g}, {p.y:.6g}, {p.z:.6g}) {self.model.units.length}, "
                             f"beyond the {coordinate_limit(self.model.units):.3g} {self.model.units.length} the program "
                             f"can open again ({len(bad)} point(s)); {os.path.basename(path)} was not changed", path)
        from ..model.model import save_lock
        refs = getattr(self.model, "references", None)
        kept = {n: (r.path, r.rel_path) for n, r in refs.items()} if refs else {}
        # the check and the replace are one step among the programs that have the file open:
        # two saving at the same moment take turns, and the second is told (CW05)
        with save_lock(path):
            if not force and self.file_changed(path):
                raise ModelError("FILE_CHANGED", f"{os.path.basename(path)} was saved by another window or program "
                                                 "after it was opened here; saving now would overwrite that work",
                                 path)
            before = _stamp(path)
            try:
                if refs:
                    from .cadref import update_rel_paths
                    update_rel_paths(self.model, path, self.path)  # (the linked drawings: also from where the model is)
                self.model.to_json(path)
            except BaseException:
                for n, (pth, rel) in kept.items():  # (not saved: the links are as they were)
                    if n in refs:
                        refs[n].path, refs[n].rel_path = pth, rel
                raise
            stamp = _stamp(path)
            if before is not None and stamp == before:
                # the same size at the same time (a drive that keeps time coarsely): the file
                # must still tell the others that it was written
                stamp = _touch_later(path, before)
        self.path = path
        self.suggested_path = None
        # A sharing violation after replace is not a new, unguarded project.
        # An unverifiable stamp never matches, so the next save asks first.
        self._file_stamp = stamp or (os.path.normcase(os.path.abspath(path)),)
        self.dirty = False
        self._mark_saved()
        self._emit("file")

    def _mark_saved(self):
        """The model on screen is the one in the file."""
        self._saved_state = self._state
        self._saved_places = self._placements()
        if len(self._states) > 4 * self.MAX_UNDO + 50:
            live = {id(x) for x in self._undo} | {id(x) for x in self._redo}
            self._states = {k: v for k, v in self._states.items() if k in live}

    # ------------------------------------------------------------- results
    # ------------------------------------------------------------------ the state of the results
    @property
    def results(self):
        return self.__dict__.get("_results")

    @results.setter
    def results(self, value):
        had = self.__dict__.get("_results")
        self.__dict__["_results"] = value
        if value is not None:
            self.results_lost = False
        elif had is not None:
            # (results there were, and are no more: the model changed - said until the next
            # analysis or another project, P-D)
            self.results_lost = True

    def results_status(self, case: Optional[str] = None):
        """(code, text) of the results against the model as it is now - shown all the time:
        "current" (they are of this model), "partial" (some cases of the model have none),
        "changed" (the model changed after the analysis: the results were dropped), "none"; "stopped" (a nonlinear case - ``case``,
        the one shown, or a combination with it - did not come to its end), "stopped_other" (not the one shown, another)."""
        res = self.results
        if res is None:
            if getattr(self, "busy", False):
                return "running", "Analysing ..."
            if self.__dict__.get("results_lost"):
                return "changed", "No results - model changed"
            return "none", "No results"
        try:
            have = set(res.case_names)
            want = [n for n in self.model.load_cases]
            missing = [n for n in want if n not in have]
        except Exception:
            missing = []
        if missing:
            return "partial", f"Results: {len(want) - len(missing)} of {len(want)} cases"
        try:  # (24 Dec 2026, Codex P1-02: all the time, whatever is shown)
            from .partial_note import partial_cases, short_words
            short = [short_words(c) for c in partial_cases(res)]
            mine = short if case is None else [short_words(c) for c in partial_cases(res, case)]
        except Exception:
            short = mine = []
        if short:  # (25 Dec 2026, Codex B5: how far and why; the case shown first, another one's not as if it were this one's)
            return ("stopped", f"Incomplete: {', '.join(mine[:2])}{' ...' if len(mine) > 2 else ''}") if mine else (
                "stopped_other", f"Results: current - other case incomplete: {short[0]}{' ...' if len(short) > 1 else ''}")
        return "current", "Results: current"

    def set_results(self, results: Results, lock: bool = True):
        self.results = results
        self._emit("results")
        if lock and results is not None:
            self.lock()

    def analysis_mesh(self):
        """The analysis model (mesh) of the current model: from the results when
        there are any, otherwise built now and kept until the model changes.
        None if the model cannot be meshed yet (incomplete)."""
        if self.results is not None:
            return self.results.am
        key = id(self.model), self.revision
        cache = getattr(self, "_mesh_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        from ..mesh.mesher import build_analysis_model
        try:
            am = build_analysis_model(self.model)
        except Exception:
            am = None
        self._mesh_cache = (key, am)
        return am

    @property
    def title(self) -> str:
        name = self.path.split("/")[-1].split("\\")[-1] if self.path else "Untitled"
        return name + (" *" if self.dirty else "")


def beam_sets_note(res: dict) -> str:
    """The message of :func:`structstudio.model.beam_rebar.convert_beam_sets`."""
    txt = (f"Reinforcement: a beam's bars are a property of the beam now (Beam Rebar), span by span; the beam "
           f"rebar sets {', '.join(res['sets'][:12])}{' ...' if len(res['sets']) > 12 else ''} were given to "
           f"the {res['spans']} span(s) they were on - each span has the set's bars at its supports and midspan, "
           f"its materials, cover, status and tag. No bar was changed")
    if res["left"]:
        txt += (f"; {len(res['left'])} beam(s) in no span (a beam line with no support) keep their set: "
                f"{', '.join(res['left'][:8])}")
    return txt + ". The file changes when it is saved"


def column_sets_note(res: dict) -> str:
    """The message of :func:`structstudio.model.column_rebar.convert_column_sets`."""
    return (f"Reinforcement: a column's bars are a property of the column now (Add/Edit Column Rebar); the column "
            f"rebar sets {', '.join(res['sets'][:12])}{' ...' if len(res['sets']) > 12 else ''} were given to the "
            f"{res['columns']} column(s) they were on - their bars, ties, materials, cover, status and tag. No bar "
            f"was changed. The file changes when it is saved")


def springs_notes(res: dict) -> list:
    """[(message, level)] of :func:`structstudio.model.springs.own_values_to_properties`."""
    out = []
    for kind, word, where in (("point", "joint", "Point Springs"), ("area", "shell", "Area Springs"), ("frame", "frame", "")):
        made, left = res.get(kind) or {}, res["left"][kind]
        if made:
            some = ", ".join(f"{p} ({len(n)} {word}{'s' if len(n) != 1 else ''})" for p, n in list(made.items())[:8])
            out.append((f"Springs: the values given on {word}s are now in Define > Spring Properties > {where}: {some}"
                        f"{' ...' if len(made) > 8 else ''}. The springs are the same. The list: Moved Values... there. The file "
                    "changes when it is saved", "info"))
        if left:
            why = "; ".join(dict.fromkeys(r["why"] for r in res["rows"] if r["kind"] == kind and r["why"]))
            out.append((f"Springs: {len(left)} {word}(s) keep the values given on them ({', '.join(left[:8])}"
                        f"{' ...' if len(left) > 8 else ''}): {why}", "info"))
    return out
