"""Auto save and crash recovery (the 60-item list of 2026-12-12, P-B).

While a model has unsaved changes the program writes a *recovery point* of it now and then:
a copy of the model as it is in memory, in the program's own folder - never the project file
and never its ``.bak``.  Each window (document) of each running program has a point of its
own, so two windows, or two programs, never write into each other's.

A point is two files::

    <id>.<n>.ssj.json    the model (written to a temporary file, flushed, then renamed)
    <id>.meta.json       which project, when, what is in it, and the SHA-256 of the model file

The meta file is replaced only after the model file is complete, and the model file of the
point before is removed only after that: a program that dies part way (or a full disk) leaves
the point before as it was.  A point whose model file does not match the SHA-256 of its meta
file is damaged and is said to be - it is not opened as if it were the work.

A point is removed when its model is saved or closed in the ordinary way.  Points whose
program is no longer running are what a crash left: :func:`found` lists them (the time, the
project, a preview) and :func:`recover` reads one - the window opens it as an unsaved copy.
"""
from __future__ import annotations

import datetime
import glob
import hashlib
import json
import os
import re
import socket
import uuid
from typing import List, Optional

from ..model import Model
from ..model.model import _process_alive, write_text_atomic

MINUTES = 5.0  # between recovery points (Options: recovery/minutes; 0 - none)


def recovery_dir(create: bool = True) -> str:
    """The folder of the recovery points (made when it is not there, with ``create``)."""
    folder = os.environ.get("STRUCTSTUDIO_RECOVERY_DIR")
    if not folder:
        base = os.environ.get("LOCALAPPDATA")
        root = os.path.join(base, "StructuralStudio") if base else os.path.join(os.path.expanduser("~"), ".structstudio")
        folder = os.path.join(root, "recovery")
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_INDEX = re.compile(r"([0-9]+-[0-9a-f]{10})\.meta\.json")


def _own_files(folder: str, identifier: str):
    # Never use a wildcard taken from recovery data. A recovery directory may
    # contain unrelated exports and valid points from several sessions.
    if not _INDEX.fullmatch(identifier + ".meta.json"):
        return
    key = re.escape(identifier)
    own = re.compile(rf"(?:{key}\.[0-9]+\.ssj\.json|\.{key}\.(?:[0-9]+\.ssj|meta)\.json\.[0-9]+\.tmp)")
    for f in os.listdir(folder):
        if own.fullmatch(f):
            yield os.path.join(folder, f)


class RecoveryPoint:
    """The recovery point of one document (one window)."""

    def __init__(self, doc, folder: Optional[str] = None):
        self.doc = doc
        self.folder = folder
        self.id = f"{os.getpid()}-{uuid.uuid4().hex[:10]}"
        self._n = 0
        self._written = None  # (the project, the state of the document) the point holds
        self._file: Optional[str] = None
        self.error: Optional[str] = None  # why the last point could not be written

    def _dir(self, create: bool = True) -> str:
        if self.folder:
            if create:
                os.makedirs(self.folder, exist_ok=True)
            return self.folder
        return recovery_dir(create)

    @property
    def meta_file(self) -> str:
        return os.path.join(self._dir(create=False), f"{self.id}.meta.json")

    def _key(self):
        d = self.doc
        return (d.path, getattr(d, "project_serial", 0), getattr(d, "_state", None), getattr(d, "revision", 0))

    def due(self) -> bool:
        """There is unsaved work the point does not hold yet."""
        return bool(self.doc.dirty) and self._written != self._key() and not getattr(self.doc, "busy", False)

    def write(self) -> bool:
        """Write the point of the document as it is now.  False (and ``error``) when it could
        not be written - the point before, if any, is as it was; never raises."""
        doc, m = self.doc, self.doc.model
        key = self._key()
        self._n += 1
        new = None
        try:
            new = os.path.join(self._dir(), f"{self.id}.{self._n}.ssj.json")
            write_text_atomic(new, m.to_json(), backup=False)  # (the text Save would write)
            meta = {
                "id": self.id, "pid": os.getpid(), "host": socket.gethostname(),
                "project": doc.path, "name": m.info.name,
                "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "units": f"{m.units.force} {m.units.length}",
                "counts": {"joints": len(m.points), "frames": len(m.frames), "areas": len(m.areas),
                           "load patterns": len(m.load_patterns)},
                "file": os.path.basename(new), "sha256": _sha(new),
            }
            write_text_atomic(self.meta_file, json.dumps(meta, indent=1), backup=False)
        except Exception as exc:  # (a full disk, no right, a value JSON cannot hold: said, not raised)
            self.error = str(getattr(exc, "strerror", None) or exc)
            try:
                if new is not None:
                    os.remove(new)
            except OSError:
                pass
            return False
        old, self._file = self._file, new
        if old and old != new:
            try:
                os.remove(old)
            except OSError:
                pass
        self._written, self.error = key, None
        return True

    def clear(self) -> None:
        """The work is in its file (saved) or given up knowingly (closed): no point is left."""
        folder = self._dir(create=False)
        if self._n and os.path.isdir(folder):  # (a window that never wrote one has nothing there)
            try:
                os.remove(self.meta_file)
            except FileNotFoundError:
                pass
            except OSError:
                return  # do not invalidate a point whose index is still present
            try:
                for f in _own_files(folder, self.id):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            except OSError:
                pass
        self._written, self._file = None, None


def found(folder: Optional[str] = None) -> List[dict]:
    """The recovery points left by programs that are not running any more, newest first.
    Each: the meta data, ``path`` (the model file) and ``damaged`` (why it cannot be read,
    else "").  Points of programs that still run are theirs and are not listed."""
    folder = folder or recovery_dir(create=False)
    out = []
    for mf in glob.glob(os.path.join(glob.escape(folder), "*.meta.json")):
        match = _INDEX.fullmatch(os.path.basename(mf))
        if not match:
            continue
        identifier = match.group(1)
        try:
            with open(mf, "rb") as fh:
                raw = fh.read()
            meta = json.loads(raw)
            if not isinstance(meta, dict):
                raise ValueError("not a recovery point")
        except (OSError, ValueError):
            continue  # (being written, or not ours)
        pid = meta.get("pid")
        if meta.get("host") == socket.gethostname() and type(pid) is int and 0 < pid <= 0x7fffffff and _process_alive(pid):
            continue
        filename = meta.get("file")
        damaged = ""
        path = ""
        if (meta.get("id") != identifier or not isinstance(filename, str) or
                not re.fullmatch(re.escape(identifier) + r"\.[0-9]+\.ssj\.json", filename) or
                not isinstance(meta.get("counts"), dict) or
                not isinstance(meta.get("project") or "", str)):
            damaged = "invalid recovery index"
        else:
            path = os.path.join(folder, filename)
            try:
                if os.path.islink(path) or _sha(path) != meta.get("sha256"):
                    damaged = "the saved copy is incomplete"
            except OSError:
                damaged = "the saved copy is missing"
        out.append({**meta, "path": path, "meta_path": mf, "damaged": damaged,
                    "index_sha256": hashlib.sha256(raw).hexdigest()})
    out.sort(key=lambda e: str(e.get("time") or ""), reverse=True)
    return out


def preview(entry: dict) -> str:
    """One point in a few words: the project, when, what is in it."""
    c = entry["counts"] if isinstance(entry.get("counts"), dict) else {}
    what = ", ".join(f"{v} {k}" for k, v in c.items() if v)
    proj = entry.get("project") or "not saved yet"
    when = str(entry.get("time") or "").replace("T", " ")[:19]
    bad = f" - {entry['damaged']}" if entry.get("damaged") else ""
    return f"{entry.get('name') or 'Untitled'} ({proj})\n{when}; {what or 'empty'}{bad}"


def _same_index(entry: dict) -> bool:
    try:
        return _sha(entry["meta_path"]) == entry["index_sha256"]
    except (OSError, KeyError):
        return False


def recover(entry: dict) -> Model:
    """The model of a recovery point.  ModelError / OSError when it cannot be read (the
    point stays; nothing else is touched)."""
    from ..model import ModelError
    if entry.get("damaged"):
        raise ModelError("RECOVERY_DAMAGED", f"This recovery point cannot be read: {entry['damaged']}")
    if "index_sha256" in entry and not _same_index(entry):
        raise ModelError("RECOVERY_DAMAGED", "The recovery index changed. Refresh the list before opening it.")
    # The selected point can have changed since the list was built. Parse the
    # exact bytes checked here, even if the file is replaced during recovery.
    with open(entry["path"], "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != entry.get("sha256") or not data.lstrip().startswith(b"{"):
        raise ModelError("RECOVERY_DAMAGED", "This recovery point changed or is incomplete")
    return Model.from_json(data.decode("utf-8"))


def suggested_name(entry: dict) -> str:
    """Where Save As starts for a recovered model: beside the project, a name of its own."""
    proj = entry.get("project")
    if proj:
        folder, base = os.path.split(proj)
        stem = base[:-len(".ssj.json")] if base.lower().endswith(".ssj.json") else os.path.splitext(base)[0]
        return os.path.join(folder, f"{stem}-recovered.ssj.json")
    return "recovered.ssj.json"


def discard(entry: dict) -> bool:
    """Discard only this exact checkpoint. Never trust file names in its payload."""
    folder, name = os.path.split(entry["meta_path"])
    match = _INDEX.fullmatch(name)
    if not match or not _same_index(entry):
        return False
    try:
        os.remove(entry["meta_path"])
        for f in _own_files(folder, match.group(1)):
            try:
                os.remove(f)
            except FileNotFoundError:
                pass
    except OSError:
        return False
    return True
