"""What an exported table or file needs to be traced back (P-N, 2026-12-12): the build of the
program that wrote it, the model and its file, the units, the sign convention, the precision
of the numbers, where the results come from and their warnings.

* :func:`build_id` - the version and a hash of the program's own source files: two
  installations that show the same build run the same code.
* :func:`provenance` - the block written with an export: a key "provenance" of a JSON file,
  a sheet "About" of an Excel file, a file ``<name>.meta.json`` beside a CSV file (the CSV
  itself stays a plain table that any program reads).
"""
from __future__ import annotations

from contextlib import contextmanager
import datetime
import shutil
import tempfile
import hashlib
import json
import os
from typing import Iterable, List, Optional

from . import __version__

PROGRAM = "Structural Studio"
SIGNS = ("Global axes X, Y, Z (Z up). Displacements and forces: positive along the axes; rotations and "
         "moments: right-hand rule. Reactions: the force of the support on the structure. Base reactions: "
         "about the global origin. Frame forces: the member's local axes 1-2-3, axial force P positive in tension.")
PRECISION = "Numbers are written in full double precision, not rounded (a column's unit is in its name)."
VALUES = {"0": "a value of zero", "(blank)": "the row has no such value",
          "n/a": "a number that could not be evaluated"}
NOT_EVALUATED = "n/a"

_BUILD: List[Optional[dict]] = [None]


def build_id() -> dict:
    """{"program", "version", "build": the first 12 hex digits of a SHA-256 over the names and
    contents of the program's .py files (sorted), "files": how many, "tag": the launcher's tag
    (STRUCTSTUDIO_BUILD_TAG) or ""}.  Worked out once."""
    if _BUILD[0] is None:
        root = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha256()
        count = 0
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(files):
                if not name.endswith(".py"):
                    continue
                path = os.path.join(folder, name)
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                try:
                    with open(path, "rb") as fh:
                        data = fh.read()
                except OSError:
                    continue
                h.update(rel.encode("utf-8"))
                h.update(b"\0")
                h.update(data.replace(b"\r\n", b"\n"))  # (the same build whatever the line ends)
                h.update(b"\0")
                count += 1
        _BUILD[0] = {"program": PROGRAM, "version": __version__, "build": h.hexdigest()[:12], "files": count}
    return dict(_BUILD[0], tag=os.environ.get("STRUCTSTUDIO_BUILD_TAG", "").strip())


def build_text() -> str:
    """"0.1.0 build 1a2b3c4d5e6f" (and the launcher's tag): one line for About, a title, a log."""
    b = build_id()
    return f"{b['version']} build {b['build']}" + (f" [{b['tag']}]" if b["tag"] else "")


def model_hash(model) -> str:
    """SHA-256 (hex) of the model as it would be saved - the same model, the same hash."""
    return hashlib.sha256(model.to_json().encode("utf-8")).hexdigest()


def provenance(model, results=None, *, path: Optional[str] = None, table: str = "", case: str = "",
               status: str = "", columns: Optional[Iterable[str]] = None, hide_customer: bool = False,
               now: Optional[datetime.datetime] = None) -> dict:
    """The block that goes with an export.  ``path``: the project's file ("" / None: never
    saved); ``status``: what the results are of (Document.results_status: "current" ...);
    ``hide_customer``: for a file sent to support - the project's name, its file's name and
    place and the project information are left out (the model's hash stays: it tells two
    exports of one model, not whose it is)."""
    now = now or datetime.datetime.now().astimezone()
    b = build_id()
    out = {"program": b["program"], "version": b["version"], "build": b["build"], "build_tag": b["tag"],
           "exported": now.isoformat(timespec="seconds")}
    m = {"sha256": model_hash(model)}
    if not hide_customer:
        m["name"] = getattr(model.info, "name", "") or ""
        m["file"] = os.path.basename(path) if path else ""
        m["folder"] = os.path.dirname(os.path.abspath(path)) if path else ""
    else:
        m["customer_data"] = "hidden"
    out["model"] = m
    u = model.units
    out["units"] = {"force": u.force, "length": u.length, "temperature": u.temperature}
    if columns is not None:
        out["columns"] = list(columns)
    if table:
        out["table"] = table
    if case:
        out["case"] = case
        combos = getattr(model, "load_combinations", {})
        out["case_kind"] = "combination" if case in combos else "load case"
    out["signs"] = SIGNS
    out["precision"] = PRECISION
    out["values"] = dict(VALUES)
    if results is not None:
        src = {"status": status or "current", "cases": list(getattr(results, "case_names", []) or [])}
        warn = []
        for i in getattr(results, "issues", []) or []:
            try:
                warn.append(i.text())
            except Exception:
                warn.append(str(i))
        cases = getattr(results, "cases", {})
        selected = set(cases)
        if case:
            selected = set()
            todo, visited = [case], set()
            while todo:
                name = todo.pop()
                if name in visited:
                    continue
                visited.add(name)
                if name in cases:
                    selected.add(name)
                elif name in combos:
                    todo.extend(term.name for term in combos[name].items)
        for name, item in cases.items():
            if name in selected:
                warn.extend(f"{name}: {w}" for w in (getattr(item, "warnings", None) or []))
        src["warnings"] = warn
        # (24 Dec 2026, Codex P2-02: results of a part of a case, told by themselves)
        part = {}
        for name in ([case] if case else list(cases)):
            part.update(results.partial(name) if hasattr(results, "partial") else {})
        if part:
            src["partial"] = part
        out["results"] = src
    elif status:
        out["results"] = {"status": status}
    return out


def provenance_rows(info: dict, prefix: str = "") -> List[tuple]:
    """``info`` as (key, value) rows - a sheet of a workbook."""
    rows = []
    for k, v in info.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            rows += provenance_rows(v, key + ".")
        elif isinstance(v, (list, tuple)):
            rows.append((key, "; ".join(str(x) for x in v)))
        else:
            rows.append((key, "" if v is None else v))
    return rows


def sidecar_path(path: str) -> str:
    return os.fspath(path) + ".meta.json"


def write_sidecar(path: str, info: dict) -> str:
    """``info`` beside the export ``path`` as ``<path>.meta.json``, with the SHA-256 of the
    export itself (the two files belong together, and it can be checked that they still do)."""
    out = dict(info)
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    out["file"] = {"name": os.path.basename(path), "sha256": digest.hexdigest()}
    side = sidecar_path(path)
    with open(side, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    return side


@contextmanager
def _csv_publish_lock(path):
    """Serialize the two final renames (including rollback) across processes.
    Unlike model saves we cannot proceed unlocked or reclaim a lock by age.
    A lock surviving a crash needs inspection before manual removal.
    """
    import errno
    import time
    import uuid

    from .model.model import LOCK_WAIT

    lock = path + ".publish.lock"
    owner = f"{os.getpid()} {uuid.uuid4().hex}".encode("ascii")
    end = time.monotonic() + LOCK_WAIT
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if time.monotonic() >= end:
                raise OSError(errno.EBUSY, "CSV publication is locked. Check for another export "
                              "before inspecting a leftover lock", lock) from None
            time.sleep(0.05)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(owner)
        yield
    finally:
        # An administrator may have replaced the lock. Never take ownership
        # of a different publisher's file, including during rollback.
        try:
            with open(lock, "rb") as fh:
                owned = fh.read(len(owner) + 1) == owner
            if owned:
                os.remove(lock)
        except FileNotFoundError:
            pass


@contextmanager
def atomic_export(path, *, csv_metadata=False):
    """Complete and close the export on the destination volume before publishing.

    A CSV and its optional hash sidecar are separate files. Stage both, publish
    the metadata first and restore it if the final data replacement is denied.
    A machine crash between renames can still be detected by the file hash.
    """
    path = os.path.abspath(path)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path), prefix=".export-") as folder:
        temp = os.path.join(folder, os.path.basename(path))
        yield temp
        if not csv_metadata:
            os.replace(temp, path)
            return
        with _csv_publish_lock(path):
            side, pending = sidecar_path(path), sidecar_path(temp)
            prior = temp + ".previous-metadata"
            existing = os.path.isfile(side)
            if existing:
                shutil.copy2(side, prior)
            if os.path.isfile(pending):
                os.replace(pending, side)
            elif existing:
                os.remove(side)
            try:
                os.replace(temp, path)
            except OSError:
                if existing:
                    os.replace(prior, side)
                elif os.path.exists(side):
                    os.remove(side)
                raise
