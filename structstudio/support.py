"""Help > Support Bundle (P-N): one file to send when a number has to be traced or a fault
reported - what the build is, what the model is, what the results are of, and the machine it
ran on - with the customer's data left out unless it is asked for.

The bundle is a zip written to the place the user chooses; nothing is sent anywhere.

With ``hide_customer`` (the default): the project information (name, engineer, company, owner
...), the project file's name and folder, the reference drawings and their embedded copies,
data of other programs kept with the file, and the user's own folders in the texts are left
out.  The names of objects, stories, sections and load patterns stay: without them the result
cannot be repeated - the README of the bundle says so.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import sys
import zipfile
from typing import List, Optional, Tuple

HIDDEN = "(hidden)"
KEPT_NOTE = ("Kept: geometry, sections, materials, loads, cases and the names of objects, stories, sections and "
             "load patterns - they are needed to repeat a result.")


def scrub_model(data: dict) -> Tuple[dict, List[str]]:
    """A copy of ``Model.to_dict()`` with the customer's data left out, and what was left out."""
    known = _known_keys()
    out, hidden, other = {}, [], 0
    for key, value in data.items():
        if key == "info":
            filled = sorted(k for k, v in (value or {}).items()
                            if not k.startswith("_") and v not in ("", None, "Untitled"))
            out[key] = {**{k: v for k, v in (value or {}).items() if k.startswith("_")}, "name": HIDDEN}
            if filled:
                hidden.append("project information: " + ", ".join(filled))
        elif key in ("references", "attachments"):
            out[key] = {}
            if value:
                hidden.append(f"{len(value)} {'reference drawing(s)' if key == 'references' else 'embedded file(s)'}")
        elif key not in known:
            other += 1  # (not named: the name of such a block is not the program's own word)
        else:
            out[key] = value
    if other:
        hidden.append(f"data of another program kept with the file: {other} block(s)")
    return out, hidden


def _known_keys() -> set:
    from .model import Model
    return set(Model("x").to_dict())


def scrub_text(text: str, places: List[Tuple[str, str]]) -> str:
    """``text`` with each place (a folder or a file name) replaced by its label - both ways
    of writing the separators, and whatever the letter case (Windows)."""
    import re
    for place, label in places:
        if not place or len(place) < 3:
            continue
        for form in {place, place.replace("\\", "/"), place.replace("/", "\\")}:
            text = re.sub(re.escape(form), lambda _m: label, text, flags=re.IGNORECASE)
    return text


def _places(project_path: Optional[str]) -> List[Tuple[str, str]]:
    places = []
    if project_path:
        folder = os.path.dirname(os.path.abspath(project_path))
        places += [(os.path.abspath(project_path), "<project file>"), (folder, "<project folder>"),
                   (os.path.basename(project_path), "<project file>")]
    home = os.path.expanduser("~")
    if home and home not in ("/", "\\"):
        places.append((home, "<home>"))
    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if len(user) >= 3:
        places.append((user, "<user>"))
    return places


def machine() -> dict:
    return {"system": platform.system(), "release": platform.release(), "version": platform.version(),
            "machine": platform.machine(), "python": sys.version.split()[0]}


def write_bundle(path: str, model, results=None, *, project_path: Optional[str] = None, status: str = "",
                 hide_customer: bool = True, log_path: Optional[str] = None, note: str = "",
                 checks: Optional[list] = None, now: Optional[datetime.datetime] = None) -> dict:
    """Write the bundle to ``path`` (.zip).  Returns {"path", "files", "hidden"}.  ``checks``:
    rows of selfcheck.run_checks() (run here when None); ``note``: what the user wrote."""
    from . import selfcheck
    from .provenance import atomic_export, provenance
    places = _places(project_path) if hide_customer else []
    info = provenance(model, results, path=project_path, status=status, hide_customer=hide_customer, now=now)
    data = model.to_dict()
    hidden: List[str] = []
    if hide_customer:
        # Removing project fields from the model does not remove repetitions
        # in diagnostics, file paths or user notes. Keep the longest match first.
        for key in ("name", "engineer", "owner", "checker", "location", "license_no", "company", "number", "logo"):
            value = getattr(model.info, key, "")
            if isinstance(value, str) and value and value != "Untitled":
                places.append((value, "<project detail>"))
        for ref in model.references.values():
            for value in (ref.path, ref.rel_path, ref.source_label()):
                if value:
                    places.append((value, "<drawing>"))
        places.sort(key=lambda pair: len(pair[0]), reverse=True)
        if "warnings" in info.get("results", {}):
            info["results"]["warnings"] = [scrub_text(warning, places) for warning in info["results"]["warnings"]]
        data, hidden = scrub_model(data)
        hidden += ["the project file's name and folder", "the user's folders in the texts"]
    rows = selfcheck.run_checks() if checks is None else checks
    files = {
        "provenance.json": json.dumps(info, indent=1, ensure_ascii=False),
        "model.ssj.json": json.dumps(data, indent=1, ensure_ascii=False),
        "machine.json": json.dumps(machine(), indent=1),
        "check.txt": scrub_text(selfcheck.as_text(rows), places),
    }
    if note:
        files["note.txt"] = scrub_text(note, places) if hide_customer else note
    if log_path and os.path.isfile(log_path):
        try:
            with open(log_path, encoding="utf-8", errors="replace") as fh:
                tail = fh.readlines()[-400:]
            files["log.txt"] = scrub_text("".join(tail), places)
        except OSError:
            pass
    readme = ["Structural Studio - support bundle", f"Build {info['build']} ({info['version']}), {info['exported']}",
              "", "Files:"] + [f"  {n}" for n in sorted(files)] + [""]
    if hide_customer:
        readme += ["Left out (customer data hidden):"] + [f"  - {h}" for h in hidden] + ["", KEPT_NOTE]
    else:
        readme += ["Customer data is IN this bundle (project information, file names, drawings)."]
    readme += ["", "Nothing was sent anywhere: this file is where its maker saved it."]
    files["README.txt"] = "\n".join(readme) + "\n"
    with atomic_export(path) as tmp:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(files):
                z.writestr(name, files[name])
    return {"path": path, "files": sorted(files), "hidden": hidden}
