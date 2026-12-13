"""Explicit, hash-bound load-pattern inputs for verification only.

A database-table export may omit a whole definition table. A reviewed pair of
exports can supply that table without changing either file. Never infer a
source from the file name. A stale declaration is a verification error.
This module is not part of normal import, editing, or analysis.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import re
import tomllib

from .io.csi_import import CsiImporter
from .io.csi_tables import Table, read_text_tables
from .io.e2k import E2KImporter


def _require(condition, message):
    if not condition:
        raise ValueError("Verification input: " + message)


def _pinned(path, digest):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    _require(sha256(data).hexdigest() == digest, f"SHA-256 mismatch for {path.name}")
    return data


def _single(tables, name):
    table = tables.get(name)
    _require(table and len(table.rows) == 1, f"expected one {name} row")
    return table.rows[0]


def _geometry(model):
    xyz = {k: tuple(v.xyz) for k, v in model.points.items()}
    lines = Counter(tuple(sorted((xyz[f.point_i], xyz[f.point_j]))) for f in model.frames.values())
    shells = Counter(tuple(sorted(xyz[i] for i in a.points)) for a in model.areas.values())
    return Counter(xyz.values()), lines, shells


def _bound_model(path, declaration):
    data = tomllib.loads(declaration.read_text(encoding="utf-8-sig"))
    _require(set(data) == {"load_patterns_from", "tables_sha256", "source_sha256"},
             "incomplete or unsupported input declaration")
    name = data["load_patterns_from"]
    # Keep the source in the verification dataset, outside the tables folder.
    _require(isinstance(name, str) and re.fullmatch(r"[\w .-]+\.e2k", name, re.I),
             "expected an E2K file name without a directory")
    root = path.parent.resolve().parent
    source = root / name
    _require(source.resolve().parent == root and not source.is_symlink(), "invalid source location")
    table_bytes = _pinned(path, data["tables_sha256"])
    src = _pinned(source, data["source_sha256"]).decode("cp1252")
    ts = read_text_tables(table_bytes.decode("utf-8-sig"), source=str(path))
    _require(ts.get("Load Pattern Definitions") is None, "cannot replace existing definitions")
    control = _single(ts, "Program Control")
    identity = _single(ts, "Project Information")
    for field, pattern, expected in (
        ("model", r'PROJECTINFO\s+MODELNAME\s+"([^"]+)"', identity["modelname"]),
        ("version", r'PROGRAM\s+"ETABS"\s+VERSION\s+"([^"]+)"', control["version"]),
        ("units", r'UNITS\s+"(\w+)"\s+"(\w+)"\s+"(\w+)"', control["currunits"].lower()),
    ):
        matches = re.findall(r"^[ \t]*" + pattern, src, flags=re.MULTILINE)
        _require(len(matches) == 1, f"missing or ambiguous {field}")
        value = matches[0] if isinstance(matches[0], str) else "_".join(matches[0]).lower()
        _require(value == expected, f"{field} mismatch")
    _require(control["programname"] == "ETABS", "different source program")

    donor = E2KImporter.parse(src)
    _require(not donor.losses and not donor.model.validate(), "incomplete source model")
    # Limit the operation to explicit single-pattern static cases. In particular,
    # do not fill in a missing SELFWEIGHT using an importer's default.
    tbl = ts.get("Load Case Definitions - Linear Static")
    _require(tbl and tbl.rows, "no static case references")
    references = {}
    for row in tbl.rows:
        case = row["name"]
        _require(row["loadtype"] == "Load" and case not in references, "ambiguous static load")
        pattern, scale = row["loadname"], float(row["loadsf"])
        _require(math.isfinite(scale) and case in donor.model.load_cases
                 and donor.model.load_cases[case].loads == {pattern: scale},
                 f"load or factor mismatch for {case}")
        references[case] = pattern, scale
    case_pairs = re.findall(r'^\s*LOADCASE\s+"([^"]+)"\s+LOADPAT\s+"([^"]+)"\s+SF\s+(\S+)', src, re.M)
    _require(sorted((c, p, float(s)) for c, p, s in case_pairs)
             == sorted((c, p, s) for c, (p, s) in references.items()), "different static cases")
    defs = re.findall(r'^\s*LOADPATTERN\s+"([^"]+)"\s+TYPE\s+"([^"]+)"\s+SELFWEIGHT\s+(\S+)', src, re.M)
    required = {p for p, _ in references.values()}
    _require(sorted(p for p, _, _ in defs) == sorted(required)
             and set(donor.model.load_patterns) == required, "incomplete or duplicate patterns")
    rows = []
    for key, kind, multiplier in defs:
        value = float(multiplier)
        pat = donor.model.load_patterns[key]
        _require(math.isfinite(value) and pat.type == kind and pat.self_weight_multiplier == value,
                 f"invalid definition for {key}")
        rows.append(dict(name=key, type=kind, selfwtmult=multiplier))
    ts.add(Table("Load Pattern Definitions", fields=["Name", "Type", "SelfWtMult"], rows=rows))
    result = CsiImporter.from_tables(ts)
    m = result.model
    _require(not result.losses and not m.validate(), "still incomplete after supplying definitions")
    _require(m.units == donor.model.units and _geometry(m) == _geometry(donor.model), "geometry or unit mismatch")
    _require(set(m.load_patterns) == required, "pattern set changed")
    for key, kind, multiplier in defs:
        pat = m.load_patterns[key]
        _require(pat.type == kind and pat.self_weight_multiplier == float(multiplier), f"bad pattern {key}")
    for case, (pattern, scale) in references.items():
        _require(m.load_cases[case].loads == {pattern: scale}, f"bad case {case}")
    return m, f"Load Pattern Definitions from {name} ({len(defs)} rows, SHA-256 verified for both inputs)"


def bound_input(filename):
    """Return None without an explicit declaration. Any invalid binding stops the check."""
    path = Path(filename)
    if not path.name.lower().endswith(".tables.txt"):
        return None
    declaration = path.with_name(path.name + ".inputs.toml")
    if not declaration.exists():
        return None
    try:
        return _bound_model(path, declaration)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Verification input {path.name}: {exc}") from exc
