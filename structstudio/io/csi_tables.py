"""CSI database tables: the common exchange format of SAP2000, ETABS and SAFE.

All three programs can write their model as a set of *database tables* –
named tables of records with named fields.  The same tables come in several
containers, all read here into one :class:`TableSet`:

* **text** – SAP2000 ``.s2k`` / ``.$2k`` (v8 and later), SAFE ``.f2k`` (v12 and
  later), the "Export > Tables to Text" files of ETABS, and the ``*.tables.txt``
  written by ``scripts/Convert-CsiModels.ps1``::

      TABLE:  "JOINT COORDINATES"
         Joint=1   CoordSys=GLOBAL   CoordType=Cartesian   XorR=0   Y=0   Z=0
         Area=1   NumJoints=5   Joint1=1   Joint2=2 _
            Joint3=3   Joint4=4   Joint5=5          (" _" continues a record)

* **Excel** ``.xlsx`` – one sheet per table: row 1 ``TABLE:  name``, row 2 the
  field names, row 3 the units, then the records.
* **Access** ``.mdb`` / ``.accdb`` – one database table per table (read with
  ``pyodbc`` and the Microsoft Access driver, or ``mdbtools`` where installed).

Table and field names differ between programs and versions ("UniqueName" vs
"Unique Name", "LoadCase" vs "LoadPat") so every name is *normalised*
(lower case, alphanumerics only) and the model builder
(:mod:`structstudio.io.csi_import`) looks fields up through alias lists.  When
an installed ETABS / SAFE provides ``Table and Field Keys.xml`` its display
names are mapped to the field keys as well.
"""
from __future__ import annotations

import glob
import math
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

_NORM = re.compile(r"[^a-z0-9]")
# name=value; a name or a value with spaces is quoted ("Subgrade Modulus"="Compression Only":
# SAFE / ETABS display names) - the whole quoted name is the field (CIV-07: not its last word)
_FIELD = re.compile(r'(?:"([^"]*)"|([^\s="]+))=("([^"]*)"?|\S*)')


def norm(text) -> str:
    """Normalised table / field name: lower case, letters and digits only."""
    return _NORM.sub("", str(text).lower())


# ----------------------------------------------------------------------------
# values
# ----------------------------------------------------------------------------
# numbers that could not be read (or are ambiguous): (field, text, reason), collected
# while a model is imported and reported by the importer with the table name
PARSE_PROBLEMS: List[Tuple[str, str, str, str]] = []  # (table, field, text, reason)
# Standalone callers of to_float can still inspect PARSE_PROBLEMS. A model build
# (including a nested or parallel import) owns a separate diagnostic buffer.
_TABLE = ContextVar("csi_table", default="")
_PROBLEMS = ContextVar("csi_parse_problems", default=None)


def parsing_problems():
    problems = _PROBLEMS.get()
    return PARSE_PROBLEMS if problems is None else problems


@contextmanager
def parse_scope():
    table, problems = _TABLE.set(""), _PROBLEMS.set([])
    try:
        yield
    finally:
        _PROBLEMS.reset(problems)
        _TABLE.reset(table)


def reading_table(name: str):
    _TABLE.set(name)


_MINUS = "\u2212\u2012\u2013\u2014\ufe63\uff0d"  # minus sign, dashes used as minus
_SPACES = "\u00a0\u2009\u202f\u2007"  # no-break / thin spaces (digit grouping)


def _number(t: str) -> Tuple[Optional[float], Optional[str]]:
    """(value, None) or (None, reason) for a numeric text: "-1.5", "-1,5" (decimal comma),
    "-1,000.5" / "-1.000,5" / "1 000.5" (grouped thousands), Unicode minus signs.
    A comma alone followed by exactly three digits ("1,000") is ambiguous (thousands or
    decimal comma) and refused."""
    for ch in _MINUS:
        t = t.replace(ch, "-")
    for ch in _SPACES:
        t = t.replace(ch, " ")
    t = t.strip()
    m = re.match(r"^[-+]?[\d.,' ]*\d[\d.,' ]*(?:[eE][-+]?\d+)?", t)
    if not m:
        return None, "not a number"
    body, tail = m.group(0).rstrip(), t[len(m.group(0).rstrip()):]
    if tail:
        return None, "a number with unexpected trailing text or an inline unit"
    sign = ""
    if body[0] in "+-":
        sign, body = body[0], body[1:]
    exp = ""
    me = re.search(r"[eE][-+]?\d+$", body)
    if me:
        exp, body = me.group(0), body[:me.start()]
    if not body or not body[0].isdigit() and body[0] not in ".,":
        return None, "not a number"
    seps = [c for c in body if c in ".,' "]
    if not seps:
        return float(sign + body + exp), None
    marks = [c for c in seps if c in ".,"]
    if len(set(marks)) == 2:  # "1,000.5" / "1.000,5": the last is the decimal mark
        dec = marks[-1]
        grp = "," if dec == "." else "."
        if marks.count(dec) != 1 or body.rfind(dec) < body.rfind(grp):
            return None, "malformed number"
        ip, fp = body.split(dec)
        groups = ip.split(grp)
        if not groups[0] or len(groups[0]) > 3 or any(len(g) != 3 or not g.isdigit() for g in groups[1:]) \
                or not fp.isdigit():
            return None, "digits grouped wrongly"
        return float(sign + "".join(groups) + "." + fp + exp), None
    if any(c in "' " for c in seps):  # "1 000.5", "1'000.5"
        g = "'" if "'" in seps else " "
        dec = marks[0] if marks else None
        if dec and marks.count(dec) > 1:
            return None, "malformed number"
        ip, fp = (body.split(dec) if dec else (body, ""))
        groups = ip.split(g)
        if any(c in ip for c in "' " if c != g) or not groups[0] or len(groups[0]) > 3 \
                or any(len(x) != 3 or not x.isdigit() for x in groups[1:]) or (fp and not fp.isdigit()):
            return None, "digits grouped wrongly"
        return float(sign + "".join(groups) + ("." + fp if fp else "") + exp), None
    mark = marks[0]
    if marks.count(mark) > 1:
        return None, "malformed number"
    ip, fp = body.split(mark)
    if (ip and not ip.isdigit()) or (fp and not fp.isdigit()) or (not ip and not fp):
        return None, "malformed number"
    if mark == "," and len(fp) == 3 and 0 < len(ip) <= 3 and not exp:
        return None, "ambiguous (thousands separator or decimal comma)"
    return float(sign + (ip or "0") + "." + (fp or "0") + exp), None


def to_float(value, default: Optional[float] = None, *, field_name="") -> Optional[float]:
    if value is None:
        return default
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    t = str(value).strip()
    if not t:
        return default
    # CSI's insertion-point enumeration, not permission to discard arbitrary
    # trailing text (e.g. a force "1500 lb" in a kip/in file).
    if field_name.lower() in ("cardinalpoint", "cardinalpt", "cardinal"):
        t = re.sub(r"^([1-9]|1[01])\s+\([^()]+\)$", r"\1", t)
    elif not field_name and t == "10 (Centroid)":
        t = "10"
    try:
        if "_" in t:
            raise ValueError
        v, why = float(t), None
    except (ValueError, OverflowError):
        v, why = _number(t)
    if v is not None:
        if not math.isfinite(v):
            why = "non-finite or outside numeric range"
        elif v == 0.0 and re.search("[1-9]", re.split("[eE]", t, maxsplit=1)[0]):
            why = "too small to represent (underflow)"
        else:
            return v
    parsing_problems().append((_TABLE.get(), field_name, t, why))
    return default


def to_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    t = str(value).strip().lower()
    if t in ("yes", "true", "y", "1", "-1", "on"):
        return True
    if t in ("no", "false", "n", "0", "off", ""):
        return False if t else default
    return default


# ----------------------------------------------------------------------------
# containers
# ----------------------------------------------------------------------------
@dataclass
class Table:
    """One database table.  ``rows`` map *normalised* field names to raw values."""

    name: str
    fields: List[str] = field(default_factory=list)  # original field names in order
    rows: List[Dict[str, object]] = field(default_factory=list)
    units: Dict[str, str] = field(default_factory=dict)  # normalised field -> unit label
    source_name: str = ""  # retained when an installed field dictionary renames this table
    # Physical sheet name and its own units, over a half-open interval of rows.
    # An empty unit map means model units, not the preceding sheet's units.
    unit_blocks: List[Tuple[int, int, str, Dict[str, str]]] = field(default_factory=list)

    def blocks(self):
        return self.unit_blocks or [(0, len(self.rows), self.report_name, self.units)]


    @property
    def report_name(self) -> str:
        """Label the user can find in the file, even if the importer uses a different key."""
        return self.source_name or self.name

    @property
    def key(self) -> str:
        return norm(self.name)

    def has(self, *aliases: str) -> bool:
        keys = {norm(f) for f in self.fields} | {k for r in self.rows[:3] for k in r}
        return any(norm(a) in keys for a in aliases)

    def __len__(self):
        return len(self.rows)

    def __iter__(self) -> Iterator[Dict[str, object]]:
        return iter(self.rows)


# field keys -> the display names that the SAFE / ETABS text files (.$sf, .f2k ...) may use
# instead (without a Table and Field Keys.xml to map them), normalised
_DISPLAY = {
    "submodulus": ("subgrademodulus",), "nonlinopt": ("nonlinearoption",),
    "nonlinopt3": ("nonlinearoption", "nonlinearoptionu3"), "springprop": ("springproperty",),
    "soilprop": ("soilproperty",), "vertstiff": ("verticalstffness", "verticalstiffness"),
    "rotstiff": ("rotationalstffness", "rotationalstiffness"),
    **{f"stiff{d}": (f"stiffness{d}",) for d in ("ux", "uy", "uz", "rx", "ry", "rz", "u1", "u2", "u3", "r1", "r2", "r3")},
}


def get(row: Dict[str, object], *aliases: str, default=None):
    """First present (non-empty) value of ``row`` among ``aliases`` (or their display names)."""
    for a in aliases:
        k = norm(a)
        for kk in (k,) + _DISPLAY.get(k, ()):
            v = row.get(kk)
            if v is not None and v != "":
                return v
    return default


def getf(row, *aliases, default: Optional[float] = None) -> Optional[float]:
    return to_float(get(row, *aliases), default, field_name=aliases[0] if aliases else "")


def gets(row, *aliases, default: Optional[str] = None) -> Optional[str]:
    v = get(row, *aliases)
    if v is None:
        return default
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


@dataclass
class TableSet:
    """All tables of one model file."""

    tables: Dict[str, Table] = field(default_factory=dict)
    source: str = ""
    container: str = ""  # text | xlsx | access | csv
    encoding_note: str = ""  # a text file that does not say its encoding: what it was read as

    def add(self, table: Table) -> Table:
        k = table.key
        if k in self.tables:  # same table split over several blocks / sheets
            old = self.tables[k]
            for f in table.fields:
                if f not in old.fields:
                    old.fields.append(f)
            if old.unit_blocks or table.unit_blocks or old.units or table.units:
                start = len(old.rows)
                old.unit_blocks = list(old.blocks()) + [
                    (start + a, start + b, name, units) for a, b, name, units in table.blocks()]
                old.units = {**table.units, **old.units}  # representative units only, for inference
            old.rows += table.rows
            return old
        self.tables[k] = table
        return table

    def __contains__(self, name) -> bool:
        return norm(name) in self.tables

    def __len__(self):
        return len(self.tables)

    def get(self, *names: str) -> Optional[Table]:
        for n in names:
            t = self.tables.get(norm(n))
            if t is not None:
                return t
        return None

    def rows(self, *names: str) -> List[Dict[str, object]]:
        """Records of the first existing table among ``names``."""
        t = self.get(*names)
        return t.rows if t is not None else []

    def matching(self, *prefixes: str, contains: Sequence[str] = ()) -> List[Table]:
        """Tables whose normalised name starts with one of ``prefixes`` (and contains
        every string in ``contains``)."""
        ps = [norm(p) for p in prefixes]
        cs = [norm(c) for c in contains]
        return [t for k, t in self.tables.items() if any(k.startswith(p) for p in ps) and all(c in k for c in cs)]

    def names(self) -> List[str]:
        return [t.name for t in self.tables.values()]

    # ------------------------------------------------------------ program
    def program_control(self) -> Dict[str, object]:
        rows = self.rows("PROGRAM CONTROL", "Program Control")
        return rows[0] if rows else {}

    def apply_field_keys(self, keys: "FieldKeys") -> int:
        """Rename display field names (e.g. "Section Property") to field keys
        ("SectProp") using an ETABS / SAFE ``Table and Field Keys.xml``."""
        renamed = 0
        for t in list(self.tables.values()):
            info = keys.lookup(t.name)
            if info is None:
                continue
            tkey, fmap = info
            for row in t.rows:
                for disp, fkey in fmap.items():
                    if disp in row and fkey not in row:
                        row[fkey] = row.pop(disp)
                        renamed += 1
            def mapped(units):
                result = {}
                for key, label in units.items():
                    dest = fmap.get(key, key)
                    if dest in result and result[dest] != label:
                        raise ImportRefused(f"Conflicting units in {t.report_name!r}, column {dest!r}")
                    result[dest] = label
                return result
            t.units = mapped(t.units)
            t.unit_blocks = [(a, b, title, mapped(units)) for a, b, title, units in t.unit_blocks]
            if norm(tkey) != t.key:
                del self.tables[t.key]
                t.source_name = t.report_name
                t.name = tkey
                self.add(t)
        return renamed


# ----------------------------------------------------------------------------
# Table and Field Keys.xml (ETABS / SAFE)
# ----------------------------------------------------------------------------
class FieldKeys:
    """Display name -> key maps from CSI ``Table and Field Keys.xml`` files."""

    def __init__(self):
        self.tables: Dict[str, Tuple[str, Dict[str, str]]] = {}

    def load(self, path: str) -> "FieldKeys":
        root = ET.parse(path).getroot()
        ns = {"c": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
        pre = "c:" if ns else ""
        for t in root.findall(f"{pre}table", ns):
            tkey = (t.findtext(f"{pre}tkey", default="", namespaces=ns) or "").strip()
            if not tkey:
                continue
            fmap = {}
            for f in t.findall(f"{pre}field", ns):
                fk = norm(f.findtext(f"{pre}fkey", default="", namespaces=ns))
                fn = norm(f.findtext(f"{pre}fname", default="", namespaces=ns))
                if fk and fn and fk != fn:
                    fmap[fn] = fk
            for name in (tkey, t.findtext(f"{pre}tname", default="", namespaces=ns),
                         t.findtext(f"{pre}excelname", default="", namespaces=ns)):
                if name:
                    self.tables.setdefault(norm(name), (tkey, fmap))
        return self

    def lookup(self, table_name: str) -> Optional[Tuple[str, Dict[str, str]]]:
        return self.tables.get(norm(table_name))

    @classmethod
    def installed(cls) -> Optional["FieldKeys"]:
        """Keys of the newest ETABS / SAFE installed, if any (Windows)."""
        roots = [os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramW6432", "")]
        found = []
        for r in roots:
            if r:
                found += glob.glob(os.path.join(r, "Computers and Structures", "*", "Table and Field Keys.xml"))
        if not found:
            return None
        keys = cls()
        for p in sorted(found, reverse=True):
            try:
                keys.load(p)
            except (ET.ParseError, OSError):
                continue
        return keys if keys.tables else None


# ----------------------------------------------------------------------------
# text tables
# ----------------------------------------------------------------------------
def looks_like_text_tables(text: str) -> bool:
    head = text[:20000]
    return bool(re.search(r"^\s*TABLE:\s", head, re.MULTILINE))


def _parse_record(line: str) -> List[Tuple[str, str]]:
    out = []
    fields = list(_FIELD.finditer(line))
    for i, m in enumerate(fields):
        name = m.group(1) if m.group(1) is not None else m.group(2)
        val = m.group(4) if m.group(3).startswith('"') else m.group(3)
        # Keep trailing text after an unquoted numeric token ("F3=-1500 lb")
        # for field validation. Taking just the numeric prefix changes units.
        if val and re.match(r"^[+-]?[.,]?\d", val):
            following = fields[i+1].start() if i + 1 < len(fields) else len(line)
            tail = line[m.end():following].strip()
            if tail and not tail.startswith((";", "//", "#")):
                val += " " + tail
        out.append((name, val if val is not None else ""))
    return out


def read_text_tables(text: str, source: str = "") -> TableSet:
    ts = TableSet(source=source, container="text")
    current: Optional[Table] = None
    pending = ""
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if pending:
            line = pending + " " + stripped
            stripped = line.strip()
            pending = ""
        if not stripped:
            continue
        if stripped.endswith(" _") or stripped == "_":
            pending = stripped[:-1].rstrip()
            continue
        up = stripped.upper()
        if up.startswith("TABLE:"):
            name = stripped[6:].strip().strip('"').strip()
            current = ts.add(Table(name=name))
            continue
        if up.startswith("END TABLE DATA"):
            break
        if current is None or "=" not in stripped:
            continue  # file header ("File x.s2k was saved on ...") or comments
        rec = _parse_record(stripped)
        if not rec:
            continue
        row = {}
        for name, val in rec:
            if name not in current.fields:
                current.fields.append(name)
            row[norm(name)] = val
        current.rows.append(row)
    if pending and current is not None:
        rec = _parse_record(pending)
        if rec:
            current.rows.append({norm(n): v for n, v in rec})
    return ts


def write_text_tables(ts: TableSet, program: str = "") -> str:
    """Write tables back in the CSI text format (used by tests and the converter)."""
    out = []
    for t in ts.tables.values():
        out.append(f'TABLE:  "{t.name}"')
        names = t.fields or sorted({k for r in t.rows for k in r})
        for row in t.rows:
            parts = []
            for f in names:
                v = row.get(norm(f))
                if v is None:
                    continue
                v = str(v)
                if v == "" or any(c.isspace() for c in v) or '"' in v:
                    v = '"' + v.replace('"', "'") + '"'
                parts.append(f"{f}={v}")
            out.append("   " + "   ".join(parts))
        out.append("")
    out.append('END TABLE DATA')
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------
# Excel
# ----------------------------------------------------------------------------
def _cell_str(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, float):
        return repr(v) if not v.is_integer() else str(int(v)) if abs(v) < 1e15 else repr(v)
    return str(v).strip()


class ImportRefused(ValueError):
    """The file cannot be imported as it is: what is wrong and where (sheet, cell, column) -
    nothing was brought in.  (A file read with a value silently missing or in a unit of
    another kind gives results that look right.)"""


_EXCEL_ERRORS = ("#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#N/A", "#NUM!", "#NULL!")
# what a units row may hold beside units, and the columns that are names (never a unit)
_UNIT_WORDS = {"text", "unitless", "yes/no", "enum", "boolean", "integer", "none", "-"}
_NAME_FIELDS = {"joint", "jointi", "jointj", "point", "frame", "line", "name", "uniquename", "label",
                "material", "sectionname", "section", "analsect", "loadpat", "loadpattern", "loadcase", "story",
                "coordsys", "type", "shape", "designtype", "group", "case", "combo"}


def _units_row(fields, first, rest) -> bool:
    """Is ``first`` (the row after the field names) the row of units?  It holds no number,
    and nothing but "Text" under the columns that are names - the first column and the known
    name fields: a record always names its joint / frame / pattern there.  A row of a joint
    name and Yes / No is a record - the first support of a table (CI02, 2026-12-12: it was
    taken for units whenever it held no number, and the support was lost)."""
    if not rest:
        return False
    some = False
    for j, (f, c) in enumerate(zip(fields, first)):
        if c in (None, ""):
            continue
        if not isinstance(c, str):
            return False
        word = c.strip().lower()
        if word in {"yes", "no", "true", "false", "on", "off"}:
            return False
        # "N" may also be newtons, so restrict the one-letter boolean
        # interpretation to support directions.
        if word in {"n", "y"} and norm(f) in {"ux", "uy", "uz", "rx", "ry", "rz",
                                                "u1", "u2", "u3", "r1", "r2", "r3"}:
            return False
        if _number(c)[0] is not None:
            return False
        if (j == 0 or norm(f) in _NAME_FIELDS) and c.strip().lower() not in _UNIT_WORDS:
            return False
        some = True
    return some


def _formula_problems(path: str) -> List[str]:
    """Cells of an Excel workbook that hold a formula without a usable stored result: the
    file was written by a program that does not calculate (or the formula is in error).
    Their value cannot be known without running the formula - which is not done; they are
    named (sheet, cell, formula) and the import stops (CI01, 2026-12-12: such a cell was read
    as empty and a load of 1.5 kip became zero without a word)."""
    import openpyxl
    from openpyxl.utils import get_column_letter
    out: List[str] = []
    values = openpyxl.load_workbook(path, read_only=True, data_only=True)
    formulas = openpyxl.load_workbook(path, read_only=True, data_only=False)
    try:
        for wv, wf in zip(values.worksheets, formulas.worksheets):
            title = None
            # XML namespaces and array/data-table formulas are normal Excel
            # constructs. Test cell types, not literal "<f" bytes or "=" strings.
            for i, (rv, rf) in enumerate(zip(wv.iter_rows(), wf.iter_rows()), 1):
                if i == 1 and rv and _cell_str(rv[0].value).upper().startswith("TABLE:"):
                    title = _cell_str(rv[0].value)[6:].strip().strip('"')
                for j, cell in enumerate(rf, 1):
                    stored = rv[j - 1] if j <= len(rv) else None
                    v = stored.value if stored is not None else None
                    formula = cell.data_type == "f"
                    error = (stored is not None and stored.data_type == "e") or (
                        formula and isinstance(v, str) and v.strip() in _EXCEL_ERRORS)
                    if not error and not (formula and v in (None, "")):
                        continue
                    why = f"the error {v}" if error else "no stored result"
                    where = f"sheet {wv.title!r}" + (f" ({title})" if title else "")
                    f = str(getattr(cell.value, "text", cell.value)) if formula else "cell"
                    out.append(f"{where}, cell {get_column_letter(j)}{i}: {f[:40]} has {why}")
    finally:
        values.close()
        formulas.close()
    return out


def read_xlsx_tables(path: str) -> TableSet:
    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Reading Excel tables needs openpyxl (pip install openpyxl)") from exc
    bad = _formula_problems(path)
    if bad:
        raise ImportRefused(
            f"{len(bad)} cell(s) hold an error or a formula without a usable result: " + "; ".join(bad[:8])
            + (" ..." if len(bad) > 8 else "") + ". Open the workbook in Excel and save it, or type the values - "
            "nothing was imported")
    ts = TableSet(source=path, container="xlsx")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            first = next(rows, None)
            if first is None:
                continue
            title = _cell_str(first[0]) if first else ""
            if title.upper().startswith("TABLE:"):
                name = title[6:].strip().strip('"')
                header = next(rows, None)
            else:
                name = ws.title
                header = first
            if not header:
                continue
            fields = [_cell_str(h) for h in header]
            if not any(fields):
                continue
            t = Table(name=name, fields=[f for f in fields if f])
            data = list(rows)
            # units row: unit labels only, before the records (see _units_row)
            if data and _units_row(fields, data[0], [r for r in data[1:6] if r is not None]):
                u = [_cell_str(c) for c in data[0]]
                t.units = {norm(f): unit for f, unit in zip(fields, u)
                           if f and unit and unit.strip().lower() not in _UNIT_WORDS - {"unitless"}}
                data = data[1:]
            for rec in data:
                if rec is None or all(c is None or c == "" for c in rec):
                    continue
                row = {norm(f): _cell_str(c) for f, c in zip(fields, rec) if f and c is not None and c != ""}
                if row:
                    t.rows.append(row)
            t.unit_blocks = [(0, len(t.rows), ws.title, t.units)]
            ts.add(t)
    finally:
        wb.close()
    return ts


# ----------------------------------------------------------------------------
# Access
# ----------------------------------------------------------------------------
def read_access_tables(path: str) -> TableSet:
    """Tables of a CSI Access export.  Uses pyodbc + the Microsoft Access driver
    (Windows) or mdbtools (``mdb-tables`` / ``mdb-export``) when available."""
    ts = TableSet(source=path, container="access")
    try:
        import pyodbc  # type: ignore
        drivers = [d for d in pyodbc.drivers() if "access" in d.lower()]
    except ImportError:
        pyodbc, drivers = None, []
    if pyodbc is not None and drivers:
        conn = pyodbc.connect(f"DRIVER={{{drivers[0]}}};DBQ={os.path.abspath(path)};", autocommit=True)
        try:
            cur = conn.cursor()
            names = [r.table_name for r in cur.tables(tableType="TABLE")]
            for name in names:
                cur.execute(f"SELECT * FROM [{name}]")
                fields = [d[0] for d in cur.description]
                t = Table(name=name, fields=fields)
                for rec in cur.fetchall():
                    row = {norm(f): _cell_str(v) for f, v in zip(fields, rec) if v is not None and v != ""}
                    if row:
                        t.rows.append(row)
                ts.add(t)
        finally:
            conn.close()
        return ts
    if shutil.which("mdb-tables") and shutil.which("mdb-export"):
        import csv
        import io

        names = subprocess.run(["mdb-tables", "-1", path], capture_output=True, text=True, check=True).stdout.splitlines()
        for name in names:
            if not name.strip():
                continue
            out = subprocess.run(["mdb-export", path, name], capture_output=True, text=True, check=True).stdout
            reader = csv.reader(io.StringIO(out))
            fields = next(reader, [])
            t = Table(name=name, fields=fields)
            for rec in reader:
                row = {norm(f): v for f, v in zip(fields, rec) if v != ""}
                if row:
                    t.rows.append(row)
            ts.add(t)
        return ts
    raise ImportError(
        "Reading an Access (.mdb / .accdb) export needs pyodbc with the Microsoft Access Database Engine "
        "(64-bit) driver, or mdbtools.  Alternatively export the tables from the CSI program to Excel "
        "(.xlsx) or text (.s2k / .f2k / .txt) and import that file.")


# ----------------------------------------------------------------------------
def read_tables(path: str, field_keys: Optional[FieldKeys] = None, encoding: Optional[str] = None) -> TableSet:
    """Read any table container by extension / content.  ``encoding``: the code page of a text
    file that does not say its own (chosen by the user; else this computer's is taken)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        ts = read_xlsx_tables(path)
    elif ext in (".mdb", ".accdb"):
        ts = read_access_tables(path)
    else:
        from .text_decode import needs_choice, read_text
        with open(path, "rb") as fh:
            ask = needs_choice(fh.read())
        text, enc, note = read_text(path, encoding if ask else None)
        ts = read_text_tables(text, source=path)
        # (said in the import report: a file that does not say its encoding)
        ts.encoding_note = f"Read as {enc} (the code page chosen for this file)" if ask and encoding else note
    keys = field_keys if field_keys is not None else FieldKeys.installed()
    if keys is not None:
        ts.apply_field_keys(keys)
    return ts


def iter_named(tables: Iterable[Table], *id_fields: str) -> Iterator[Tuple[str, Dict[str, object], Table]]:
    """(id, row, table) over the records of ``tables`` that have one of ``id_fields``."""
    for t in tables:
        for row in t.rows:
            ident = gets(row, *id_fields)
            if ident:
                yield ident, row, t
