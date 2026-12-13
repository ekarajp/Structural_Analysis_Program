"""Built-in catalogs: standard steel sections and reinforcing bar sizes.

The tables are CSV files in ``data/`` (built by ``scripts/build_catalog.py``
from the published standards; sources and licences in ``data/SOURCES.md``).
A user can import a file of the same columns, so a supplier's table or an
office list is read the same way.

Steel sections: dimensions in mm, A in cm2, I in cm4, mass in kg/m.  The
tabulated A, I33, I22 (and J where the table gives it) are used in the
analysis; the dimensions draw the section and give the shear areas, moduli
and - when not tabulated - J (fillets included).
"""
from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

from ..units import UnitSystem

DATA = os.path.join(os.path.dirname(__file__), "data")
STEEL_FILES = ("steel_tis.csv", "steel_gb.csv", "steel_aisc.csv", "steel_en.csv")
STEEL_COLUMNS = ("standard", "series", "name", "shape", "t3", "t2", "tf", "tw", "r", "r2", "lip", "t2b",
                 "A", "I33", "I22", "J", "mass", "slope")
REBAR_COLUMNS = ("standard", "name", "diameter", "area", "mass", "mass_source")
MASS_NOMINAL, MASS_COMPUTED = "nominal", "area x 7850 kg/m3"
DIMS = ("t3", "t2", "tf", "tw", "r", "r2", "lip", "t2b")
_MM = UnitSystem("N", "mm")


class CatalogError(ValueError):
    pass


@dataclass
class SteelEntry:
    standard: str
    series: str
    name: str
    shape: str
    dims: Dict[str, Optional[float]]  # mm
    A: float  # cm2
    I33: float  # cm4
    I22: float  # cm4
    J: Optional[float] = None  # cm4 (None: computed from the shape)
    mass: Optional[float] = None  # kg/m
    slope: float = 0.0  # inner flange slope of a tapered I / channel (tan); tf is then the mean thickness

    def frame_section(self, material: str, units: UnitSystem, name: Optional[str] = None):
        """A frame section in the model's units: the shape drawn from the
        dimensions, the tabulated properties used in the analysis."""
        from ..model.properties import FrameSection
        k = _MM.factor("length") / units.factor("length")
        dims = {d: (None if v is None else v * k) for d, v in self.dims.items()}
        if self.slope:
            dims["slope"] = self.slope
        sec = FrameSection.from_shape(self.shape, name or self.name, material, **dims)
        a, i = (k * 10.0) ** 2, (k * 10.0) ** 4  # cm2, cm4 -> model units
        sec.A, sec.I33, sec.I22 = self.A * a, self.I33 * i, self.I22 * i
        if self.J:
            sec.J = self.J * i
        sec.source = self.standard
        return sec


@dataclass
class RebarEntry:
    standard: str
    name: str
    diameter: float  # mm
    area: float  # mm2
    mass: Optional[float] = None  # kg/m

    def rebar_size(self, units: UnitSystem):
        from ..model.properties import RebarSize
        k = _MM.factor("length") / units.factor("length")
        return RebarSize(name=self.name, diameter=self.diameter * k, area=self.area * k * k, standard=self.standard,
                         mass=self.mass)  # (the nominal mass of the source stays with the size, CD05)


def _f(v) -> Optional[float]:
    v = (v or "").strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        raise CatalogError(f"not a number: {v!r}")


def _rows(text: str, required) -> List[dict]:
    rd = csv.DictReader(io.StringIO(text.lstrip("\ufeff")), strict=True)
    try:
        cols = [c.strip() for c in (rd.fieldnames or [])]
        for pos, name in enumerate(cols):
            if not name or name in cols[:pos]:
                reason = f"duplicate column {name!r}" if name else "empty column name"
                raise CatalogError(f"line 1, column {pos + 1}: {reason}")
        missing = [c for c in required if c not in cols]
        if missing:
            raise CatalogError("line 1: missing column(s): " + ", ".join(missing))
        rd.fieldnames = cols
        rows = []
        for row in rd:
            if None in row:
                raise CatalogError(f"line {rd.line_num}: extra field at column {len(cols) + 1}")
            rows.append({key: (value or "").strip() for key, value in row.items()})
        return rows
    except csv.Error as exc:
        raise CatalogError(f"line {rd.reader.line_num}: {exc}") from exc


def read_steel(text: str, default_standard: str = "Imported") -> List[SteelEntry]:
    """Steel sections from CSV text (the columns of STEEL_COLUMNS; series, r,
    r2, lip, J and mass may be left out)."""
    from ..model.section_shapes import COLD, SHAPES, check_dims
    out = []
    for n, r in enumerate(_rows(text, ("name", "shape", "t3", "A", "I33", "I22")), start=2):
        shape = r.get("shape", "")
        if shape not in SHAPES:
            raise CatalogError(f"line {n}: unknown shape {shape!r} (use one of {', '.join(SHAPES)})")
        dims = {d: _f(r.get(d)) for d in DIMS}
        if shape == "Pipe" or shape == "Circular":
            dims["t2"] = dims["t3"]
        if shape in COLD:
            dims["tf"] = dims["tw"]
        slope = _f(r.get("slope")) or 0.0
        errs = check_dims(SHAPES[shape], dict(dims, slope=slope))
        if errs:
            raise CatalogError(f"line {n} ({r.get('name')}): " + "; ".join(errs))
        out.append(SteelEntry(r.get("standard") or default_standard, r.get("series") or SHAPES[shape].label,
                              r["name"], shape, dims, _f(r["A"]), _f(r["I33"]), _f(r["I22"]), _f(r.get("J")),
                              _f(r.get("mass")), slope))
    return out


def read_rebar(text: str, default_standard: str = "Imported") -> List[RebarEntry]:
    """Rebar sizes from CSV text: name, diameter (mm) and optionally area (mm2,
    default pi d^2 / 4), mass (kg/m) and standard.  Every row is checked as the form checks
    what is typed: a name, a finite diameter > 0, an area and a mass that are finite and > 0
    when given (empty: worked out).  One row that is wrong and nothing is brought in: each is
    named with its line, name and field (CD06, 2026-12-12: an area of -200 mm2 came in and
    was exported as -1.57 kg/m)."""
    import math
    out, bad, seen = [], [], set()

    def number(r, key, n, required=False):
        raw = (r.get(key) or "").strip()
        if not raw:
            if required:
                bad.append(f"line {n} ({r.get('name') or 'no name'}): {key} is missing")
            return None
        try:
            v = float(raw)
        except ValueError:
            bad.append(f"line {n} ({r.get('name') or 'no name'}): {key} {raw!r} is not a number")
            return None
        if not math.isfinite(v) or v <= 0:
            bad.append(f"line {n} ({r.get('name') or 'no name'}): {key} must be a finite number > 0 (not {raw})")
            return None
        return v
    for n, r in enumerate(_rows(text, ("name", "diameter")), start=2):
        name = (r.get("name") or "").strip()
        if not name:
            bad.append(f"line {n}: the size has no name")
        elif name in seen:
            bad.append(f"line {n} ({name}): the name is in the file twice")
        seen.add(name)
        before = len(bad)
        d = number(r, "diameter", n, required=True)
        a = number(r, "area", n)
        mass = number(r, "mass", n)
        if (r.get("mass_source") or "").strip().lower().startswith("area"):
            mass = None  # (a mass this program worked out and said so: not a nominal one)
        if len(bad) > before or not name:
            continue
        if a is None:
            a = math.pi * d * d / 4.0
            if not math.isfinite(a) or a <= 0:
                bad.append(f"line {n} ({name}): diameter gives a non-finite or zero area")
                continue
        out.append(RebarEntry(r.get("standard") or default_standard, name, d, a, mass))
    if bad:
        raise CatalogError("; ".join(bad[:12]) + (f"; ... and {len(bad) - 12} more" if len(bad) > 12 else "")
                           + " - nothing was imported")
    return out


def _read(fn: str) -> str:
    with open(os.path.join(DATA, fn), encoding="utf-8") as fh:
        return fh.read()


@lru_cache(maxsize=None)
def steel_catalog() -> Dict[str, List[SteelEntry]]:
    """Built-in steel sections by standard (in file order)."""
    out: Dict[str, List[SteelEntry]] = {}
    for fn in STEEL_FILES:
        for e in read_steel(_read(fn)):
            out.setdefault(e.standard, []).append(e)
    return out


@lru_cache(maxsize=None)
def rebar_catalog() -> Dict[str, List[RebarEntry]]:
    """Built-in rebar sizes by standard."""
    out: Dict[str, List[RebarEntry]] = {}
    for e in read_rebar(_read("rebar.csv")):
        out.setdefault(e.standard, []).append(e)
    return out


def find_steel(name: str, standard: Optional[str] = None) -> Optional[SteelEntry]:
    key = name.replace(" ", "").upper()
    for std, entries in steel_catalog().items():
        if standard and std != standard:
            continue
        for e in entries:
            if e.name.replace(" ", "").upper() == key:
                return e
    return None


def steel_csv(entries: List[SteelEntry]) -> str:
    """CSV text of steel entries (the import format)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(STEEL_COLUMNS)
    for e in entries:
        w.writerow([e.standard, e.series, e.name, e.shape] + ["" if e.dims.get(d) is None else f"{e.dims[d]:g}"
                                                              for d in DIMS] +
                   [f"{e.A:g}", f"{e.I33:g}", f"{e.I22:g}", "" if e.J is None else f"{e.J:g}",
                    "" if e.mass is None else f"{e.mass:g}", f"{e.slope:.6g}" if e.slope else ""])
    return buf.getvalue()


def rebar_csv(sizes, units: UnitSystem) -> str:
    """CSV text of rebar sizes (model RebarSize objects) in the import format.  The mass is
    the nominal one of the size when it has one, else its area x 7850 kg/m3 - the last column
    says which (CD05, 2026-12-12: 0.994 kg/m of the catalog went out as 1.013)."""
    from ..model.properties import rebar_mass
    k = units.factor("length") / _MM.factor("length")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(REBAR_COLUMNS)
    for s in sizes:
        mass, nominal = rebar_mass(s, units)
        # Keep the source mass exactly (e.g. #14 is 11.384, not 11.38).
        # Dimensions are converted back to mm and mm², not rounded to UI precision.
        w.writerow([s.standard, s.name, f"{s.diameter * k:.15g}", f"{s.area * k * k:.15g}", repr(mass),
                    MASS_NOMINAL if nominal else MASS_COMPUTED])
    return buf.getvalue()
