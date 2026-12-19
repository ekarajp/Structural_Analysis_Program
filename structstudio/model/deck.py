"""Deck and precast floors (Define > Deck / Precast Sections, Design > Deck / Precast Floor Check).

A *deck section* is a slab property (``ShellSection.type == "Deck"``) that carries the data of
a floor laid in panels: a profiled metal deck with concrete poured over it, or precast units
(hollow core, solid plank, double-T) with or without a topping.  In the analysis it is a
one-way membrane floor (the loads go to the beams that cross local axis 1, the span of the
panels); its weight comes from the product, not from a thickness.  On the screen the floor is
drawn as the panels that would be laid: their joints, the cut panel at an edge and, for a
metal deck, its ribs.

The product data come from a manufacturer's catalog or are typed in.  A catalog is a JSON
file (``format: structstudio-deck-catalog``) with the country, the company, the products and
their load tables, each with its source; catalogs are read from the folders of
:func:`catalog_dirs` and can be imported into the user folder.  A section keeps a copy of the
table it uses (in model units), so a model is complete without the catalog.

The check (:func:`structstudio.design.deck_check.deck_checks`) compares the superimposed service load on each floor (the
gravity area loads of the dead, superimposed dead and live patterns, unfactored) with the
allowable superimposed load of the product's table at the span of each panel, at the next
tabulated span not shorter than it (a table is not interpolated).  The
check stands only where the product, its supports and its construction match the catalog's
own conditions; the catalog's notes say which.  The panels as laid and the check are
computed in :mod:`structstudio.design.deck_check`.  It is a preliminary check: it does not
replace the manufacturer's design or the engineer's.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .base import q, qlist

# (2026-12-17, owner's ask) the double-T is no longer offered; a file or catalog that has one still
# reads (LEGACY_KINDS) and is shown as it is
DECK_KINDS = ("metal_deck", "hollow_core", "solid_plank")
LEGACY_KINDS = ("double_tee",)
KIND_TITLES = {"metal_deck": "Metal deck + concrete", "hollow_core": "Hollow core",
               "solid_plank": "Solid plank", "double_tee": "Double-T"}
LAYOUT_FROM = ("start", "end", "center")
CATALOG_FORMAT = "structstudio-deck-catalog"
STANDARD_GRAVITY = 9.80665
# loads of the patterns that are superimposed on the floor (unfactored, service)
SUPERIMPOSED_TYPES = ("Dead", "SuperDead", "Live", "ReducibleLive", "RoofLive", "Snow")


@dataclass
class DeckLoadTable:
    """One row of a product's load table: the allowable superimposed load (``loads``) at each
    span (``spans``), for a ``variant`` (deck thickness, strand pattern), a ``topping``
    (concrete over the ribs / over the units), the number of continuous spans (``n_spans``;
    0: simply supported units) and the construction (``shoring``: "shored", "unshored" or
    "" when the table does not say).  ``shore``: per span, mid-span shoring needed while the
    concrete is poured (metal deck tables)."""

    variant: str = ""
    topping: float = q("length", 0.0)
    n_spans: int = 0
    shoring: str = ""
    spans: List[float] = qlist("length", list)
    loads: List[float] = qlist("force_per_area", list)
    shore: List[bool] = field(default_factory=list)


@dataclass
class DeckData:
    """The product of a deck section (model units).

    Geometry: ``h`` the depth of the deck ribs (metal deck) or of the precast unit;
    ``width`` the cover width of one panel; metal deck: ``rib_top`` / ``rib_bottom`` the
    width of a concrete rib at its top / bottom, ``pitch`` the rib spacing, ``sheet_t`` the
    steel thickness; hollow core: ``cores`` cores of diameter ``core_d``; double-T:
    ``stem_top`` / ``stem_bottom`` stem widths, ``pitch`` the stem spacing, ``flange_t`` the
    flange thickness.  ``topping``: the concrete over the ribs / over the units.

    Weight: ``unit_weight`` the weight of the deck sheet / the precast unit per area (0 for
    a plank or double-T: from the geometry); ``total_weight`` the catalog's weight with the
    concrete or topping (None: from the geometry).

    Capacity: ``tables`` (from the catalog) and / or a typed ``allowable`` superimposed load
    up to a span of ``max_span``."""

    kind: str = "metal_deck"
    country: str = ""
    company: str = ""
    catalog: str = ""
    product: str = ""
    variant: str = ""
    source: str = ""
    edited: bool = False  # catalog values changed by hand
    span_basis: str = "centres"  # the span of the tables: "clear" or "centres" of the supports
    load_basis: str = ""  # what the tables' loads are (from the catalog)
    h: float = q("length", 0.0)
    width: float = q("length", 0.0)
    rib_top: float = q("length", 0.0)
    rib_bottom: float = q("length", 0.0)
    pitch: float = q("length", 0.0)
    sheet_t: float = q("length", 0.0)
    cores: int = 0
    core_d: float = q("length", 0.0)
    stem_top: float = q("length", 0.0)
    stem_bottom: float = q("length", 0.0)
    flange_t: float = q("length", 0.0)
    topping: float = q("length", 0.0)
    unit_weight: float = q("force_per_area", 0.0)
    total_weight: Optional[float] = q("force_per_area", None)
    shored: bool = False
    allowable: Optional[float] = q("force_per_area", None)
    max_span: Optional[float] = q("length", None)
    # (2026-12-16, owner's ask) the capacity the check compares with: "table" - the load table at
    # each span (``allowable`` only where no table reaches); "chosen" - ``allowable`` up to
    # ``max_span`` (a cell of the table picked, or typed), longer spans fail
    capacity: str = "table"
    tables: List[DeckLoadTable] = field(default_factory=list)
    # strength and stiffness of the units (CYPECAD's data sheet; typed - or the catalog's):
    # design moment and shear strength per metre of width (phi Mn: force x length / length =
    # force; phi Vn: force / length), the moment of inertia of one panel and the modulus of its
    # concrete - None: that check is not made
    phi_mn: Optional[float] = q("force", None)
    phi_vn: Optional[float] = q("force_per_length", None)
    unit_I: Optional[float] = q("inertia", None)
    unit_E: Optional[float] = q("stress", None)
    defl_total: float = 240.0  # L / this after the partitions are fixed (240; 480: damage-prone)
    min_width: Optional[float] = q("length", None)  # the narrowest panel that may be cut (None: any)
    min_bearing: Optional[float] = q("length", None)  # precast units' minimum bearing (None: not checked)
    layout_from: str = "start"  # panels laid from the "start" / "end" of local 2, or "center"
    layout_offset: float = q("length", 0.0)
    notes: str = ""
    # (2026-12-16, owner's asks) ``design`` False: not designed - the floor only carries its load
    # (its weight from the geometry); a typed (manual) precast unit's strands and concrete, from
    # which its strength is computed (structstudio.design.precast): ``unit_fc`` f'c of the
    # units, ``strands`` per panel of area ``strand_area`` each (diameter ``strand_d`` for the
    # drawing), ``strand_cover`` from the bottom to their centre, ``strand_fpu``, gamma_p of Table
    # 20.3.2.3.1 (0.28: fpy / fpu >= 0.90), ``strand_fpi`` the initial stress / fpu, ``losses`` in
    # percent; the topping's crack control: ``mesh`` "none" / "mesh" (wires ``mesh_d``) / "bars"
    # (size ``mesh_bar``) at ``mesh_s`` of ``mesh_material``
    design: bool = True
    unit_fc: Optional[float] = q("stress", None)
    strands: int = 0
    strand_area: float = q("area", 0.0)
    strand_d: float = q("length", 0.0)
    strand_cover: float = q("length", 0.0)
    strand_fpu: float = q("stress", 0.0)
    strand_gamma_p: float = 0.28
    strand_fpi: float = 0.70
    losses: float = 20.0
    # (20 Dec 2026) for the strands' spacing (ACI 318-19 25.2.4 / 25.2.5): "wire" or "strand"
    # (7-wire); the aggregate's largest size (None: not given - that part not checked)
    strand_form: str = "wire"
    dagg: Optional[float] = q("length", None)
    mesh: str = "none"
    mesh_d: float = q("length", 0.0)
    mesh_bar: str = ""
    mesh_s: float = q("length", 0.0)
    mesh_material: str = ""
    # (2026-12-17, owner's ask) the yield strength of the mesh's wires and of the bars, each its own
    # (None: not given; ACI 318-19 24.4.3.2 asks 0.0018 for every fy, Table 20.2.2.4(a) caps it)
    mesh_fy: Optional[float] = q("stress", None)
    bar_fy: Optional[float] = q("stress", None)


DECK_TYPES = (DeckLoadTable, DeckData)


# ----------------------------------------------------------------------------- weight
def gravity(model) -> float:
    g = getattr(model.options, "gravity", None)
    return float(g) if g else float(model.units.gravity)


def concrete_depth(d: DeckData) -> float:
    """The concrete per area (an equivalent depth): the topping, and for a metal deck the
    concrete in its ribs."""
    c = float(d.topping or 0.0)
    if d.kind == "metal_deck" and d.pitch > 0:
        c += float(d.h) * 0.5 * (float(d.rib_top) + float(d.rib_bottom)) / float(d.pitch)
    return c


def unit_depth(d: DeckData) -> float:
    """The solid depth of a precast unit per area (its concrete, without the topping)."""
    if d.kind == "solid_plank":
        return float(d.h)
    if d.kind == "hollow_core":
        if d.width > 0 and d.cores > 0:
            return max(float(d.h) - d.cores * math.pi * float(d.core_d) ** 2 / 4.0 / float(d.width), 0.0)
        return float(d.h)
    if d.kind == "double_tee" and d.width > 0:
        stems = 2.0 * 0.5 * (float(d.stem_top) + float(d.stem_bottom)) * max(float(d.h) - float(d.flange_t), 0.0)
        return float(d.flange_t) + stems / float(d.width)
    return 0.0


def deck_weight(d: DeckData, weight_density: float) -> float:
    """Weight per area of the floor (product + concrete), model units; ``weight_density``
    of the concrete (force / volume)."""
    if d.total_weight is not None:
        return float(d.total_weight)
    w = float(d.unit_weight or 0.0)
    if d.kind != "metal_deck" and w <= 0:
        w = unit_depth(d) * weight_density
    return w + concrete_depth(d) * weight_density


def membrane_thickness(d: DeckData) -> float:
    """The thickness that gives the floor its in-plane (diaphragm) stiffness: the concrete over
    the ribs of a metal deck or the topping of precast units; without a topping, the solid
    depth of the units."""
    if d.kind == "metal_deck":
        return float(d.topping or 0.0) or float(d.h)
    return float(d.topping or 0.0) or unit_depth(d) or float(d.h)


def apply_deck(model, sec) -> None:
    """Make ``sec`` (a ShellSection with ``deck``) the floor its product is: a one-way
    membrane deck whose weight and mass are the product's (the part the thickness does not
    give goes in the additional weight and mass)."""
    d = sec.deck
    if d is None:
        return
    mat = model.materials.get(sec.material)
    wd = float(getattr(mat, "weight_density", 0.0) or 0.0) if mat is not None else 0.0
    sec.type, sec.model_type, sec.one_way_load = "Deck", "Membrane", True
    sec.thickness = membrane_thickness(d)
    sec.bending_thickness = None
    extra = deck_weight(d, wd) - wd * sec.thickness
    sec.weight_per_area = extra
    sec.mass_per_area = extra / gravity(model)


def refresh_decks(model) -> None:
    """:func:`apply_deck` for every deck section (after an edit: a changed concrete weight
    changes the weight of the floor)."""
    for sec in model.shell_sections.values():
        if getattr(sec, "deck", None) is not None:
            apply_deck(model, sec)


# ------------------------------------------------------------------- typical values (Manual)
# (2026-12-17, owner's ask) what a Manual section of each kind starts from: values in common use
# in Thailand, SI (m, Pa), each with where it comes from.  Read from the documents named; the
# ones marked "assumed" are not given by any of them - check them with the manufacturer.
TYPICAL = {
    "solid_plank": {
        "width": 0.350, "h": 0.050, "topping": 0.050,
        "strands": 5, "strand_d": 0.004, "strand_area": 12.6e-6, "strand_fpu": 1670e6, "strand_gamma_p": 0.40,
        "strand_fpi": 0.70, "losses": 20.0, "strand_cover": 0.025, "unit_fc": 350 * 98066.5,
        "mesh": "mesh", "mesh_d": 0.004, "mesh_s": 0.200,
    },
    "hollow_core": {
        "width": 0.600, "h": 0.120, "topping": 0.050, "cores": 5, "core_d": 0.078,
        "strands": 4, "strand_d": 0.005, "strand_area": 19.6e-6, "strand_fpu": 1670e6, "strand_gamma_p": 0.40,
        "strand_fpi": 0.70, "losses": 20.0, "strand_cover": 0.030, "unit_fc": 350 * 98066.5,
        "mesh": "mesh", "mesh_d": 0.004, "mesh_s": 0.200,
    },
    "metal_deck": {
        "width": 0.914, "h": 0.051, "topping": 0.049, "rib_top": 0.178, "rib_bottom": 0.127, "pitch": 0.305,
        "sheet_t": 0.0009,
    },
}
TYPICAL_SOURCES = {
    "solid_plank": "350 x 50 mm, topping 50 mm, 5 wires of 4 mm, wire mesh 4 mm @ 200: CPAC Smart Structure Plank "
                   "leaflet (2020); wire 4 mm 12.6 mm2, 1670 N/mm2 (the lower grade), 0.2 % proof 17.9 of 21.0 kN "
                   "(fpy / fpu 0.85: gamma_p 0.40): TIS 95-2540 Table 2; pulled to 70 % of the strength: the "
                   "manufacturers' pages; f'c 350 ksc (cylinder): a maker's specification of TIS 828-2546 planks "
                   "(SPT); strands at mid-depth and 20 % losses: assumed",
    "hollow_core": "HC 120 x 600, 5 cores (round, their size from the section's area, 478 cm2), topping 50 mm: CPAC "
                   "Hollow Core brochure; wires of 5 mm, 19.6 mm2, 1670 N/mm2, gamma_p 0.40: TIS 95-2540 Table 2; "
                   "f'c 350 ksc: CPAC; 4 wires - one in each inner web, what the round cores leave room for with "
                   "20 mm of cover (CPAC lists 6 and 8: its cores are shaped, not round - give the maker's "
                   "section); strands 30 mm from the bottom and 20 % losses: assumed",
    "metal_deck": "Lysaght W-Deck 2W, 0.90 mm, slab 100 mm (Lysaght W-Deck Design Guide); the steel's weight from "
                  "its profile",
}


def typical_deck(kind: str, units, d: Optional["DeckData"] = None) -> "DeckData":
    """``d`` (a new one if None) given the typical values of ``kind`` (model ``units``); the
    concrete, the layout and the check settings of ``d`` are kept."""
    out = d if d is not None else DeckData()
    out.kind = kind
    vals = TYPICAL.get(kind, {})
    L = units.factor("length")
    S = units.factor("stress")
    for k, v in vals.items():
        if k in ("strands", "cores"):
            setattr(out, k, int(v))
        elif k in ("strand_gamma_p", "strand_fpi", "losses", "mesh"):
            setattr(out, k, v)
        elif k in ("strand_fpu", "unit_fc"):
            setattr(out, k, v / S)
        elif k == "strand_area":
            setattr(out, k, v / (L * L))
        else:
            setattr(out, k, v / L)
    if kind == "metal_deck":  # the sheet's weight from its developed length (steel 7850 kg/m3)
        pitch, top, bot, hr = vals["pitch"], vals["rib_top"], vals["rib_bottom"], vals["h"]
        crest = pitch - top
        web = math.hypot(hr, (top - bot) / 2.0)
        dev = (crest + bot + 2.0 * web) / pitch
        out.unit_weight = 7850.0 * STANDARD_GRAVITY * vals["sheet_t"] * dev / units.factor("force_per_area")
    out.source = "Typical values: " + TYPICAL_SOURCES.get(kind, "")
    out.total_weight = None
    out.tables = []
    return out


# ---------------------------------------------------------------------------- catalogs
def catalog_dirs() -> List[str]:
    """Folders read for deck catalogs, in order: $STRUCTSTUDIO_DECK_CATALOGS (several,
    separated by os.pathsep), ``catalogs/deck`` beside the program folder (the office's
    catalogs, installed with the program) and the user's folder (imported catalogs)."""
    out = []
    env = os.environ.get("STRUCTSTUDIO_DECK_CATALOGS", "")
    out += [p for p in env.split(os.pathsep) if p]
    here = os.path.dirname(os.path.abspath(__file__))  # .../studio/structstudio/model
    out.append(os.path.normpath(os.path.join(here, "..", "..", "..", "catalogs", "deck")))
    out.append(user_catalog_dir())
    seen, res = set(), []
    for p in out:
        k = os.path.normcase(os.path.abspath(p))
        if k not in seen:
            seen.add(k)
            res.append(p)
    return res


def user_catalog_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME") or \
        os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "StructuralStudio", "catalogs", "deck")


class CatalogError(ValueError):
    pass


def read_catalog(path: str) -> dict:
    """A deck catalog file, checked: its format, country, company and products."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        raise CatalogError(f"{os.path.basename(path)}: not a readable JSON file ({exc})") from exc
    return check_catalog(data, os.path.basename(path))


def check_catalog(data, label: str = "catalog") -> dict:
    if not isinstance(data, dict) or data.get("format") != CATALOG_FORMAT:
        raise CatalogError(f"{label}: not a deck catalog (format must be {CATALOG_FORMAT!r})")
    for key in ("country", "company", "products", "units"):
        if not data.get(key):
            raise CatalogError(f"{label}: '{key}' is missing")
    units = data["units"]
    if units.get("load") not in LOAD_UNITS or units.get("length") not in LENGTH_UNITS:
        raise CatalogError(f"{label}: units must give 'length' ({', '.join(LENGTH_UNITS)}) and "
                           f"'load' ({', '.join(LOAD_UNITS)})")
    for i, p in enumerate(data["products"]):
        if not isinstance(p, dict) or not p.get("name") or p.get("kind") not in DECK_KINDS + LEGACY_KINDS:
            raise CatalogError(f"{label}: product {i + 1} needs a name and a kind ({', '.join(DECK_KINDS)})")
        for t in p.get("load_tables", []):
            sp, ld = t.get("spans", []), t.get("loads", [])
            if len(ld) > len(sp) or any(not isinstance(v, (int, float)) for v in list(sp) + list(ld)):
                raise CatalogError(f"{label}: {p['name']}: a load table has more loads than spans "
                                   "or a value that is not a number")
    return data


def catalogs(dirs: Optional[Sequence[str]] = None) -> List[Tuple[str, dict]]:
    """[(path, catalog)] of the readable catalogs in ``dirs`` (default :func:`catalog_dirs`);
    unreadable files are skipped (``catalog_problems`` lists them)."""
    out = []
    for d in (catalog_dirs() if dirs is None else dirs):
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(".json"):
                path = os.path.join(d, name)
                try:
                    out.append((path, read_catalog(path)))
                except CatalogError:
                    continue
    return out


def catalog_problems(dirs: Optional[Sequence[str]] = None) -> List[str]:
    out = []
    for d in (catalog_dirs() if dirs is None else dirs):
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(".json"):
                try:
                    read_catalog(os.path.join(d, name))
                except CatalogError as exc:
                    out.append(str(exc))
    return out


def import_catalog(path: str, dest: Optional[str] = None) -> str:
    """Copy a checked catalog file into the user folder (``dest``); returns the new path.
    A file of the same name there is not overwritten: a number is added."""
    data = read_catalog(path)
    dest = dest or user_catalog_dir()
    os.makedirs(dest, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(path))
    out, k = os.path.join(dest, stem + ext), 1
    while os.path.exists(out):
        k += 1
        out = os.path.join(dest, f"{stem} ({k}){ext}")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    return out


LENGTH_UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254, "ft": 0.3048}
LOAD_UNITS = {"kPa": 1e3, "Pa": 1.0, "kN/m2": 1e3, "kgf/m2": STANDARD_GRAVITY, "psf": 47.880259}


def _si(value, unit: str, table: Dict[str, float]) -> float:
    return float(value) * table[unit]


def product_variants(product: dict) -> List[str]:
    names = [v.get("name", "") for v in product.get("variants", [])]
    for t in product.get("load_tables", []):
        if t.get("variant") and t["variant"] not in names:
            names.append(t["variant"])
    return names


def product_toppings(cat: dict, product: dict) -> List[float]:
    """The toppings (concrete over the ribs / over the units) the product's tables give, in
    the catalog's length unit; for a metal deck from the total slab thickness."""
    hr = float(product.get("geometry", {}).get("hr", 0.0) or 0.0)
    out = []
    for t in product.get("load_tables", []):
        v = t.get("topping")
        if v is None and t.get("total_thickness") is not None:
            v = float(t["total_thickness"]) - hr
        if v is not None and float(v) not in out:
            out.append(float(v))
    return sorted(out)


def deck_from_product(cat: dict, product: dict, variant: str, topping: float, units,
                      source_path: str = "") -> DeckData:
    """A :class:`DeckData` in the model's ``units`` (a UnitSystem) for ``product`` of catalog
    ``cat``: the ``variant`` and the ``topping`` (catalog length unit) select its tables."""
    cu = cat["units"]
    lu, su = cu["length"], cu.get("span", cu["length"])
    L = lambda v: _si(v, lu, LENGTH_UNITS) / units.factor("length")  # noqa: E731
    S = lambda v: _si(v, su, LENGTH_UNITS) / units.factor("length")  # noqa: E731
    F = lambda v, u=cu["load"]: _si(v, u, LOAD_UNITS) / units.factor("force_per_area")  # noqa: E731
    wu = cu.get("weight", cu["load"])
    g = product.get("geometry", {})
    kind = product["kind"]
    d = DeckData(kind=kind, country=str(cat.get("country", "")), company=str(cat.get("company", "")),
                 catalog=str(cat.get("title", "")), product=str(product["name"]), variant=variant,
                 load_basis=str(cat.get("load_meaning", "")))
    src = cat.get("source", {}) or {}
    page = (product.get("source") or {}).get("page")
    d.source = "; ".join(x for x in (str(src.get("document", "")), f"p.{page}" if page else "",
                                     os.path.basename(source_path)) if x)
    d.span_basis = "clear" if kind != "metal_deck" else "centres"
    if cat.get("span_basis") in ("clear", "centres"):
        d.span_basis = cat["span_basis"]
    d.topping = L(topping)
    if kind == "metal_deck":
        d.h = L(g.get("hr", 0.0))
        d.width = L(g.get("cover_width", 0.0))
        d.rib_top, d.rib_bottom = L(g.get("rib_top", 0.0)), L(g.get("rib_bottom", 0.0))
        d.pitch = L(g.get("pitch", 0.0))
        var = next((v for v in product.get("variants", []) if v.get("name") == variant), {})
        if var.get("t") is not None:
            d.sheet_t = L(var["t"])
        if var.get("weight") is not None:
            d.unit_weight = F(var["weight"], wu)
        hr = float(g.get("hr", 0.0) or 0.0)
        cw = cu.get("concrete_weight", cu["load"])
        for t in product.get("load_tables", []):
            tt = t.get("total_thickness")
            if tt is not None and abs(float(tt) - hr - topping) < 1e-6 and t.get("concrete_weight") is not None:
                d.total_weight = F(t["concrete_weight"], cw) + d.unit_weight
                break
    else:
        d.h = L(g.get("h", 0.0))
        d.width = L(g.get("width", 0.0))
        d.cores = int(g.get("cores", 0) or 0)
        d.core_d = L(g.get("core_d", 0.0))
        area = (product.get("properties") or {}).get("area_cm2")
        if d.cores and not d.core_d and area and g.get("h") and g.get("width"):
            # (the catalog gives the cores' number, not their size: round cores of the void of
            # the cross-section, h x width - area - the same net area, drawn and weighed)
            void = float(g["h"]) * float(g["width"]) * LENGTH_UNITS[lu] ** 2 - float(area) * 1e-4
            if void > 0:
                d.core_d = math.sqrt(4.0 * void / (d.cores * math.pi)) / units.factor("length")
        d.stem_top, d.stem_bottom = L(g.get("stem_top", 0.0)), L(g.get("stem_bottom", 0.0))
        d.pitch = L(g.get("stem_spacing", 0.0))
        d.flange_t = L(g.get("flange_t", 0.0))
        if product.get("self_weight") is not None:
            d.unit_weight = F(product["self_weight"], wu)
        tw = (product.get("topping_weights") or {})
        key = next((k for k in tw if abs(float(k) - topping) < 1e-6), None)
        if key is not None:
            d.total_weight = F(tw[key], wu)
        elif topping <= 0 and product.get("self_weight") is not None:
            d.total_weight = d.unit_weight
    for key in ("min_width", "min_bearing"):  # (when the catalog gives them)
        if g.get(key) is not None:
            setattr(d, key, L(g[key]))
    props = product.get("properties") or {}
    if props.get("I_cm4"):  # the moment of inertia of one unit (precast catalogs)
        d.unit_I = float(props["I_cm4"]) * 1e-8 / units.factor("inertia")
    for t in product.get("load_tables", []):
        if t.get("variant") != variant:
            continue
        tp = t.get("topping")
        if tp is None and t.get("total_thickness") is not None:
            tp = float(t["total_thickness"]) - float(g.get("hr", 0.0) or 0.0)
        if tp is None or abs(float(tp) - topping) > 1e-6:
            continue
        n = len(t["loads"])
        d.tables.append(DeckLoadTable(variant=variant, topping=L(tp), n_spans=int(t.get("n_spans", 0) or 0),
                                      shoring=str(t.get("shoring", "")),
                                      spans=[S(v) for v in t["spans"][:n]], loads=[F(v) for v in t["loads"]],
                                      shore=[bool(x) for x in t.get("shore", [])][:n]))
    notes = list(cat.get("basis", [])) + list(product.get("notes", []))
    d.notes = "\n".join(str(x) for x in notes)
    return d


# ---------------------------------------------------------------------------- capacity
def tables_for(d: DeckData) -> List[DeckLoadTable]:
    """The tables of the way ``d`` is built: shored or unshored, and those that say neither.  A
    table of the other way is never used (20 Dec 2026: before, with none of its own way, all were
    used - an unshored floor could take a shored table's larger value)."""
    want = "shored" if d.shored else "unshored"
    return [t for t in d.tables if t.shoring in (want, "")]


def allowable_load(d: DeckData, span: float, n_spans: int = 1) -> Tuple[Optional[float], bool, str]:
    """(allowable superimposed load, shoring needed while poured, how it was found) for a
    panel of ``span`` (in the tables' basis) continuous over ``n_spans`` spans.  The tables
    of the construction of ``d`` (shored / unshored) and of that number of spans (3 or more:
    the 3-span table; a number not tabulated: the single span) are used; the value is the one
    at the next tabulated span not shorter than ``span`` (no interpolation; where a table
    rises from the span before it, that smaller value).  None: no table reaches the span and
    no typed capacity covers it.  ``capacity`` "chosen": the chosen ``allowable`` up to
    ``max_span`` only (None beyond it)."""
    tol = 1e-9 * max(span, 1.0)
    if getattr(d, "capacity", "table") == "chosen":
        if d.allowable is None:
            return None, False, "no capacity chosen"
        if d.max_span is not None and span > d.max_span + tol:
            return None, False, "span over that of the capacity chosen"
        return float(d.allowable), False, "capacity chosen"
    rows = tables_for(d)
    if d.tables and not rows:
        # (20 Dec 2026, a reviewer's finding) the catalog's tables are all of the other way of
        # building: none is used - no capacity, not the other table's value
        other = sorted({t.shoring for t in d.tables if t.shoring})
        if d.allowable is not None and (d.max_span is None or span <= d.max_span + tol):
            return float(d.allowable), False, "typed capacity"
        return None, False, (f"no table for {'shored' if d.shored else 'unshored'} construction (the catalog's: "
                             f"{', '.join(other)})")
    have = sorted({t.n_spans for t in rows})
    if any(n > 0 for n in have):
        n = min(max(int(n_spans), 1), max(have))
        if n not in have:
            n = 1 if 1 in have else min(have)
        rows = [t for t in rows if t.n_spans == n]
    best, shore, how = None, False, ""
    for t in rows:
        i0 = next((i for i, s in enumerate(t.spans[:len(t.loads)]) if s >= span - tol), None)
        if i0 is None:
            continue
        # the next tabulated span not shorter than the span; a table that rises there (a
        # misprint) gives the smaller value of the span before it
        v = float(t.loads[i0])
        if i0 > 0 and t.loads[i0 - 1] < v:
            v = float(t.loads[i0 - 1])
        sh = t.shore[i0] if i0 < len(t.shore) else False
        if best is None or v < best:
            best, shore = v, sh
            how = "table" + (f", {t.n_spans} span(s)" if t.n_spans else "") + (f", {t.shoring}" if t.shoring else "")
    if best is None and d.allowable is not None and (d.max_span is None or span <= d.max_span + tol):
        best, how = float(d.allowable), "typed capacity"
    return best, bool(shore), how
