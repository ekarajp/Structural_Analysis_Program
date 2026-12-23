"""Material and section property definitions.

Naming follows the CSI database tables ("Material Properties", "Frame Section
Property Definitions", "Slab/Wall Property Definitions") so that models can be
exchanged with ETABS text files without translation tables.

All numeric values are in the owning :class:`~structstudio.model.Model`'s unit
system.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

from .base import q
from .deck import DeckData


MATERIAL_TYPES = ("Concrete", "Steel", "Rebar", "Tendon", "Aluminum", "Masonry", "Other")
# offered in the Define > Materials form (the other types of older files are kept as they are)
MATERIAL_TYPES_OFFERED = ("Concrete", "Steel", "Rebar", "Tendon", "Other")
# typical values of a new material of each type (Define > Materials: a new material, and
# filled in when its type is changed and the field is blank or still the previous type's
# value), in SI (Pa, N/m3, 1/C) and - for models in kgf / tonf, where strengths are
# written in ksc - round values of Thai practice (ksc -> Pa: x 98066.5; kgf/m3 -> N/m3):
# concrete 28 MPa / 280 ksc, structural steel SS400 (TIS 1227), rebar SD40 (TIS 24),
# 7-wire strand grade 1860 (270K)
_KSC, _KGFM3 = 98066.5, 9.80665
_MATERIAL_DEFAULTS_SI = {
    "Concrete": dict(E=25.0e9, nu=0.2, weight_density=24.0e3, alpha=9.9e-6, fc=28.0e6, fy=None, fu=None),
    "Steel": dict(E=200.0e9, nu=0.3, weight_density=77.0e3, alpha=1.17e-5, fc=None, fy=245.0e6, fu=400.0e6),
    "Rebar": dict(E=200.0e9, nu=0.3, weight_density=77.0e3, alpha=1.17e-5, fc=None, fy=390.0e6, fu=560.0e6),
    "Tendon": dict(E=195.0e9, nu=0.3, weight_density=77.0e3, alpha=1.17e-5, fc=None, fy=1675.0e6, fu=1860.0e6),
}
_MATERIAL_DEFAULTS_KSC = {
    "Concrete": dict(E=253000 * _KSC, nu=0.2, weight_density=2400 * _KGFM3, alpha=9.9e-6, fc=280 * _KSC, fy=None, fu=None),
    "Steel": dict(E=2040000 * _KSC, nu=0.3, weight_density=7850 * _KGFM3, alpha=1.17e-5, fc=None,
                  fy=2500 * _KSC, fu=4100 * _KSC),
    "Rebar": dict(E=2040000 * _KSC, nu=0.3, weight_density=7850 * _KGFM3, alpha=1.17e-5, fc=None,
                  fy=4000 * _KSC, fu=5700 * _KSC),
    "Tendon": dict(E=1970000 * _KSC, nu=0.3, weight_density=7850 * _KGFM3, alpha=1.17e-5, fc=None,
                   fy=17100 * _KSC, fu=19000 * _KSC),
}
_DEFAULT_QUANTITY = {"E": "stress", "fc": "stress", "fy": "stress", "fu": "stress", "fye": "stress",
                     "fue": "stress",
                     "weight_density": "weight_per_volume", "alpha": "per_temperature"}


def thai_legacy_units(units) -> bool:
    """A model in kgf or tonf: strengths are written in ksc, typical values are the round
    ksc ones (280, 4000 ...)."""
    return getattr(units, "force", None) in ("kgf", "tonf")


def material_defaults(mtype: str, units) -> dict:
    """The typical values of a material of type ``mtype`` in the units of a model
    ({} for a type with none: Other, Aluminum, Masonry)."""
    d = (_MATERIAL_DEFAULTS_KSC if thai_legacy_units(units) else _MATERIAL_DEFAULTS_SI).get(mtype)
    if d is None:
        return {}
    out = {}
    for k, v in d.items():
        qn = _DEFAULT_QUANTITY.get(k)
        out[k] = v if (v is None or qn is None) else v / units.factor(qn)
    return out


def typical_stress(units, mpa: float, ksc: float) -> float:
    """A typical strength in model units: ``mpa`` MPa, or the round ``ksc`` in kgf / tonf models."""
    return (ksc * _KSC if thai_legacy_units(units) else mpa * 1.0e6) / units.factor("stress")


_BARS = ("Steel", "Rebar", "Tendon", "Aluminum", "Other")  # with a yield / tensile strength
_SOLIDS = ("Concrete", "Steel", "Aluminum", "Masonry", "Other")  # bars and strands are uniaxial


@dataclass
class Material:
    """Isotropic linear-elastic material.

    ``weight_density`` is force/volume, ``mass_density`` is force*s^2/length^4
    (i.e. mass per volume in the model's unit system).  When ``mass_density``
    is ``None`` it is derived from the weight density using standard gravity.
    """

    name: str
    # (the form shows the label; ``show_if``: the row only for those material types)
    type: str = field(default="Concrete", metadata={"choices": MATERIAL_TYPES, "offer": MATERIAL_TYPES_OFFERED,
                                                     "label": "Material type"})
    E: float = q("stress", 0.0, metadata={"label": "Modulus of elasticity E"})
    nu: float = field(default=0.2, metadata={"label": "Poisson's ratio \u03bd", "show_if": ("type", _SOLIDS)})
    G: Optional[float] = q("stress", None, metadata={"label": "Shear modulus G", "auto": "E / 2(1 + \u03bd)",
                                                     "show_if": ("type", _SOLIDS)})
    weight_density: float = q("weight_per_volume", 0.0, metadata={"label": "Unit weight"})
    mass_density: Optional[float] = q("mass_per_volume", None,
                                      metadata={"label": "Mass / volume", "auto": "unit weight / g"})
    alpha: float = q("per_temperature", 0.0,  # coefficient of thermal expansion (1/deg)
                     metadata={"label": "Thermal expansion coefficient \u03b1"})
    fc: Optional[float] = q("stress", None, metadata={  # concrete compressive strength
        "label": "Compressive strength f'c", "show_if": ("type", ("Concrete", "Masonry", "Other")),
        "hidden_value": None})
    fy: Optional[float] = q("stress", None, metadata={  # steel / rebar yield
        "label": "Yield strength fy", "show_if": ("type", _BARS), "hidden_value": None})
    fu: Optional[float] = q("stress", None, metadata={
        "label": "Tensile strength fu", "show_if": ("type", _BARS), "hidden_value": None})
    # (23 Dec 2026) expected strengths (ETABS's Fye, Fue): the hinges' Use Yield takes Fye when given
    fye: Optional[float] = q("stress", None, metadata={
        "label": "Expected yield Fye", "show_if": ("type", ("Steel", "Rebar")), "hidden_value": None})
    fue: Optional[float] = q("stress", None, metadata={
        "label": "Expected tensile Fue", "show_if": ("type", ("Steel", "Rebar")), "hidden_value": None})
    damping: float = field(default=0.0, metadata={"label": "Damping ratio (material)"})  # modal damping ratio
    color: Optional[str] = field(default=None, metadata={"label": "Display colour", "color": True})
    notes: str = field(default="", metadata={"label": "Notes", "multiline": True})
    # the stress-strain curve of the nonlinear analyses when it is not the default one of
    # the type: the name of a NonlinearMaterial of the model (Define > Materials > Nonlinear
    # Properties); None = the default curve, from this material's own values
    nonlinear: Optional[str] = field(default=None, metadata={"form": False})

    def __post_init__(self):
        # "concrete", "STEEL", "re-bar" are the standard names; an unknown one is kept
        self.type = canonical_choice(self.type, MATERIAL_TYPES)

    @property
    def shear_modulus(self) -> float:
        if self.G is not None:
            return self.G
        return self.E / (2.0 * (1.0 + self.nu))


@dataclass
class RebarSize:
    """A reinforcing bar size of the project (Define > Reinforcing Bar Sizes):
    nominal diameter and area, e.g. DB16 (TIS 24) 16 mm, 201.1 mm2."""

    name: str
    diameter: float = q("length", 0.0)
    area: float = q("area", 0.0)
    standard: str = ""  # catalog it came from (TIS 24, ASTM A615 ...) or "" for a user size
    notes: str = ""
    # nominal mass per metre as its source gives it, always kg/m (a number of the standard,
    # not a quantity of the project: no change of units touches it); None: there is none,
    # what is shown is area x 7850 kg/m3 and says so (CD05, 2026-12-12: ASTM #4 of the
    # catalog 0.994 kg/m went out as 1.013)
    mass: Optional[float] = None


REBAR_DENSITY = 7850.0  # kg/m3: the mass of a size that has no nominal one


def rebar_mass(size: "RebarSize", units) -> Tuple[float, bool]:
    """(mass per metre in kg/m, nominal?) of a bar size: the nominal mass of its source when
    it has one, else its area x 7850 kg/m3 (and False, so that what shows it can say which)."""
    m = getattr(size, "mass", None)
    if isinstance(m, (int, float)) and math.isfinite(m) and m > 0:
        return float(m), True
    return size.area * units.factor("area") * REBAR_DENSITY, False


def negative_modifiers(mods) -> list:
    """The names of the modifiers below zero (none for None)."""
    import dataclasses
    if mods is None:
        return []
    return [f.name for f in dataclasses.fields(mods) if isinstance(getattr(mods, f.name), (int, float))
            and getattr(mods, f.name) < 0]


@dataclass
class FrameModifiers:
    """Stiffness/mass/weight multipliers of a frame section or object."""

    A: float = 1.0
    As2: float = 1.0
    As3: float = 1.0
    J: float = 1.0
    I22: float = 1.0
    I33: float = 1.0
    mass: float = 1.0
    weight: float = 1.0

    def combined(self, other: "FrameModifiers | None") -> "FrameModifiers":
        if other is None:
            return self
        return FrameModifiers(
            self.A * other.A, self.As2 * other.As2, self.As3 * other.As3, self.J * other.J,
            self.I22 * other.I22, self.I33 * other.I33, self.mass * other.mass, self.weight * other.weight,
        )


@dataclass
class FrameSection:
    """Prismatic frame section.

    Geometric properties follow the CSI local axes: axis 1 along the member,
    ``I33`` is bending in the 1-2 plane (the *depth* ``t3`` contributes mainly
    to it), ``I22`` bending in the 1-3 plane.  ``As2``/``As3`` are effective
    shear areas; a value of ``0`` means shear deformation in that plane is
    neglected (CSI convention).
    """

    name: str
    material: str
    # General | Rectangular | Circular | I | Box | Pipe | Tee | Angle | Channel | DoubleAngle | DoubleChannel |
    # Lipped Channel | Concrete Tee | Concrete L | Concrete Box | Concrete Pipe | Section Designer
    # (see structstudio.model.section_shapes)
    shape: str = "General"
    t3: Optional[float] = q("length", None)  # depth (2-direction)
    t2: Optional[float] = q("length", None)  # width (3-direction)
    tf: Optional[float] = q("length", None)
    tw: Optional[float] = q("length", None)
    t2b: Optional[float] = q("length", None)  # bottom flange width for I
    tfb: Optional[float] = q("length", None)
    dis: Optional[float] = q("length", None)  # gap between the backs of a double angle / channel
    lip: Optional[float] = q("length", None)  # lip of a cold-formed lipped channel
    r: Optional[float] = q("length", None)  # fillet (root) radius / tube outside corner / inside bend radius
    r2: Optional[float] = q("length", None)  # flange tip / angle toe radius
    A: float = q("area", 0.0)
    J: float = q("inertia", 0.0)
    I33: float = q("inertia", 0.0)
    I22: float = q("inertia", 0.0)
    As2: float = q("area", 0.0)
    As3: float = q("area", 0.0)
    modifiers: FrameModifiers = field(default_factory=FrameModifiers)
    mass_per_length: float = q("mass_per_length", 0.0)  # additional
    weight_per_length: float = q("force_per_length", 0.0)  # additional
    design_type: str = ""  # Beam | Column | Brace | "" (auto)
    rebar: dict = field(default_factory=dict)  # reinforcement description (design module)
    color: Optional[str] = None
    notes: str = ""
    # nonprismatic (CSI "Nonprismatic" section): segments from end I, each a dict with
    # start / end (section names), length, length_type ("Absolute" | "Variable"),
    # ei33 / ei22 ("Linear" | "Parabolic" | "Cubic": EI, EI^1/2 or EI^1/3 vary linearly)
    nonprismatic: list = field(default_factory=list)
    params: dict = field(default_factory=dict)  # shape options without units, e.g. {"mirror": True}
    # Section Designer outline (x = local 3, y = local 2, lengths): polygons
    # {"kind": "polygon", "points": [[x, y], ...], "hole": bool} and circles
    # {"kind": "circle", "center": [x, y], "radius": r, "hole": bool}
    geometry: list = field(default_factory=list)
    source: str = ""  # section library the properties come from (e.g. "AISC15.xml")

    def convert_units(self, src, dst) -> "FrameSection":
        """Tagged fields as usual, plus the absolute segment lengths of a nonprismatic
        section and the Section Designer outline."""
        import dataclasses as _dc
        from .base import convert_tagged
        out = convert_tagged(self, src, dst)
        if self.geometry:
            r = src.factor("length") / dst.factor("length")
            geom = []
            for g in self.geometry:
                g = dict(g)
                if "points" in g:
                    g["points"] = [[float(x) * r, float(y) * r] for x, y in g["points"]]
                if "center" in g:
                    g["center"] = [float(c) * r for c in g["center"]]
                if g.get("radius") is not None:
                    g["radius"] = float(g["radius"]) * r
                if isinstance(g.get("dims"), dict):  # the dimensions a generated outline came from
                    g["dims"] = {k: (None if x is None else float(x) * r) for k, x in g["dims"].items()}
                geom.append(g)
            out = _dc.replace(out, geometry=geom)
        if self.nonprismatic:
            r = src.factor("length") / dst.factor("length")
            rows = []
            for row in self.nonprismatic:
                row = dict(row)
                if row.get("length_type") == "Absolute" and row.get("length") is not None:
                    row["length"] = row["length"] * r
                rows.append(row)
            out = _dc.replace(out, nonprismatic=rows)
        return out

    # ---- constructors for common shapes -----------------------------------
    @classmethod
    def rectangular(cls, name: str, material: str, depth: float, width: float, **kw) -> "FrameSection":
        d, b = float(depth), float(width)
        a, bb = max(d, b), min(d, b)
        # Roark/Young: torsion constant of a solid rectangle
        J = a * bb ** 3 * (1.0 / 3.0 - 0.21 * (bb / a) * (1.0 - bb ** 4 / (12.0 * a ** 4)))
        return cls(
            name=name, material=material, shape="Rectangular", t3=d, t2=b,
            A=b * d, J=J, I33=b * d ** 3 / 12.0, I22=d * b ** 3 / 12.0,
            As2=5.0 / 6.0 * b * d, As3=5.0 / 6.0 * b * d, **kw,
        )

    @classmethod
    def circular(cls, name: str, material: str, diameter: float, **kw) -> "FrameSection":
        r = float(diameter) / 2.0
        A = math.pi * r ** 2
        I = math.pi * r ** 4 / 4.0
        return cls(name=name, material=material, shape="Circular", t3=diameter, t2=diameter,
                   A=A, J=2.0 * I, I33=I, I22=I, As2=0.9 * A, As3=0.9 * A, **kw)

    @classmethod
    def i_shape(cls, name: str, material: str, depth: float, flange_width: float,
                flange_thickness: float, web_thickness: float, **kw) -> "FrameSection":
        d, bf, tf, tw = map(float, (depth, flange_width, flange_thickness, web_thickness))
        hw = d - 2.0 * tf
        A = 2.0 * bf * tf + hw * tw
        I33 = bf * d ** 3 / 12.0 - (bf - tw) * hw ** 3 / 12.0
        I22 = 2.0 * tf * bf ** 3 / 12.0 + hw * tw ** 3 / 12.0
        J = (2.0 * bf * tf ** 3 + hw * tw ** 3) / 3.0
        return cls(name=name, material=material, shape="I", t3=d, t2=bf, tf=tf, tw=tw,
                   A=A, J=J, I33=I33, I22=I22, As2=tw * d, As3=5.0 / 3.0 * tf * bf, **kw)

    @classmethod
    def from_shape(cls, shape: str, name: str, material: str, mirror: bool = False, **dims) -> "FrameSection":
        """A parametric section of the catalogue (``section_shapes.SHAPES``) with
        its properties computed from the dimensions (t3, t2, tf, tw, t2b, tfb,
        dis, lip, the corner radii r, r2 and - I / channels - the inner flange
        ``slope``, tan of the taper angle, kept in ``params``)."""
        from .base import ModelError
        from .section_shapes import COLD, SHAPES, check_dims
        sh = SHAPES.get(shape)
        if sh is None:
            raise ModelError("UNKNOWN_SHAPE", f"Unknown section shape {shape!r}")
        errs = check_dims(sh, dims)
        if errs:
            raise ModelError("INVALID_SECTION", f"{name}: " + "; ".join(errs))
        kw = {k: dims.get(k) for k in ("t3", "t2", "tf", "tw", "t2b", "tfb", "dis", "lip", "r", "r2")}
        params = {"mirror": True} if mirror and sh.mirror else {}
        if dims.get("slope"):  # inner flange slope of a tapered I / channel (tan; unitless)
            params["slope"] = float(dims["slope"])
        if shape == "Circular" or shape.endswith("Pipe") or shape == "Pipe":
            kw["t2"] = kw["t3"]
        if shape in COLD:
            kw["tf"] = kw["tw"]
        sec = cls(name=name, material=material, shape=shape, params=params, **kw)
        sec.update_properties()
        return sec

    @classmethod
    def from_designer(cls, name: str, material: str, geometry: list, **kw) -> "FrameSection":
        """A Section Designer section: any polygons / circles (some of them
        openings), properties computed (J by finite elements)."""
        sec = cls(name=name, material=material, shape="Section Designer", geometry=[dict(g) for g in geometry], **kw)
        sec.update_properties()
        return sec

    def update_properties(self, torsion: bool = True, materials: Optional[dict] = None) -> bool:
        """Recompute A, I33, I22, J, As2, As3 (and the outline size t3 / t2) from
        the shape dimensions or the Section Designer outline.  False when the
        section has neither (General / library sections keep their values).
        A composite outline (shapes of other materials) gives transformed
        properties in this section's material; pass the model's materials (the
        modular ratios are kept in ``params["n"]``)."""
        from .section_shapes import section_properties, section_ratios
        ratios = section_ratios(self, materials)
        if ratios:
            self.params = dict(self.params or {}, n={k: list(v) for k, v in ratios.items()})
        p = section_properties(self, torsion, materials)
        if p is None:
            return False
        self.A, self.I33, self.I22, self.J, self.As2, self.As3 = p.A, p.I33, p.I22, p.J, p.As2, p.As3
        if self.geometry:
            self.t3, self.t2 = p.depth, p.width
        return True

    @classmethod
    def general(cls, name: str, material: str, A: float, I33: float, I22: float = 0.0, J: float = 0.0,
                As2: float = 0.0, As3: float = 0.0, **kw) -> "FrameSection":
        return cls(name=name, material=material, shape="General", A=A, J=J, I33=I33, I22=I22,
                   As2=As2, As3=As3, **kw)


@dataclass
class ShellModifiers:
    f11: float = 1.0
    f22: float = 1.0
    f12: float = 1.0
    m11: float = 1.0
    m22: float = 1.0
    m12: float = 1.0
    v13: float = 1.0
    v23: float = 1.0
    mass: float = 1.0
    weight: float = 1.0

    def combined(self, other: "ShellModifiers | None") -> "ShellModifiers":
        if other is None:
            return self
        return ShellModifiers(*(getattr(self, n) * getattr(other, n) for n in
                                ("f11", "f22", "f12", "m11", "m22", "m12", "v13", "v23", "mass", "weight")))


SHELL_TYPES = ("Slab", "Wall", "Deck")
SHELL_MODEL_TYPES = ("ShellThick", "ShellThin", "Membrane", "Plate")


def canonical_choice(value, choices):
    """``value`` as the choice it names (case, spaces, '-' and '_' ignored), else unchanged."""
    if not isinstance(value, str):
        return value
    key = value.replace(" ", "").replace("-", "").replace("_", "").lower()
    for c in choices:
        if c.lower() == key:
            return c
    return value


@dataclass
class ShellSection:
    """Slab, wall or deck property assigned to area objects."""

    name: str
    # (bars and strands are not the material of a slab / wall: not offered)
    material: str = field(metadata={"label": "Material", "choices_from": "materials",
                                    "choices_types": ("Concrete", "Steel", "Aluminum", "Masonry", "Other")})
    type: str = field(default="Slab", metadata={"choices": SHELL_TYPES, "label": "Used for"})  # Slab | Wall | Deck
    # ShellThick (DKMQ, thin -> DKQ) | ShellThin (DKQ) | Membrane | Plate
    model_type: str = field(default="ShellThick", metadata={"choices": SHELL_MODEL_TYPES,
                                                            "label": "Model type"})
    thickness: float = q("length", 0.0, metadata={"label": "Thickness"})  # membrane thickness
    bending_thickness: Optional[float] = q("length", None, metadata={
        "label": "Bending thickness", "auto": "the thickness",
        "show_if": ("model_type", ("ShellThick", "ShellThin", "Plate"))})
    modifiers: ShellModifiers = field(default_factory=ShellModifiers)
    # the modifiers of the lateral load cases (earthquake, wind, modal, response spectrum)
    # when they differ (a post-tensioned flat slab that is to take no part in the lateral
    # system): None = the same as ``modifiers``.  Mass / weight stay ``modifiers``'.
    # (set by Assign > Shell > Stiffness Modifiers, not typed in the section form)
    lateral_modifiers: Optional[ShellModifiers] = field(default=None, metadata={"form": False})
    mass_per_area: float = q("mass_per_area", 0.0, metadata={"label": "Additional mass / area"})  # additional
    weight_per_area: float = q("force_per_area", 0.0, metadata={"label": "Additional weight / area"})  # additional
    color: Optional[str] = field(default=None, metadata={"label": "Display colour", "color": True})
    notes: str = field(default="", metadata={"label": "Notes", "multiline": True})
    # slab design data (punching / slab-column checks): distance from each face to the
    # centroid of the reinforcement (None = 30 mm), unbonded post-tensioning and the
    # effective prestress fpc in the two directions (None = not prestressed)
    rebar_cover: Optional[float] = q("length", None, metadata={
        "label": "Rebar cover to bar centre", "auto": "30 mm", "show_if": ("type", ("Slab", "Deck"))})
    post_tensioned: bool = field(default=False, metadata={"label": "Post-tensioned (unbonded)",
                                                          "show_if": ("type", ("Slab", "Deck"))})
    fpc1: Optional[float] = q("stress", None, metadata={"label": "Precompression fpc, local 1",
                                                        "show_if": ("post_tensioned", (True,))})
    fpc2: Optional[float] = q("stress", None, metadata={"label": "Precompression fpc, local 2",
                                                        "show_if": ("post_tensioned", (True,))})
    # a membrane floor of this section spans one way, in the local 1 direction of each
    # area (a one-way slab, precast planks, a deck): the loads normal to it go only to
    # the beams that cross local 1 (not to those parallel to it).  False = two-way
    # (tributary areas).  Used by Membrane sections only (the others carry by bending).
    one_way_load: bool = field(default=False, metadata={
        "label": "One-way load (to beams crossing local 1)",
        "show_if": (("model_type", ("Membrane",)), ("type", ("Slab", "Deck"))), "hidden_value": False})
    # the product of a deck section (Define > Deck / Precast Sections): a metal deck with concrete or
    # precast units; its weight, thickness and one-way span are set from it (deck.apply_deck)
    deck: Optional[DeckData] = field(default=None, metadata={"form": False})

    def __post_init__(self):
        # a known name written in another case / spacing ("membrane", "Shell Thick") is the
        # standard one; an unknown one is kept as it is and refused by Check Model / analysis
        self.model_type = canonical_choice(self.model_type, SHELL_MODEL_TYPES)
        self.type = canonical_choice(self.type, SHELL_TYPES)

    @property
    def bending_thickness_value(self) -> float:
        return self.thickness if self.bending_thickness is None else self.bending_thickness
