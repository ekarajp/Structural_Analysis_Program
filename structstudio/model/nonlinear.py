"""Nonlinear analysis definitions of the object model.

* :class:`NonlinearMaterial`  - uniaxial stress-strain law for fibers
  (Steel01/02, Concrete01/02, ElasticPP, Hysteretic, ...), plus helpers for
  Mander confined concrete and reinforcing steel.
* :class:`FiberSectionDef`    - fiber discretisation of an RC / steel section.
* :class:`FrameNonlinearProperty` - distributed plasticity assignment of a
  frame (force- or displacement-based element, integration rule, plastic
  hinge lengths).
* :class:`HingeProperty` / :class:`FrameHingeAssignment` - CSI-style
  concentrated hinges (backbone B-C-D-E, acceptance IO/LS/CP, hysteresis),
  with ASCE 41 automatic generation for steel and RC beams.
* :class:`LinkProperty` / :class:`LinkObject` - two-joint or grounded links
  (linear, Wen plastic, multilinear plastic, viscous damper).
* Load cases :class:`NonlinearStaticCase` (pushover, staged gravity) and
  :class:`TimeHistoryCase` (linear / nonlinear, modal or direct integration).

All values are in the owning model's units.  Classes whose parameters do not
carry one fixed physical quantity implement ``convert_units``.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .base import convert_tagged, q

# ----------------------------------------------------------------------------
MATERIAL_PARAM_QUANTITY: Dict[str, Dict[str, str]] = {
    "Elastic": {"E": "stress", "eta": "stress", "Eneg": "stress"},
    "ElasticPP": {"E": "stress"},
    "Steel01": {"Fy": "stress", "E0": "stress"},
    "Steel02": {"Fy": "stress", "E0": "stress", "sigini": "stress"},
    "Concrete01": {"fpc": "stress", "fpcu": "stress"},
    "Concrete02": {"fpc": "stress", "fpcu": "stress", "ft": "stress", "Ets": "stress"},
    "ConcreteMander": {"fpc": "stress", "Ec": "stress", "ft": "stress", "Ets": "stress"},
    "ConcreteThorenfeldt": {"fpc": "stress", "Ec": "stress", "ft": "stress", "Ets": "stress"},
    "ConcreteEPP": {"fpc": "stress", "ft": "stress", "Ets": "stress"},
    "SteelPlateau": {"Fy": "stress", "E0": "stress", "fu": "stress"},
    "Hysteretic": {k: "stress" for k in ("s1p", "s2p", "s3p", "s1n", "s2n", "s3n")},
    "BoucWen": {"ko": "stress"},
    "Viscous": {"C": "stress"},
}


CURVE_INPUT_QUANTITY: Dict[str, str] = {"fc": "stress", "fyh": "stress", "fy": "stress", "E": "stress"}


def _conv(value, quantity, src, dst):
    if value is None or quantity is None:
        return value
    return value * src.factor(quantity) / dst.factor(quantity)


@dataclass
class NonlinearMaterial:
    """Uniaxial fiber material: ``type`` is an engine material type, ``params``
    its constructor arguments (stresses in model units, strains dimensionless)."""

    name: str
    type: str = "Steel02"
    params: Dict[str, float] = field(default_factory=dict)
    notes: str = ""
    # how the parameters were made (Define > Materials > Nonlinear Properties): the curve
    # ("unconfined", "epp", "bilinear", "smooth"; "" = parameters typed directly; "mander" in files
    # before 6 Dec 2026 - a material's confined curve, retired on opening: Model.retire_material_confinement)
    # and its engineering inputs (fc, fyh, rho_s, ke, fy, E, b, eps_c0, eps_cu, tension)
    curve: str = ""
    inputs: Dict[str, float] = field(default_factory=dict)

    def convert_units(self, src, dst) -> "NonlinearMaterial":
        qmap = MATERIAL_PARAM_QUANTITY.get(self.type, {})
        p = {k: _conv(v, qmap.get(k), src, dst) for k, v in self.params.items()}
        inp = {k: _conv(v, CURVE_INPUT_QUANTITY.get(k), src, dst) for k, v in self.inputs.items()}
        return dataclasses.replace(self, params=p, inputs=inp)

    def si_params(self, units) -> Dict[str, float]:
        qmap = MATERIAL_PARAM_QUANTITY.get(self.type, {})
        return {k: (v * units.factor(qmap[k]) if k in qmap and v is not None else v) for k, v in self.params.items()}

    # ---- helpers -----------------------------------------------------------
    @classmethod
    def rebar(cls, name: str, fy: float, E: float, b: float = 0.01, R0: float = 18.0) -> "NonlinearMaterial":
        """Reinforcing steel, Giuffre-Menegotto-Pinto (Steel02)."""
        return cls(name, "Steel02", {"Fy": fy, "E0": E, "b": b, "R0": R0, "cR1": 0.925, "cR2": 0.15})

    @classmethod
    def unconfined_concrete(cls, name: str, fc: float, eps_c0: float = 0.002, eps_cu: float = 0.005,
                            ft_ratio: float = 0.0) -> "NonlinearMaterial":
        """Cover concrete: Kent-Park parabola to fc at eps_c0, linear to 0.2 fc at eps_cu
        (Concrete02 with optional tension ft = ft_ratio * fc)."""
        fc = abs(fc)
        Ec = 2 * fc / eps_c0
        p = {"fpc": -fc, "epsc0": -eps_c0, "fpcu": -0.2 * fc, "epscu": -eps_cu, "lam": 0.1,
             "ft": ft_ratio * fc, "Ets": 0.1 * Ec}
        return cls(name, "Concrete02", p)

    @classmethod
    def confined_concrete_mander(cls, name: str, fc: float, fyh: float, rho_s: float, ke: float = 0.75,
                                 eps_c0: float = 0.002, eps_su: float = 0.09, Ec: Optional[float] = None,
                                 ft_ratio: float = 0.0) -> "NonlinearMaterial":
        """Confined core concrete from Mander, Priestley & Park (1988), fitted to the
        Concrete02 envelope: peak (f'cc, eps_cc), linear softening to the Mander stress at
        the ultimate strain eps_cu = 0.004 + 1.4 rho_s fyh eps_su / f'cc.
        ``fc``/``fyh`` in model stress units, ``rho_s`` volumetric ratio of transverse steel."""
        fco = abs(fc)
        fl = 0.5 * ke * rho_s * fyh
        fcc = fco * (-1.254 + 2.254 * math.sqrt(1 + 7.94 * fl / fco) - 2 * fl / fco)
        ecc = eps_c0 * (1 + 5 * (fcc / fco - 1))
        ecu = 0.004 + 1.4 * rho_s * fyh * eps_su / fcc
        Ec = Ec if Ec is not None else 2 * fco / eps_c0
        Esec = fcc / ecc
        r = Ec / (Ec - Esec) if Ec > Esec else 10.0
        x = ecu / ecc
        fcu = fcc * x * r / (r - 1 + x ** r)
        ecu = max(ecu, 1.05 * ecc)
        # unloading ratio: keep the Concrete02 reloading focus point on the tension side
        # (eps_r >= 0), otherwise unloading from the envelope is discontinuous
        Ec0 = 2 * fcc / ecc
        lam = min(max(0.1, 1.1 * fcu / (Ec0 * ecu)), 0.9)
        p = {"fpc": -fcc, "epsc0": -ecc, "fpcu": -fcu, "epscu": -ecu, "lam": lam,
             "ft": ft_ratio * fco, "Ets": 0.1 * 2 * fcc / ecc}
        return cls(name, "Concrete02", p, notes=f"Mander: f'cc={fcc:.4g}, ecc={ecc:.4g}, ecu={ecu:.4g}")

    @classmethod
    def mander_concrete(cls, name: str, fc: float, fyh: float, rho_s: float, ke: float = 0.75, Ec: Optional[float] = None,
                        eps_c0: float = 0.002, eps_su: float = 0.09, ft_ratio: float = 0.0) -> "NonlinearMaterial":
        """Confined core concrete, Mander, Priestley & Park (1988), with its own (Popovics)
        curve - engine type ConcreteMander: the initial stiffness is ``Ec`` (default
        2 fc / eps_c0), the peak (f'cc, eps_cc), the ultimate strain
        eps_cu = 0.004 + 1.4 rho_s fyh eps_su / f'cc (the first hoop fractures).
        ``fc`` / ``fyh`` / ``Ec`` in model stress units, ``rho_s`` the volumetric ratio of
        the transverse steel, ``ke`` the confinement effectiveness."""
        fco = abs(fc)
        fl = 0.5 * ke * rho_s * fyh
        fcc = fco * (-1.254 + 2.254 * math.sqrt(1 + 7.94 * fl / fco) - 2 * fl / fco)
        ecc = eps_c0 * (1 + 5 * (fcc / fco - 1))
        ecu = max(0.004 + 1.4 * rho_s * fyh * eps_su / fcc, 1.05 * ecc)
        Ec = abs(Ec) if Ec else 2 * fco / eps_c0
        Ec = max(Ec, 1.02 * fcc / ecc)
        r = Ec / (Ec - fcc / ecc)
        x = ecu / ecc
        fcu = fcc * x * r / (r - 1 + x ** r)
        lam = min(max(0.1, 1.1 * fcu / (Ec * ecu)), 0.9)  # (the reloading focus point in tension)
        p = {"fpc": -fcc, "epsc0": -ecc, "epscu": -ecu, "Ec": Ec, "lam": lam, "ft": ft_ratio * fco, "Ets": 0.1 * Ec}
        return cls(name, "ConcreteMander", p, notes=f"Mander: f'cc={fcc:.4g}, ecc={ecc:.4g}, ecu={ecu:.4g}")

    @classmethod
    def bilinear_steel(cls, name: str, fy: float, E: float, b: float = 0.01) -> "NonlinearMaterial":
        return cls(name, "Steel01", {"Fy": fy, "E0": E, "b": b})


@dataclass
class FiberSectionDef:
    """Fiber section.  ``shape``: RCRectangle | RCCircle | SteelI | SteelBox | SteelPipe | Custom.

    Dimensions default to those of ``frame_section`` (an elastic
    :class:`~structstudio.model.FrameSection`); ``cover`` is measured to the
    longitudinal bar centres.  Custom sections list ``fibers`` as
    ``[y (local 2), z (local 3), area, material]``."""

    name: str
    shape: str = "RCRectangle"
    frame_section: Optional[str] = None
    depth: Optional[float] = q("length", None)  # local 2 (CSI t3)
    width: Optional[float] = q("length", None)  # local 3 (CSI t2)
    diameter: Optional[float] = q("length", None)
    tf: Optional[float] = q("length", None)
    tw: Optional[float] = q("length", None)
    cover: float = q("length", 0.05)
    core_material: Optional[str] = None
    cover_material: Optional[str] = None
    steel_material: Optional[str] = None  # rebar, or the steel of steel shapes
    n_top: int = 0
    n_bottom: int = 0
    n_side: int = 0
    n_bars: int = 0  # circular sections
    bar_area: float = q("area", 0.0)
    side_bar_area: Optional[float] = q("area", None)
    mesh: Tuple[int, int] = (12, 6)
    fibers: List[list] = field(default_factory=list)
    GJ: Optional[float] = q("flexural_rigidity", None)  # None: G J of the elastic frame section

    def convert_units(self, src, dst) -> "FiberSectionDef":
        L = src.factor("length") / dst.factor("length")
        out = dataclasses.replace(
            self,
            depth=None if self.depth is None else self.depth * L, width=None if self.width is None else self.width * L,
            diameter=None if self.diameter is None else self.diameter * L,
            tf=None if self.tf is None else self.tf * L, tw=None if self.tw is None else self.tw * L,
            cover=self.cover * L, bar_area=self.bar_area * L * L,
            side_bar_area=None if self.side_bar_area is None else self.side_bar_area * L * L,
            fibers=[[y * L, z * L, a * L * L, m] for y, z, a, m in self.fibers],
            GJ=_conv(self.GJ, "flexural_rigidity", src, dst))
        return out


@dataclass
class FrameNonlinearProperty:
    """Distributed plasticity of a frame object.

    ``formulation``: ForceBased | DispBased; ``integration``: Lobatto | Legendre |
    Radau | HingeRadau (plastic hinge integration with lengths ``hinge_length_i/j``
    and an elastic interior using the frame's elastic section)."""

    name: str
    section: str
    formulation: str = "ForceBased"
    integration: str = "Lobatto"
    n_points: int = 5
    hinge_length_i: float = q("length", 0.0)
    hinge_length_j: float = q("length", 0.0)
    section_j: Optional[str] = None  # HingeRadau: different section at end J
    max_iterations: int = 10


# (23 Dec 2026) the interacting P-M hinge types (HingeProperty.dof)
INTERACTING_DOFS = ("P-M2", "P-M3", "M2-M3", "IPMM", "PARS", "PARC")
# (24 Dec 2026) the parametric P-M2-M3 hinges (steel, concrete): HingeProperty.par


@dataclass
class HingeProperty:
    """CSI-style hinge property.

    ``points``: backbone B, C, D, E as (plastic deformation, force) on the
    positive side (B normally (0, yield force)); ``points_neg`` for an
    unsymmetric hinge (magnitudes).  When ``force_sf`` / ``deformation_sf`` are
    non-zero the points are normalised (CSI "Moment/SF", "Rotation/SF").
    ``acceptance``: (IO, LS, CP) plastic deformations in the same normalisation.
    ``dof``: M3 | M2 | P.  The hinge is rigid-plastic like CSI hinges: its
    elastic stiffness is ``rigid_factor`` times the member's 6EI/L (EA/L for P).
    Load drops (C-D, after E) are vertical in static cases with
    ``hinge_unloading = "Redistribute"`` (CSI behaviour, released at a fixed
    control displacement) and get a finite slope (``drop_regularisation``) in
    time history and in "Regularised" static cases.
    ``auto``: ASCE41-SteelBeam | ASCE41-RCBeam (points from the section, see
    :mod:`structstudio.engine.nonlinear.hinges`)."""

    name: str
    dof: str = "M3"
    points: List[Tuple[float, float]] = field(default_factory=list)
    points_neg: Optional[List[Tuple[float, float]]] = None
    force_sf: float = 0.0
    deformation_sf: float = 0.0
    acceptance: Optional[Tuple[float, float, float]] = None
    acceptance_neg: Optional[Tuple[float, float, float]] = None
    hysteresis: str = "Kinematic"  # Kinematic | Takeda | Elastic | Pivot-like via Hysteretic
    drop_after_e: bool = True
    residual: float = 0.0
    rigid_factor: float = 1000.0
    # load drops (C-D, after E) are regularised to a slope of k_member / drop_regularisation
    # in time history and in static cases with hinge_unloading = "Regularised"; static
    # cases with "Redistribute" (default) drop vertically as in CSI
    drop_regularisation: float = 10.0
    auto: Optional[str] = None
    auto_params: Dict[str, float] = field(default_factory=dict)
    # dof = "PMM": fiber P-M2-M3 hinge (CSI "fiber P-M2-M3"): the member becomes a
    # force-based element with plastic-hinge integration (Scott & Fenves 2006) using
    # ``fiber_section`` over ``hinge_length`` (0: half the section depth t3)
    fiber_section: Optional[str] = None
    hinge_length: float = q("length", 0.0)
    # (21 Dec 2026) the fiber section from the member it is assigned to (a concrete column: its
    # section and bars) instead of a fiber section defined apart
    fiber_from_member: bool = False
    # (23 Dec 2026) the fibers typed one by one, in the property itself: [coordinate 2, coordinate 3 (of the section's
    # local axes, from the member's axis), area, material] - a material of the project (its nonlinear curve, else as a
    # fiber hinge from the member takes it) or a nonlinear material
    fibers: List[list] = field(default_factory=list)
    # (22 Dec 2026) the hinge length by a rule from the member's bars (fiber_from_member only):
    # "" - hinge_length as typed (0: half the depth); "PP1992" - Paulay & Priestley 1992 Eq. 3.60;
    # "PCK2007" - Priestley, Calvi & Kowalsky 2007 Eq. 4.30, 4.31. LC (critical section to the point
    # of contraflexure) = lc_ratio x the member's length; fye = fye_ratio x the bars' fy (PCK 2007)
    hinge_length_rule: str = ""
    lc_ratio: float = 0.5
    fye_ratio: float = 1.0
    # (20 Dec 2026) made by the program (Assign > Frame > Hinges > Auto): how - its source and
    # values; "" typed by the user
    generated: str = ""
    # (20 Dec 2026, owner) taken from a standard's table in Define > Nonlinear Hinges > Frame Hinges:
    # the standard, the member and the row's parameters (design.hinges_dpt1303.table_values);
    # {} typed by the user
    table: Dict[str, Any] = field(default_factory=dict)
    # (20 Dec 2026, ETABS parity) the yield force from the member it is assigned to (its bars):
    # the curve is then in My of each hinge, worked out when the analysis model is built
    # (``force_sf`` not used); only for a table hinge of a concrete member
    yield_from_member: bool = False
    # scale factors of the negative side (0: those of the positive side)
    force_sf_neg: float = 0.0
    deformation_sf_neg: float = 0.0
    # names of the backbone points (the default B C D E; with extra points between B-C and
    # C-D, e.g. B BC C CD D E): the state A-B ... >E is read at B, C, D, E
    point_labels: Optional[List[str]] = None
    # "ductile" (deformation controlled) or "brittle" (force controlled: rigid up to the
    # maximum force - ``max_force_ratio`` of the yield force ``force_sf``, or ``max_force`` when
    # given; then it loses all its force if ``lose_at_max``, else stays elastic); acceptance
    # (IO, LS, CP) as force / maximum force
    behavior: str = "ductile"
    max_force_ratio: float = 1.0
    max_force_ratio_neg: float = 0.0
    max_force: float = 0.0
    max_force_neg: float = 0.0
    lose_at_max: bool = False
    # (23 Dec 2026) force controlled, the strength from the member: the lower bound a standard gives such an action
    # (ASCE 41-17 7.5.1.3, AISC 342-22 C2.3b, C3.3b: nominal strengths of the specified fy and f'c, not Fye) - for
    # interacting hinges ``max_force_ratio`` is the capacity factor on the whole surface
    lower_bound: bool = False
    # (21 Dec 2026) an M2 / M3 hinge of a concrete column: its yield moment follows the axial force
    # while the structure is pushed (P-M interaction, isotropic - as ETABS's P-M hinges): the curve
    # times Mn(P) / Mn(P_ref), Mn from the member's section and bars; P_ref the axial force the curve
    # is for - a table hinge: P/(Ag f'c) of its row; else ``pm_p_ref`` (compression +)
    pm_interaction: bool = False
    pm_p_ref: float = q("force", 0.0)
    pm_strength: Tuple[float, float] = (1.0, 1.0)  # (f'c, fy) factors of the section (Auto: expected)
    # (21 Dec 2026) how Auto made it - {standard, member, primary, factors, EN options} - for the
    # Performance Check (the member's shear capacity by the same standard); {} typed
    source_info: Dict[str, Any] = field(default_factory=dict)
    # (23 Dec 2026, ETABS's Hinge Property Data) the curve's type: "" Moment-Rotation / Force-Displacement;
    # "curvature" Moment-Curvature (M2, M3: rotation = curvature x hinge length); "strain" Stress-Strain (P,
    # V2, V3: force = stress x the section's area (A, As2, As3), displacement = strain x hinge length).  The
    # hinge length: ``curve_length_rel`` x the frame's length when ``curve_length_relative`` else
    # ``curve_length_abs``
    curve_kind: str = ""
    curve_length_rel: float = 0.1
    curve_length_abs: float = q("length", 0.0)
    curve_length_relative: bool = True
    # (22 Dec 2026, Codex P0-02) what a relative hinge length is of: "clear" the member's clear length (between its end
    # offsets); "joints" its length joint to joint (files before schema 2.15, as they were analysed)
    curve_length_of: str = "clear"
    # (23 Dec 2026) ETABS "Use Yield Rotation / Displacement (Steel Objects Only)": the deformation SF is the
    # member's yield deformation, My / (6 E I / L) for M2 and M3 (ASCE 41-13 Eq. 9-1, P = 0), Py / (E A / L)
    # for P; ``yield_from_member`` is ETABS's "Use Yield Moment / Force" (steel: Z fy, A fy; concrete: the
    # section and its bars)
    use_yield_deformation: bool = False
    # (23 Dec 2026) expected / specified yield of steel for Use Yield when the material has no Fye (ETABS takes
    # the material's Fye; a material's Fye, when given, is used instead of fy x this)
    yield_factor: float = 1.0
    # (23 Dec 2026) Use Yield Force of a steel P hinge on its compression side: "" A Fye as tension;
    # "buckling" the expected buckling strength (FEMA 273 5.5.2.3: as columns, AISC E3 with phi 1, Fye, K 1 and
    # the frame's length), the deformation SF then Pcr / (E A / L)
    compression_yield: str = ""
    # (22 Dec 2026) the effective length factor K (both axes, over the frame's length) of that buckling
    # strength - also the Parametric Steel hinge's "Compression: Pcr" (Codex E1)
    buckling_k: float = 1.0
    # (23 Dec 2026) the hysteresis's parameters (CSI Analysis Reference Manual): "BRB Hardening": h, x2, x4, a
    # for each side (h_pos ... a_neg); "Concrete": f.  Unitless (x2, x4 are multiples of the deformation SF)
    hyst_params: Dict[str, float] = field(default_factory=dict)
    # (23 Dec 2026) ETABS "Show Acceptance Criteria on Plot" (the window's plot only)
    show_acceptance: bool = True
    # (23 Dec 2026) interacting P-M hinges (dof "P-M2", "P-M3", "M2-M3", "IPMM" - ETABS's Interacting P-M2,
    # P-M3, M2-M3, P-M2-M3; CSI Analysis Reference Manual, Isotropic P-M2-M3 Hinge): the interaction surface
    # ``pm_surface`` - "AISC H1" (H1-1a/b, phi 1), "ASCE 41-13 Eq 9-4" (one P-M plane), "AISC 342-22" (Eq.
    # C3-4), "ASCE 41-17 Eq 9-7" (about each axis, straight between them: Eq. 9-10, 9-11 with m 1), "By material"
    # (ACI 318 on a concrete member, AISC 342-22 on a steel one, its own strengths), "Section plastic" (the steel
    # section's fully plastic surface), "ACI 318 phi 1" (the
    # member's section and bars) or "User" (``pm_user_surface``: curves of (P, M2, M3), tension +); the
    # strengths from each member (``yield_from_member``: steel A Fye, Z Fye) or typed ``pm_strengths`` (Pc,
    # Pt, M2, M3 - all positive); ``pm_curves``: [{"P" (tension +), "angle" (deg, 0 = +M2, 90 = +M3),
    # "points" [(rotation / SF, M / My) B first], "acceptance" (IO, LS, CP) or None}] - all with as many
    # points; none given: one curve of ``points`` / ``acceptance``; ``pm_axial_hardening``: the surface grows
    # or shrinks in P too (else in M2, M3 only)
    pm_surface: str = "AISC H1"
    pm_user_surface: List[List[Tuple[float, float, float]]] = field(default_factory=list)
    pm_strengths: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    pm_curves: List[Dict[str, Any]] = field(default_factory=list)
    pm_axial_hardening: bool = True
    # (24 Dec 2026) parametric P-M2-M3 hinge (dof "PARS" steel / "PARC" concrete; CSI Technical Note and ETABS
    # Help - engine.nonlinear.pmm_hinge.ParametricHinge): the shape, curve, strength loss, cyclic degradation and
    # capacity values (PARAM_DEFAULTS' keys) and the typed scale factors sf_Pt, sf_Pc, sf_M2, sf_M3 (force,
    # moment) and dsf_Pt, dsf_Pc (length), dsf_M2, dsf_M3 (rad) - used unless taken from the member
    par: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_interacting(self) -> bool:
        return self.dof.upper() in INTERACTING_DOFS

    @property
    def is_pmm(self) -> bool:
        return self.dof.upper().replace("-", "") in ("PMM", "PM2M3", "FIBER", "FPM3")

    def _quantities(self):
        if self.curve_kind == "strain":
            return "stress", None
        if self.dof.upper() in ("P", "V2", "V3"):
            return "force", "length"
        if self.curve_kind == "curvature":
            return "moment", "inverse_length"
        return "moment", None

    def convert_units(self, src, dst) -> "HingeProperty":
        out = self._convert_points(src, dst)
        for name in ("table", "par"):  # (forces typed for the standard's table row: design.hinge_limits.INPUTS)
            d = getattr(out, name) or {}
            if d.get("inputs"):
                out = dataclasses.replace(out, **{name: dict(d, inputs={
                    k: _conv(v, "force", src, dst) if k in ("P", "V", "NUD") and not isinstance(v, str) else v for k, v in d["inputs"].items()})})
        k = src.factor("length") / dst.factor("length")
        return dataclasses.replace(out, hinge_length=_conv(self.hinge_length, "length", src, dst),
                                   fibers=[[y * k, z * k, a * k * k, m] for y, z, a, m in self.fibers],
                                   pm_p_ref=_conv(self.pm_p_ref, "force", src, dst),
                                   curve_length_abs=_conv(self.curve_length_abs, "length", src, dst))

    def _convert_points(self, src, dst) -> "HingeProperty":
        if self.is_pmm:
            return self
        if self.is_interacting:
            Pc, Pt, M2, M3 = self.pm_strengths
            return dataclasses.replace(
                self, deformation_sf=_conv(self.deformation_sf, "inverse_length", src, dst)
                if self.curve_kind == "curvature" and self.dof.upper() not in ("PARS", "PARC") else self.deformation_sf,
                pm_strengths=(_conv(Pc, "force", src, dst), _conv(Pt, "force", src, dst),
                                    _conv(M2, "moment", src, dst), _conv(M3, "moment", src, dst)),
                pm_user_surface=[[(_conv(a, "force", src, dst), _conv(b, "moment", src, dst),
                                   _conv(c, "moment", src, dst)) for a, b, c in cv] for cv in self.pm_user_surface],
                pm_curves=[dict(c, P=_conv(c.get("P", 0.0), "force", src, dst)) for c in self.pm_curves],
                # (22 Dec 2026) curvature scale factors: 1 / length
                par={k: (_conv(v, _PAR_QUANTITY[k], src, dst) if k in _PAR_QUANTITY else
                         _conv(v, "inverse_length", src, dst) if k in ("dsf_M2", "dsf_M3") and self.curve_kind == "curvature"
                         else v)
                     for k, v in self.par.items()})
        fq, dq = self._quantities()
        normalized = bool(self.force_sf)
        extra = dict(force_sf_neg=_conv(self.force_sf_neg, fq, src, dst),
                     deformation_sf_neg=_conv(self.deformation_sf_neg, dq, src, dst),
                     max_force=_conv(self.max_force, fq, src, dst), max_force_neg=_conv(self.max_force_neg, fq, src, dst))
        if normalized:
            return dataclasses.replace(self, force_sf=_conv(self.force_sf, fq, src, dst),
                                       deformation_sf=_conv(self.deformation_sf, dq, src, dst),
                                       auto_params=_conv_auto(self.auto_params, src, dst), **extra)

        def cp(pts):
            if pts is None:
                return None
            return [(_conv(d, dq, src, dst), _conv(f, fq, src, dst)) for d, f in pts]

        def ca(a):
            return None if a is None else tuple(_conv(v, dq, src, dst) for v in a)

        if self.behavior == "brittle":  # (acceptance as force ratios: no unit)
            ca = (lambda a: a)  # noqa: E731
        return dataclasses.replace(self, points=cp(self.points), points_neg=cp(self.points_neg),
                                   acceptance=ca(self.acceptance), acceptance_neg=ca(self.acceptance_neg),
                                   auto_params=_conv_auto(self.auto_params, src, dst), **extra)


_PAR_QUANTITY = {"P_fixed": "force", "sf_Pt": "force", "sf_Pc": "force", "sf_M2": "moment", "sf_M3": "moment", "dsf_Pt": "length",
                 "dsf_Pc": "length", "stiff_P": "force", "capPU": "force", "capPL": "force", "capVU": "force", "capVL": "force"}
_AUTO_QUANTITY = {"fy": "stress", "fc": "stress", "My": "moment", "Py": "force", "V": "force", "d": "length"}


def _conv_auto(p, src, dst):
    return {k: _conv(v, _AUTO_QUANTITY.get(k), src, dst) for k, v in p.items()}


HINGE_LOCATIONS = ("relative", "from_i", "from_j")


def read_older_hinges(model) -> List[str]:
    """A file of before schema 2.15 (22 Dec 2026): what of its hinges is kept as it was, and what is analysed another way
    now - to be told when it is opened."""
    out, kept = [], []
    for p in model.hinge_properties.values():
        if (p.curve_kind or "") and p.curve_length_relative:
            p.curve_length_of = "joints"
            kept.append(p.name)
    inside, face = [], []
    for f in model.frames.values():
        if f.hinge_negative_stiffness == 0.1:
            f.hinge_negative_stiffness = None
        if any(1e-9 < float(h.relative_distance) < 1.0 - 1e-9 for h in f.hinges or ()):
            inside.append(f.name)
        elif f.hinges and (model.frame_auto_end_offsets(f) or f.end_offset_i or f.end_offset_j) and \
                model.frame_rigid_factor(f) < 1.0:
            face.append(f.name)

    def names(x):
        return ", ".join(x[:6]) + (" ..." if len(x) > 6 else "")
    if inside:
        out.append(f"{len(inside)} frame(s) have hinges between their ends: now analysed where they are (before: at the "
                   f"nearest element end) - results differ from earlier versions: {names(inside)}")
    if face:
        out.append(f"{len(face)} frame(s) have hinges at an end offset that is not all rigid: now at its face - results may "
                   f"differ a little from earlier versions: {names(face)}")
    if kept:
        out.append(f"Relative hinge length of the length joint to joint kept in {names(kept)}: untick Joint to joint in "
                   "the property for the clear length")
    return out


def read_older_force_hinges(model) -> List[str]:
    """A file of before schema 2.16 (23 Dec 2026): its force-controlled hinges whose results were wrong, to be told when it
    is opened - with Isotropic and Takeda they failed in the first step (Takeda, staying elastic: far over the strength),
    with Pivot at half the strength; with any that loses its force: reported as failed (>E, >CP) from the first step on, and in a time history
    one side held again after the other had failed."""
    used = {h.property for f in model.frames.values() for h in f.hinges or ()}
    bad = [p.name for p in model.hinge_properties.values() if p.name in used and p.behavior == "brittle" and not p.auto and
           ((p.hysteresis or "").lower() in ("isotropic", "takeda", "pivot") or p.lose_at_max)]
    if not bad:
        return []
    return [f"Force-controlled hinges were wrong in earlier versions - run the analysis again: {', '.join(bad[:6])}"
            + (" ..." if len(bad) > 6 else "")]


def read_older_after_e(model) -> List[str]:
    """A file of before schema 2.17 (23 Dec 2026): its hinges that keep their force after E on a sloping last segment - held
    flat before, extended now as the property says; to be told when it is opened."""
    used = {h.property for f in model.frames.values() if not f.hinge_no_drop for h in f.hinges or ()}

    def sloping(points):
        return len(points or ()) > 1 and points[-1][0] > points[-2][0] and abs(points[-1][1] - points[-2][1]) > 1e-9
    bad = [p.name for p in model.hinge_properties.values() if p.name in used and not p.drop_after_e and p.behavior != "brittle"
           and not p.table and any(map(sloping, [p.points, p.points_neg, *(c.get("points") for c in p.pm_curves)]))]
    return [f"After point E the last segment of the curve goes on now (before: flat) - run the analysis again: "
            f"{', '.join(bad[:6])}" + (" ..." if len(bad) > 6 else "")] if bad else []


def read_older_solutions(model) -> List[str]:
    """A file of before schema 2.18 (23 Dec 2026, Codex's comparison): the cases whose results change though nothing in the
    file does, to be told when it is opened."""
    used = {}
    for f in model.frames.values():
        for h in f.hinges or ():
            if h.property in model.hinge_properties:
                used[h.property] = model.hinge_properties[h.property]

    def names(x):
        return ", ".join(x[:6]) + (" ..." if len(x) > 6 else "")
    out = []
    fibers = [n for n, p in used.items() if p.is_pmm]
    if fibers:
        out.append("Fiber hinges now act over their whole length and their members deform in shear too - run the analysis "
                   f"again: {names(fibers)}")
    round_ = [n for n, p in used.items() if (p.par or {}).get("surf_symmetry") == "circular" and p.pm_user_surface
              and len({float(v) for v in (p.par or {}).get("surf_sf") or (1.0, 1.0, 1.0)}) > 1
              and float(p.par["surf_sf"][1]) != float(p.par["surf_sf"][2])]
    if round_:
        out.append(f"Circular surfaces with unlike factors on M2 and M3 are ellipses now - run the analysis again: {names(round_)}")
    brittle = any(p.behavior == "brittle" or p.lower_bound for p in used.values())
    damping = getattr(model.options, "hinge_damping", "") or ""
    th = [c.name for c in model.load_cases.values() if type(c).__name__ == "TimeHistoryCase" and used
          and (c.nonlinear or "fna" in c.method.lower())
          and (brittle or "fna" not in c.method.lower() and c.damping == "Rayleigh"
               and (damping in ("tangent", "mixed") or not damping and c.rayleigh_stiffness != "initial"))]
    if th:
        out.append("Time histories now follow a hinge's change of stiffness and its break within the step - run the analysis "
                   f"again: {names(th)}")
    past = [c.name for c in model.load_cases.values() if isinstance(c, NonlinearStaticCase) and c.control == "Displacement"
            and c.target_displacement and used]
    if past:
        out.append(f"Pushovers now end at their target displacement (some ran past it) - run the analysis again: {names(past)}")
    return out


def read_older_drops(model) -> List[str]:
    """A file of before schema 2.19 (23 Dec 2026, Codex's retest): the members whose interacting hinge stood beside a hinge of one
    component (its signs were read wrong: compression could be taken for tension), and the static cases whose hinges drop in
    strength - let go now where they come to the drop, before at the end of the step."""
    P, out = model.hinge_properties, []
    beside = [n for n, f in model.frames.items()
              if {P[h.property].is_interacting for h in f.hinges or () if h.property in P and not P[h.property].is_pmm} == {True, False}]
    if beside:
        out.append("Interacting P-M hinges beside a shear, torsion or other hinge of the same member could take compression for tension - "
                   f"run the analysis again: {', '.join(beside[:6])}" + (" ..." if len(beside) > 6 else ""))

    def drops(p) -> bool:
        if p.is_pmm:
            return False
        if p.behavior == "brittle":
            return bool(p.lose_at_max)
        pts = [list(p.points or ())] + [list(getattr(p, "points_neg", None) or ())]
        return not pts[0] or bool(p.table) or any(abs(b[1]) < abs(a[1]) for c in pts for a, b in zip(c, c[1:]))
    if not any(h.property in model.hinge_properties and drops(model.hinge_properties[h.property])
               for f in model.frames.values() for h in f.hinges or ()):
        return out
    n = [c.name for c in model.load_cases.values() if isinstance(c, NonlinearStaticCase)
         and str(c.hinge_unloading or "").lower().startswith("redis")]
    return out + (["Pushovers now let a hinge's strength go where it drops, not at the end of the step - run the analysis again: "
            + ", ".join(n[:6]) + (" ..." if len(n) > 6 else "")] if n else [])


def read_older_together(model) -> List[str]:
    """A file of before schema 2.20 (24 Dec 2026, Codex P0-01, P0-02): the frames whose results left something of theirs out -
    hinges beside a fiber hinge or on a fiber member, end releases with a fiber hinge, tension / compression limits with
    hinges - and those of parametric hinges whose energy degradation put off their loss of strength."""
    P = model.hinge_properties
    left, late = [], []
    for n, f in model.frames.items():
        ps = [P[h.property] for h in f.hinges or () if h.property in P]
        fiber = [p for p in ps if p.is_pmm]
        if ps and (fiber and (len(ps) > len(fiber) or any(f.releases_i or ()) or any(f.releases_j or ())) or f.nonlinear
                   or f.tension_limit is not None or f.compression_limit is not None):
            left.append(n)
        if any(p.dof.upper() in ("PARS", "PARC") and (p.par or {}).get("cyclic", "none") != "none" and (
                (p.par or {}).get("loss", "none") != "none" or (p.par or {}).get("limits", "typed") != "typed") for p in ps):
            late.append(n)

    def names(x):
        return ", ".join(x[:6]) + (" ..." if len(x) > 6 else "")
    out = []
    if left:
        out.append("Hinges beside fibers, end releases with fiber hinges, and tension / compression limits with hinges were left out in "
                   f"earlier versions - run the analysis again: {names(left)}")
    if late:
        out.append("Parametric hinges with energy degradation lost their strength too late in earlier versions - run the analysis "
                   f"again: {names(late)}")
    return out


def read_older_held(model) -> List[str]:
    """A file of before schema 2.21 (24 Dec 2026, Codex P1-3): the pushovers with hinges whose drop of strength was not taken where
    their curve has it - a drop at the yield point itself (Isotropic, Takeda, Pivot: gone before the hinge had come to it), any
    drop of a Concrete or Elastic hinge (held to the end of the step)."""
    P, names = model.hinge_properties, []
    for n in dict.fromkeys(h.property for f in model.frames.values() for h in f.hinges or () if h.property in model.hinge_properties):
        p, rule = P[n], (P[n].hysteresis or "").lower()
        if p.is_pmm or p.is_interacting or p.behavior == "brittle":
            continue
        curves = [c for c in (p.points, p.points_neg) if c]
        if rule in ("concrete", "elastic"):
            hit = not curves or p.drop_after_e or any(abs(b[1]) < abs(a[1]) for c in curves for a, b in zip(c, c[1:]))
        else:
            hit = rule in ("isotropic", "takeda", "pivot") and any(
                len(c) > 1 and abs(c[1][0] - c[0][0]) <= 1e-12 and abs(c[1][1]) < abs(c[0][1]) for c in curves)
        if hit:
            names.append(n)
    if not names or not any(isinstance(c, NonlinearStaticCase) and str(c.hinge_unloading or "").lower().startswith("redis")
                            for c in model.load_cases.values()):
        return []
    return ["Pushovers lost these hinges' strength too early or too late in earlier versions - run the analysis again: "
            + ", ".join(names[:6]) + (" ..." if len(names) > 6 else "")]


def read_older_loops(model) -> List[str]:
    """A file of before schema 2.23 (24 Dec 2026): the hinges whose loops are followed another way now, where a case can turn them
    back - Pivot; Concrete with an energy factor above 0; Degrading; BRB Hardening by the accumulated deformation; Kinematic, BRB
    Hardening and Degrading with sides that harden over unlike numbers of points - and the cases controlled by a rotation, whose
    target a change of the model's units took for a length; the Auto hinges made with no gravity force."""
    P, names = model.hinge_properties, []

    def rises(pts):
        n = 0
        for a, b in zip(pts, pts[1:]):
            if abs(b[1]) < abs(a[1]):
                break
            n += 1
        return n
    for n in dict.fromkeys(h.property for f in model.frames.values() for h in f.hinges or () if h.property in P):
        p, rule, hp = P[n], (P[n].hysteresis or "").lower(), P[n].hyst_params or {}
        if p.is_pmm or p.is_interacting or p.behavior == "brittle":
            continue
        accumulated = any(float(hp.get(k) or 0.0) > 0.0 for k in ("a_pos", "a_neg"))
        unlike = bool(p.points_neg) and rises(p.points) != rises(p.points_neg)
        if rule in ("pivot", "degrading") or rule == "concrete" and float(hp.get("f") or 0.0) > 0.0 \
                or rule == "brb hardening" and accumulated or rule in ("kinematic", "brb hardening") and unlike:
            names.append(n)
    cases = [c for c in model.load_cases.values() if isinstance(c, NonlinearStaticCase)]
    back = any(c.initial_case and str(c.control).lower().startswith("disp") for c in cases) or \
        any(type(c).__name__ == "TimeHistoryCase" for c in model.load_cases.values())
    out = []
    if names and back:
        out.append("The loops of these hinges were not followed right in earlier versions - run the analysis again: "
                   + ", ".join(names[:6]) + (" ..." if len(names) > 6 else ""))
    turned = [c.name for c in cases if str(c.control).lower().startswith("disp") and c.field_quantity("target_displacement")]
    if turned:
        out.append("Check the target rotation (rad) of these cases: earlier versions scaled it when the model's length unit was changed: "
                   + ", ".join(turned[:6]) + (" ..." if len(turned) > 6 else ""))
    # (25 Dec 2026) made by Auto Hinges with the gravity forces taken as 0: a model with a load combination was not analysed for them
    none = [n for n, p in P.items() if model.load_combinations and (
        "Vgravity taken as 0" in (p.generated or "") or "P 0.0 kN (gravity" in (p.generated or ""))]
    if none:
        out.append("Auto Hinges made with no gravity force (P or V taken as 0) by an earlier version - make them again: "
                   + ", ".join(none[:6]) + (" ..." if len(none) > 6 else ""))
    return out


def read_older_beam_rows(model) -> List[str]:
    """A file of before schema 2.24 (25 Dec 2026): the hinges of concrete beams with each member's row of ASCE 41-17 Table 10-7 (or
    a section analysis held to it).  V there is Vgravity + (Mn+ + Mn-) / clear span; the gravity part was left out, and the
    row of end I - its bars and stirrups - was used at J too."""
    from ..design.hinges_dpt1303 import MEMBER_STANDARDS
    names = []
    for f in model.frames.values():
        sec = model.frame_sections.get(f.section)
        mat = model.materials.get(sec.material) if sec is not None else None
        if f.type != "Beam" or mat is None or not mat.fc:
            continue
        for h in f.hinges or ():
            p = model.hinge_properties.get(h.property)
            if p is not None and not p.is_pmm and (p.table or {}).get("standard") in MEMBER_STANDARDS and h.property not in names:
                names.append(h.property)
    if not names:
        return []
    return ["The gravity shear was left out of V for these concrete beam hinges, and end J took the bars of end I, in earlier "
            "versions - run the analysis again: " + ", ".join(names[:6]) + (" ..." if len(names) > 6 else "")]


@dataclass
class FrameHingeAssignment:
    """A hinge on a frame (Assign > Frame > Hinges).  22 Dec 2026 (Codex's ETABS 21.1 check: ETABS
    places a hinge relative to the clear length or at a distance from the I- or J-end offset, and
    keeps both what was typed and where it falls): ``location`` "relative" - ``relative_distance``
    along the clear length (between the end offsets; 0 = the face at I, 1 = at J); "from_i" /
    "from_j" - ``distance`` (length) from the I- / J-end offset face, ``relative_distance`` then
    the place it gave on this frame when assigned (recomputed from ``distance`` at analysis)."""
    property: str
    relative_distance: float = 0.0
    location: str = "relative"
    distance: float = q("length", 0.0)
    # (22 Dec 2026, owner: Define holds the rule, Assign what is of the member) typed for this frame in place of what the
    # program works out for a property with each member's own values: design.hinge_limits.INPUTS
    inputs: Dict[str, Any] = field(default_factory=dict)

    def convert_units(self, src, dst) -> "FrameHingeAssignment":
        out = convert_tagged(self, src, dst)
        return dataclasses.replace(out, inputs={k: _conv(v, "force", src, dst) if k in ("P", "V", "NUD") and not isinstance(v, str) else v
                                                for k, v in (self.inputs or {}).items()})


@dataclass
class WallHinge:
    """A wall hinge on a wall area (Assign > Wall > Wall Hinge; 22 Dec 2026).

    ``kind`` "Fiber" (the default; as a vertical shear wall hinge with an auto fiber P-M3 hinge):
    the wall object's in-plane vertical and shear behaviour is an equivalent frame on the wall's
    centre line from the middle of its bottom edge to the middle of its top edge (the edges
    kept straight), a force-based fiber member with fiber sections of the whole wall over a
    plastic hinge length ``hinge_length`` at each end (0: ASCE 41-17 10.7.2.2, 0.5 x the wall
    length but not over the wall's height) and the elastic wall between; the shell keeps the
    horizontal membrane stress and the out-of-plane behaviour.  The object is one element (not
    meshed).  ``kind`` "Layered": every element's membrane takes its vertical stress by the
    curves, sampled at 2 x 2 points (a layered membrane with directional components).  ``kind``
    "PM3" (22 Dec 2026): the same equivalent frame, elastic (the wall section's stiffness and
    modifiers) with a rigid-plastic M3 hinge at each end whose curve is ASCE 41-17 Fig. 10-1(a) with
    a, b, c of Table 10-19 (i) and whose yield moment follows the axial force (the P-M interaction
    of the wall's section and bars, ACI rectangular block, the strengths times ``fc_factor`` /
    ``fy_factor``: expected / specified).

    The bars: the wall's own (``Area.wall_rebar``, Detailing > Add/Edit Wall Rebar; 2026-12-22) -
    the vertical web bars and the boundary bars at the ends; the fields ``bar_material`` ...
    ``end_length`` here are those of files of 22 Dec 2026 before that (read when the wall has no
    bars of its own).  The concrete: the wall section's material's nonlinear curve (none:
    unconfined concrete, said).  ``boundary``: the wall's boundary elements for ASCE 41-17 Table
    10-19 - "Confined" (note b: transverse bars over 75 % of ACI 318 and spacing <= 8 db),
    "Partial" (at least 50 % and <= 8 db: 80 % of the confined values) or "Not confined"."""
    kind: str = "Fiber"
    bar_material: str = ""  # (files of 22 Dec 2026 before the walls' own bars)
    bar_size: str = ""
    spacing: float = q("length", 0.2)
    curtains: int = 2
    end_bars: int = 0
    end_bar_size: str = ""
    end_length: float = q("length", 0.0)
    boundary: str = "Not confined"
    hinge_length: float = q("length", 0.0)
    fc_factor: float = 1.0
    fy_factor: float = 1.0
    # (22 Dec 2026) the wall's in-plane shear (P-M3 walls): "Elastic" or "Table 10-20" - a rigid-plastic
    # shear hinge in series, Vn of ACI 318-19 18.10.4.1, ASCE 41-17 Fig. 10-1(b) with Table 10-20 (i)
    shear: str = "Elastic"


# ----------------------------------------------------------------------------
LINK_DOF_TYPES = ("Linear", "Fixed", "Gap", "Hook", "MultiLinearElastic", "MultiLinear", "Wen", "ElasticPP", "Damper")


@dataclass
class LinkDOF:
    """One DOF of a link property.  ``dof``: U1 U2 U3 R1 R2 R3 (link local axes).

    type: Linear (k, c) | Wen (k, yield_force, post_yield_ratio, exponent) |
    MultiLinear (points [(deformation, force)], hysteresis) | Damper (c, exponent) |
    ElasticPP (k, yield_force) | (24 Dec 2026) Fixed (no movement; supports only) | Gap (k once it has closed by
    ``open``: compression only) | Hook (k once it has opened by ``open``: tension only) | MultiLinearElastic
    (points from - to + through 0, no memory).  A DOF left out is not active: free.
    ``k_linear``: the stiffness in linear cases (None: the one at zero deformation)."""

    dof: str = "U1"
    type: str = "Linear"
    k: float = 0.0
    c: float = 0.0
    yield_force: float = 0.0
    post_yield_ratio: float = 0.0
    exponent: float = 1.0
    points: List[Tuple[float, float]] = field(default_factory=list)
    hysteresis: str = "Kinematic"
    open: float = 0.0
    k_linear: Optional[float] = None

    def _q(self):
        rot = self.dof.upper().startswith("R")
        return ("rotational_stiffness" if rot else "translational_stiffness", "moment" if rot else "force",
                None if rot else "length")

    def convert_units(self, src, dst) -> "LinkDOF":
        kq, fq, dq = self._q()
        # damping coefficient: force / velocity^exponent (time is unchanged)
        fr = src.factor(fq) / dst.factor(fq)
        lr = src.factor(dq) / dst.factor(dq) if dq else 1.0
        c = self.c * fr / lr ** (self.exponent if self.type == "Damper" else 1.0)
        return dataclasses.replace(self, k=_conv(self.k, kq, src, dst), c=c, open=_conv(self.open, dq, src, dst),
                                   k_linear=_conv(self.k_linear, kq, src, dst),
                                   yield_force=_conv(self.yield_force, fq, src, dst),
                                   points=[(_conv(d, dq, src, dst), _conv(f, fq, src, dst)) for d, f in self.points])


@dataclass
class LinkProperty:
    """(24 Dec 2026) ``k_matrix`` / ``c_matrix``: the stiffness / damping of the Linear directions coupled, 6 x 6
    symmetric (U1 U2 U3 R1 R2 R3), in place of their own k / c.  On a line / area spring the values are those of
    ``ref_length`` of line / ``ref_area`` of area: a joint takes them times its tributary length / area over it."""
    name: str
    dofs: List[LinkDOF] = field(default_factory=list)
    mass: float = q("mass", 0.0)
    weight: float = q("force", 0.0)
    k_matrix: Optional[List[List[float]]] = None
    c_matrix: Optional[List[List[float]]] = None
    ref_length: float = q("length", 1.0)
    ref_area: float = q("area", 1.0)
    color: Optional[str] = None
    notes: str = ""

    def convert_units(self, src, dst) -> "LinkProperty":
        from .springs import convert_matrix
        out = convert_tagged(self, src, dst)
        out.k_matrix, out.c_matrix = convert_matrix(self.k_matrix, src, dst), convert_matrix(self.c_matrix, src, dst)
        return out


@dataclass
class LinkObject:
    """Link between two points (``point_j``) or from a point to the ground.
    Axis 1 runs from I to J (two-joint links) or along global Z (grounded links);
    axis 2 follows the CSI frame rule; ``angle`` rotates 2-3 about 1."""

    name: str
    point_i: str
    point_j: Optional[str]
    property: str
    angle: float = 0.0


# ----------------------------------------------------------------------------
@dataclass
class NonlinearStaticCase:
    """Nonlinear static case (gravity staging, pushover).

    Loads: ``loads`` (pattern -> scale), ``acceleration_loads`` ("UX" -> scale of
    g, uniform pushover), ``mode_loads`` ((modal case, mode, scale): CSI "Mode"
    load, force pattern M phi; mode 0: the mode of the largest mass ratio in ``monitored_dof``,
    signed to push it the positive way).  ``control`` = "Load" applies the full load in
    ``n_steps``; "Displacement" pushes ``monitored_point`` / ``monitored_dof`` to
    ``target_displacement`` (displacement control, the load is the unknown).
    ``initial_case``: continue from the end of another nonlinear case (its loads
    stay applied)."""

    name: str
    loads: Dict[str, float] = field(default_factory=dict)
    acceleration_loads: Dict[str, float] = field(default_factory=dict)
    mode_loads: List[Tuple[str, int, float]] = field(default_factory=list)
    # (21 Dec 2026, QA H03: chosen from lists in Define > Load Cases, not typed)
    initial_case: Optional[str] = field(default=None, metadata={"choices_from": "load_cases", "optional": True,
                                                                "label": "Start from case"})
    geometric_nonlinearity: str = field(default="PDelta", metadata={"choices": ("None", "PDelta", "Corotational")})
    control: str = field(default="Load", metadata={"choices": ("Load", "Displacement")})
    monitored_point: Optional[str] = None
    monitored_dof: str = field(default="UX", metadata={"choices": ("UX", "UY", "UZ", "RX", "RY", "RZ")})
    target_displacement: float = q("length", 0.0)
    n_steps: int = 10
    max_iterations: int = 25
    tolerance: float = 1e-6
    max_subdivisions: int = 10
    save_steps: str = field(default="Multiple", metadata={"choices": ("Multiple", "Final")})
    stop_on_failure: bool = False  # False: keep the steps that converged, flag the case
    # hinge strength loss (C-D, after E): "Redistribute" = vertical drops as in CSI; a
    # drop is released in sub-steps at a fixed control displacement so the structure
    # sheds the load (vertical step on the capacity curve).  "Regularised" = the drop
    # gets a finite slope of k_member / drop_regularisation (always used in time history)
    hinge_unloading: str = field(default="Redistribute", metadata={"choices": ("Redistribute", "Regularised")})
    type: str = field(default="NonlinearStatic", metadata={"form": False})

    # (24 Dec 2026, Codex X2) the target of a rotation is an angle: it was put in other units as a length
    def field_quantity(self, name: str) -> Optional[str]:
        """What a field measures here, where that is not its class's: "angle" for the target of a rotation; else None."""
        return "angle" if name == "target_displacement" and str(self.monitored_dof).upper().startswith("R") else None

    def convert_units(self, src, dst) -> "NonlinearStaticCase":
        out = convert_tagged(self, src, dst)
        if out is not self and self.field_quantity("target_displacement"):
            out = dataclasses.replace(out, target_displacement=self.target_displacement)
        return out


@dataclass
class TimeHistoryLoad:
    """``type`` = Acceleration: ``name`` is a direction (U1 U2 U3 rotated by
    ``angle``, or UX UY UZ) and ``scale`` an acceleration (model units, e.g. g
    for a function in g); ``type`` = Load: ``name`` is a load pattern and
    ``scale`` a plain multiplier."""

    type: str = "Acceleration"
    name: str = "U1"
    function: str = ""
    scale: float = 1.0
    angle: float = 0.0

    def convert_units(self, src, dst) -> "TimeHistoryLoad":
        if self.type.lower().startswith("acc"):
            return dataclasses.replace(self, scale=_conv(self.scale, "acceleration", src, dst))
        return self


_DI = ("method", ("DirectIntegration",))  # (the rows of direct integration)


@dataclass
class TimeHistoryCase:
    """Linear or nonlinear time history.

    ``method``: DirectIntegration (Newmark / HHT, nonlinear when ``nonlinear``),
    Modal (linear modal superposition, exact for piecewise linear loading,
    needs ``modal_case``) or FNA (fast nonlinear analysis, Wilson: linear
    structure + nonlinear links on a basis of ``max_modes`` eigenvectors of
    ``modal_case`` (12 without one) plus load-dependent Ritz vectors of the
    link and hinge deformations, the loads and the ground motion; frame hinges nonlinear unless Analyze > Analysis
    Model for Nonlinear Hinges says linear).  Damping: ``damping`` = Rayleigh (``damping_ratio``
    at ``damping_periods``, or explicit ``mass_coefficient`` /
    ``stiffness_coefficient``), Modal (constant ``damping_ratio`` on the modes
    of ``modal_case``) or None."""

    # (23 Dec 2026: edited in Define > Load Cases - lists of what there is, and only the rows the method uses)
    name: str
    loads: List[TimeHistoryLoad] = field(default_factory=list)
    method: str = field(default="DirectIntegration", metadata={"choices": ("DirectIntegration", "Modal", "FNA")})
    nonlinear: bool = field(default=True, metadata={"show_if": _DI})
    n_steps: int = field(default=100, metadata={"label": "Steps"})
    dt: float = field(default=0.01, metadata={"label": "Time step (s)"})
    initial_case: Optional[str] = field(default=None, metadata={"choices_from": "load_cases", "optional": True,
                                                                "label": "Start from case",
                                                                "choices_types": ("NonlinearStatic", "TimeHistory"),
                                                                "show_if": ("method", ("DirectIntegration", "FNA"))})
    modal_case: Optional[str] = field(default=None, metadata={"choices_from": "load_cases", "optional": True,
                                                              "choices_types": ("Modal",)})
    damping: str = field(default="Rayleigh", metadata={"choices": ("Rayleigh", "Modal", "None")})
    damping_ratio: float = field(default=0.05, metadata={"show_if": ("damping", ("Rayleigh", "Modal"))})
    damping_periods: Optional[Tuple[float, float]] = field(default=None, metadata={
        "pair": True, "label": "Damping periods T1, T2 (s)", "auto": "first two of the modes", "show_if": ("damping", ("Rayleigh",))})
    mass_coefficient: Optional[float] = field(default=None, metadata={"show_if": ("damping", ("Rayleigh",))})
    stiffness_coefficient: Optional[float] = field(default=None, metadata={"show_if": ("damping", ("Rayleigh",))})
    rayleigh_stiffness: str = field(default="initial", metadata={"choices": ("initial", "committed", "current"),
                                                                 "show_if": (_DI, ("damping", ("Rayleigh",)))})
    integrator: str = field(default="Newmark", metadata={"choices": ("Newmark", "HHT"), "show_if": _DI})
    gamma: float = field(default=0.5, metadata={"label": "Newmark gamma", "show_if": (_DI, ("integrator", ("Newmark",)))})
    beta: float = field(default=0.25, metadata={"label": "Newmark beta", "show_if": (_DI, ("integrator", ("Newmark",)))})
    alpha: float = field(default=1.0, metadata={"label": "HHT alpha (2/3 to 1)", "show_if": (_DI, ("integrator", ("HHT",)))})
    geometric_nonlinearity: str = field(default="PDelta", metadata={"choices": ("None", "PDelta", "Corotational"),
                                                                    "show_if": ("method", ("DirectIntegration", "FNA"))})
    max_iterations: int = field(default=25, metadata={"show_if": ("method", ("DirectIntegration", "FNA"))})
    tolerance: float = field(default=1e-6, metadata={"show_if": ("method", ("DirectIntegration", "FNA"))})
    max_subdivisions: int = field(default=8, metadata={"show_if": ("method", ("DirectIntegration", "FNA"))})
    monitor_points: List[str] = field(default_factory=list, metadata={"form": False})
    save_every: int = field(default=1, metadata={"label": "Save every (steps)"})
    # time step accuracy (direct integration): also run with dt/2 and report the difference of
    # the monitored displacements - converged equilibrium says nothing about the time step error
    dt_check: bool = field(default=False, metadata={"label": "Check with half the time step", "show_if": _DI})
    dt_check_tolerance: float = field(default=0.01, metadata={"show_if": (_DI, ("dt_check", (True,)))})
    type: str = field(default="TimeHistory", metadata={"form": False})


INTEGRATORS = ("Newmark", "HHT")


def integrator_contract(integrator, gamma, beta, alpha):
    """Check the direct integration settings of a time history.

    Returns ``(effective, errors, warnings)``: ``effective`` the integrator and the
    (gamma, beta, alpha) the solver will use, ``errors`` (code, message) pairs that stop
    the case before any solve, ``warnings`` messages about settings that are valid but
    only conditionally stable or that add or remove numerical energy.  The solver is
    displacement based (it divides by beta dt^2), so beta must be > 0 here; that is a
    limit of this implementation, not of the Newmark family (beta = 0, central
    difference, is a valid explicit method in acceleration form)."""
    errors, warnings = [], []
    name = str(integrator).strip()
    key = name.lower().replace("-", "").replace(" ", "")
    if key == "newmark":
        name = "Newmark"
    elif key in ("hht", "hhtalpha", "hilberhughestaylor"):
        name = "HHT"
    else:
        errors.append(("INVALID_INTEGRATOR", f"unknown integrator {integrator!r}: use one of {', '.join(INTEGRATORS)}"))
        return None, errors, warnings
    vals = {"gamma": gamma, "beta": beta, "alpha": alpha}
    bad = [k for k, v in vals.items() if not (isinstance(v, (int, float)) and math.isfinite(v))]
    if bad:
        errors.append(("INVALID_INTEGRATOR_PARAMETER", f"{name}: {', '.join(bad)} must be finite numbers"))
        return None, errors, warnings
    if name == "HHT":
        if not (2.0 / 3.0 - 1e-12 <= alpha <= 1.0 + 1e-12):
            errors.append(("INVALID_INTEGRATOR_PARAMETER", f"HHT: alpha = {alpha:g} is outside the supported range "
                           "[2/3, 1] (alpha = 1 is Newmark average acceleration)"))
            return None, errors, warnings
        g, b = 1.5 - alpha, (2.0 - alpha) ** 2 / 4.0
        if (gamma, beta) not in ((0.5, 0.25), (g, b)):
            warnings.append(f"HHT: gamma and beta are derived from alpha ({g:.6g}, {b:.6g}); the given "
                            f"{gamma:g}, {beta:g} are not used")
        if alpha < 1.0:
            warnings.append(f"HHT alpha = {alpha:g}: numerical (algorithmic) damping of the high modes; energy lost "
                            "this way is not physical damping")
        return ("HHT", g, b, float(alpha)), errors, warnings
    if beta <= 0.0:
        errors.append(("INVALID_INTEGRATOR_PARAMETER", f"Newmark: beta = {beta:g} is not supported (must be > 0; this "
                       "solver is in displacement form and divides by beta dt^2)"))
    if gamma <= 0.0:
        errors.append(("INVALID_INTEGRATOR_PARAMETER", f"Newmark: gamma = {gamma:g} must be > 0"))
    if errors:
        return None, errors, warnings
    if alpha != 1.0:
        warnings.append(f"Newmark: alpha = {alpha:g} is used only by HHT and is ignored")
    if gamma < 0.5:
        warnings.append(f"Newmark gamma = {gamma:g} < 0.5: negative numerical damping, the response can grow "
                        "without a physical cause (unstable)")
    elif gamma > 0.5:
        warnings.append(f"Newmark gamma = {gamma:g} > 0.5: numerical damping (first-order accurate); energy lost "
                        "this way is not physical damping")
    if gamma >= 0.5 and beta < gamma / 2.0:
        wcrit = 1.0 / math.sqrt(gamma / 2.0 - beta)
        warnings.append(f"Newmark beta = {beta:g} < gamma/2: only conditionally stable, needs omega dt <= "
                        f"{wcrit:.4g} for every mode of the model (dt <= {wcrit:.4g} / (2 pi) T_min)")
    return ("Newmark", float(gamma), float(beta), 1.0), errors, warnings


NONLINEAR_TYPES = (NonlinearMaterial, FiberSectionDef, FrameNonlinearProperty, HingeProperty, FrameHingeAssignment,
                   WallHinge, LinkDOF, LinkProperty, LinkObject, NonlinearStaticCase, TimeHistoryLoad, TimeHistoryCase)
