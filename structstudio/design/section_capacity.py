"""(22 Dec 2026, owner: work it out as well, not only from tables) The plastic rotation capacity of a member end from
the moment - curvature analysis of its own section, by M.J.N. Priestley, G.M. Calvi and M.J. Kowalsky, "Displacement-
Based Seismic Design of Structures" (2007), Sections 4.2 and 4.3, read from the page images:

* bars (4.16 - 4.18): Es eps to fy, a plateau to eps_sh, then fu - (fu - fy) ((eps_su - eps) / (eps_su - eps_sh))^2;
* confined core (Mander; the same equations in Paulay and Priestley 1992, 3.9 - 3.12): f'cc = f'c (-1.254 + 2.254
  sqrt(1 + 7.94 fl / f'c) - 2 fl / f'c), eps_cc = 0.002 (1 + 5 (f'cc / f'c - 1)), fl = Ke rho fyh, Ke 0.95 circular,
  0.75 rectangular columns; with two different fl the smaller one (Paulay's Fig. 3.6 gives more);
* cover: the unconfined curve to 0.004, then straight to 0 at spalling (Paulay's Fig. 3.5); no tension in concrete;
* limit strains (4.2.5): serviceability - concrete 0.004 at the extreme fibre, bars 0.015 (0.010 without axial
  compression); damage control - core 0.004 + 1.4 rho_v fyh eps_su / f'cc (4.21), bars 0.6 eps_su;
* bilinear curve (4.2.7): first yield as the extreme bar yields or the concrete reaches 0.002; the nominal moment at
  concrete 0.004 or bar 0.015; phi_y = MN / My phi'y (4.25);
* plastic hinge (4.30, 4.31, 4.34): Lp = k LC + Lsp >= 2 Lsp, k = 0.2 (fu / fy - 1) <= 0.08, Lsp = 0.022 fye db;
  theta_p = (phi - phi_y) Lp;
* steel sections (4.3): "the principles ... can of course be equally applied to steel sections", compression strain to
  about 0.02 to avoid local buckling; no strain penetration (Lp = k LC); elastic - plastic at Fye.

* shear (4.7.3, the modified UCSD model, its values for assessment; Fig. 4.22b, Eq. 4.71 - 4.76): V = VC + VS + VP, VC
  = alpha beta gamma sqrt(f'c) 0.8 Ag (MPa), gamma 0.29 to 0.05 as the curvature ductility goes from 1 to 13 (columns:
  yielding both ways) or 3 to 15 (beams: one way), VS with the crack at 30 degrees, VP = P (D - c) / (2 LC); beams 0.8
  VC.  Failure where the shear of the bending strength, M / LC with the bars at 1.3 fy (4.5.1, 4.8.2: the overstrength
  is for estimating shear), comes over it: the rotation there is the capacity ("Prediction of Ductility Capacity for
  Flexure-Shear Failure", 4.7.3(f)); before phi_y no plastic rotation at all;
* limits of ASCE 41-17 10.3.3.1 besides: the bars at most 0.05 in tension and 0.02 in compression; ties farther apart
  than 4.2.5(c) do not hold the bars, so the section is taken as one without confining ties - 0.005 at the extreme
  fibre.

What the book says of it (p. 142): the ultimate strain (4.21) is low by about 1.3 to 1.6 under bending, kept for the
damage-control limit.  So the rotation here is a lower estimate - to stand beside a table's value, which comes from
tests.  IO, LS, CP from it by the factors of ASCE 41-17 7.6.3 item 6 (given there for test curves): CP = E, LS = 0.75
E, IO = 0.67 LS, and not over the serviceability limit.  Not a certified assessment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from .hinges_steel41 import NoPlastic

EPS_SH = 0.008  # (4.2.4: "usually starts at about")
EPS_SU = 0.09   # (4.2.4: the lowest of its typical values: 0.09 tempcore, 0.10 - 0.12 A706)
EPS_BAR_T, EPS_BAR_C, EPS_UNCONF = 0.05, 0.02, 0.005  # (ASCE 41-17 10.3.3.1)
OVERSTRENGTH = 1.3  # (4.5.1: fyo = 1.3 fy)
EPS_SPALL = 0.006  # (the cover's stress 0 here - between 2 eps_co and the core's strains; the book gives no number)
EPS_STEEL = 0.02  # (4.3)


@dataclass
class Capacity:
    """One bending direction."""
    P: float
    M1: float
    phi1: float      # first yield
    MN: float
    phi_y: float
    phi_s: float     # serviceability (steel sections: none, inf)
    phi_u: float     # damage control
    Mu: float
    why_s: str
    why_u: str
    Lp: float
    lp_note: str
    theta_y: float
    notes: List[str] = field(default_factory=list)
    curve: List[Tuple[float, float]] = field(default_factory=list)
    phi_v: float = math.inf  # the shear strength met (concrete)
    shear: str = ""

    @property
    def theta_u(self) -> float:
        return max(min(self.phi_u, self.phi_v) - self.phi_y, 0.0) * self.Lp

    @property
    def governs(self) -> str:
        return f"shear at phi {self.phi_v:.4g} 1/m ({self.shear})" if self.phi_v < self.phi_u else \
            f"phi_u {self.phi_u:.4g} 1/m at {self.why_u}"

    @property
    def theta_s(self) -> float:
        return max(self.phi_s - self.phi_y, 0.0) * self.Lp

    def limits(self) -> Tuple[float, float, float]:
        """(IO, LS, CP), plastic rotations (rad)."""
        cp = self.theta_u
        return min(self.theta_s, 0.67 * 0.75 * cp), 0.75 * cp, cp


# ------------------------------------------------------------------ materials (compression +)
def mander(fc: float, fl: float, rho_v: float, fyh: float, eps_su: float) -> Tuple[float, float, float]:
    """(f'cc, eps_cc, eps_cu)."""
    x = max(fl, 0.0) / fc
    fcc = fc * (-1.254 + 2.254 * math.sqrt(1.0 + 7.94 * x) - 2.0 * x)
    return fcc, 0.002 * (1.0 + 5.0 * (fcc / fc - 1.0)), 0.004 + 1.4 * rho_v * fyh * eps_su / fcc


def popovics(e, fcc, ecc, Ec):
    e = np.maximum(np.asarray(e, float), 0.0)
    r = Ec / max(Ec - fcc / ecc, 0.02 * Ec)
    x = e / ecc
    return fcc * x * r / (r - 1.0 + x ** r)


def cover_stress(e, fc, Ec):
    e = np.asarray(e, float)
    f4 = float(popovics(0.004, fc, 0.002, Ec))
    s = popovics(np.minimum(e, 0.004), fc, 0.002, Ec)
    return np.where(e <= 0.004, s, np.maximum(f4 * (EPS_SPALL - e) / (EPS_SPALL - 0.004), 0.0))


def bar_stress(e, fy, fu, Es, eps_sh, eps_su):
    e = np.asarray(e, float)
    a = np.minimum(np.abs(e), eps_su)
    h = fu - (fu - fy) * ((eps_su - np.maximum(a, eps_sh)) / (eps_su - eps_sh)) ** 2
    return np.sign(e) * np.where(a <= eps_sh, np.minimum(Es * a, fy), h)


# ------------------------------------------------------------------ the analysis
class _Section:
    """Strips along the bending direction t (compression towards +t) and points (bars)."""

    def __init__(self, strips: Sequence[Tuple[np.ndarray, np.ndarray, Callable]], top: float, bot: float,
                 points: Optional[Tuple[np.ndarray, np.ndarray, Callable, Callable]] = None):
        self.strips, self.top, self.bot, self.points = list(strips), top, bot, points

    def forces(self, phi: float, tna: float) -> Tuple[float, float]:
        """(axial force, compression +; moment about t = 0) at the curvature phi with the neutral axis at tna."""
        N = M = 0.0
        for t, A, law in self.strips:
            F = A * law(phi * (t - tna))
            N += float(F.sum())
            M += float((F * t).sum())
        if self.points is not None:
            t, A, law, less = self.points
            F = A * (law(phi * (t - tna)) - less(t, phi * (t - tna)))
            N += float(F.sum())
            M += float((F * t).sum())
        return N, M

    def at_strain(self, P: float, eps: float, t0: float) -> Tuple[float, float]:
        """(curvature, moment) with the strain ``eps`` (compression +) at t0 and the axial force P; (inf, nan) when
        the section does not reach it in bending to +t."""
        far = self.bot if eps > 0 else self.top

        def N(v):  # v: the strain at the far side; the strains are linear between
            phi = (eps - v) / (t0 - far)
            return self.forces(phi, t0 - eps / phi)[0] - P if phi > 0 else None
        # the far strain from just off uniform to far beyond
        if eps > 0:
            hi, lo = eps * (1 - 1e-9), -0.5      # (tension at the bottom grows: N falls)
        else:
            lo, hi = eps + abs(eps) * 1e-9, 0.5  # (compression at the top grows: N rises)
        nlo, nhi = N(lo), N(hi)
        if nlo is None or nhi is None or nlo > 0.0 or nhi < 0.0:
            return math.inf, math.nan
        v = brentq(N, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=200)
        phi = (eps - v) / (t0 - far)
        return phi, self.forces(phi, t0 - eps / phi)[1]


def _first(sec, P, cases) -> Tuple[float, float, str]:
    """The criterion met first: cases (strain, place, words)."""
    best = (math.inf, math.nan, "")
    for eps, t0, why in cases:
        phi, M = sec.at_strain(P, eps, t0)
        if phi < best[0]:
            best = (phi, M, why)
    if not math.isfinite(best[0]):
        raise ValueError("the axial force is over what the section carries in bending")
    return best


def _curve(sec, P, top_eps, t_top, n=24):
    out = [(0.0, 0.0)]
    for k in range(1, n + 1):
        phi, M = sec.at_strain(P, top_eps * (k / n) ** 1.5, t_top)
        if math.isfinite(phi) and (not out or phi > out[-1][0]):
            out.append((phi, M))
    return out


def gamma_ucsd(mu: float, biaxial: bool) -> float:
    """Fig. 4.22(b), assessment of existing members (MPa)."""
    a, b = (1.0, 13.0) if biaxial else (3.0, 15.0)
    return 0.29 - (0.29 - 0.05) * min(max((mu - a) / (b - a), 0.0), 1.0)


@dataclass
class Shear:
    """The modified UCSD model of one bending direction (N, m, Pa)."""
    fc: float
    Ag: float
    D: float
    LC: float
    rho_l: float       # longitudinal steel (beams: the tension steel) / Ag
    Av: float          # tie legs along the shear (circular: pi / 2 x the hoop's area)
    fyh: float
    s: float
    c0: float          # cover to the hoop's centre
    P: float
    beam: bool = False

    def parts(self, mu: float, c: float) -> Tuple[float, float, float]:
        """(VC, VS, VP) at the curvature ductility ``mu`` with the neutral axis at the depth ``c``."""
        al = min(max(3.0 - self.LC / self.D, 1.0), 1.5)
        be = min(0.5 + 20.0 * self.rho_l, 1.0)
        VC = al * be * gamma_ucsd(mu, not self.beam) * math.sqrt(self.fc / 1e6) * 0.8 * self.Ag * 1e6
        if self.beam:
            VC *= 0.8
        VS = self.Av * self.fyh * max(self.D - c - self.c0, 0.0) / math.tan(math.radians(30.0)) / self.s \
            if self.s > 0 else 0.0
        return VC, VS, self.P * (self.D - c) / (2.0 * self.LC)

    def strength(self, mu: float, c: float) -> float:
        return sum(self.parts(mu, min(max(c, 0.0), self.D)))


def shear_limit(sec: "_Section", P: float, sh: Shear, phi_y: float, phi_u: float, n: int = 16) -> Tuple[float, str]:
    """(the curvature where M / LC of ``sec`` (bars at overstrength) meets the shear strength, words): from ``phi_y`` -
    met there already when it is phi_y or less - to ``phi_u``; inf when it is not met.  (Under phi_y the envelope is
    flat, Fig. 4.27, 4.29: nothing is read from the small curvatures with the whole section in compression.)"""
    top = sec.top

    def at(eps):
        """(demand - strength, curvature, moment, neutral axis depth) with ``eps`` at the extreme fibre."""
        phi, M = sec.at_strain(P, eps, top)
        if not math.isfinite(phi):
            return None
        c = min(eps / phi, sh.D)
        return M / sh.LC - sh.strength(phi / phi_y, c), phi, M, c

    def strain(phi):
        """The extreme fibre's strain at the curvature ``phi`` (it grows with it)."""
        lo, hi = 0.0, 1e-4
        while hi < 0.5:
            v = at(hi)  # (None: less than the axial force's own strain - no bending with it)
            if v is not None and v[1] >= phi:
                break
            lo, hi = hi, 1.3 * hi
        for _ in range(60):  # (to where there is a value at both ends, then by its root)
            v = at(lo) if lo > 0.0 else None
            if v is not None or hi - lo < 1e-9 * hi:
                break
            m = 0.5 * (lo + hi)
            w = at(m)
            if w is None or w[1] < phi:
                lo = m
            else:
                hi = m
        else:
            return hi
        if v is None or v[1] >= phi:
            return hi
        return brentq(lambda e: at(e)[1] - phi, lo, hi, xtol=1e-9, rtol=1e-9)

    def words(v):
        a, b, c = sh.parts(v[1] / phi_y, v[3])
        return (f"V {v[2] / sh.LC / 1e3:.0f} kN = VC {a / 1e3:.0f} + VS {b / 1e3:.0f} + VP {c / 1e3:.0f}, "
                "Eq. 4.71")
    e0 = strain(phi_y)
    v = at(e0)
    if v[0] > 0.0:
        a, b, c = sh.parts(1.0, v[3])
        return phi_y, (f"V {v[2] / sh.LC / 1e3:.0f} kN > VC {a / 1e3:.0f} + VS {b / 1e3:.0f} + VP {c / 1e3:.0f}, "
                       "Eq. 4.71")
    e1, last = strain(phi_u), e0
    for k in range(1, n + 1):
        e = e0 + (e1 - e0) * k / n
        v = at(e)
        if v is None:
            break
        if v[0] > 0.0:
            v = at(brentq(lambda x: at(x)[0], last, e, xtol=1e-12, rtol=1e-12))
            return v[1], words(v)
        last = e
    return math.inf, ""


def _turn(poly, theta):
    c, s = math.cos(theta), math.sin(theta)
    p = np.asarray(poly, float)
    return np.column_stack([p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c])


def concrete(outline, bars, fc: float, fy: float, fu: float, Es: float, Ec: float, P: float, theta: float, LC: float,
             db: float, ties: Tuple[float, float, float, float, float], fyh: float, *, circular: bool = False,
             eps_su: float = EPS_SU, eps_su_ties: float = EPS_SU, eps_sh: float = EPS_SH, n: int = 240,
             curve: bool = False, beam: bool = False, over: float = OVERSTRENGTH, shear: bool = True) -> Capacity:
    """A concrete column bent with compression towards ``theta`` (in the outline's axes).  ``bars`` (y, z, area);
    ``ties`` (area of a leg, legs along the bending, legs across, spacing, tie diameter); SI, P compression +.
    ``over``: the bars' overstrength over ``fy`` for the shear (``shear`` False: flexure alone).  NoPlastic when the
    shear strength is met before phi_y."""
    from ..engine.nonlinear.hinges import plastic_hinge_length
    from ..model.section_shapes import _chords
    if not fu or fu <= fy:
        raise ValueError("the bars' material needs fu (Eq. 4.31b)")
    pl = _turn(outline, theta)
    bb = np.asarray(bars, float).reshape(-1, 3)
    bt = _turn(bb[:, :2], theta)
    area = 0.5 * float(np.sum(pl[:, 0] * np.roll(pl[:, 1], -1) - np.roll(pl[:, 0], -1) * pl[:, 1]))
    if area < 0:
        pl = pl[::-1]
    top, bot = float(pl[:, 0].max()), float(pl[:, 0].min())
    a_leg, along, across, sh, dh = ties
    dbars = np.sqrt(4 * bb[:, 2] / math.pi)
    edge = 0.5 * float(dbars.max()) + 0.5 * dh
    # the core, to the centreline of the hoop
    lo, hi = bt.min(axis=0) - edge, bt.max(axis=0) + edge
    if circular:
        R = float(np.sqrt((bt ** 2).sum(axis=1)).max()) + edge
        a = np.linspace(0, 2 * math.pi, 96, endpoint=False)
        core = np.column_stack([R * np.cos(a), R * np.sin(a)])
        tc, bc = R, 2 * R
        lo, hi = np.array([-R, -R]), np.array([R, R])
    else:
        core = np.array([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])])
        tc, bc = float(hi[0]), float(hi[1] - lo[1])
    notes = []
    if a_leg > 0 and sh > 0:
        if circular:
            fl = 0.95 * 2.0 * fyh * a_leg / (bc * sh)            # (3.7), (3.8)
            rho_v = 4.0 * a_leg / (bc * sh)
        else:
            r1 = along * a_leg / (sh * bc)                       # (legs along the bending: cut by the width)
            r2 = across * a_leg / (sh * float(hi[0] - lo[0]))
            fl = 0.75 * min(r1, r2) * fyh
            rho_v = r1 + r2
    else:
        fl = rho_v = 0.0
        notes.append("no ties: the core as unconfined")
    fcc, ecc, ecu = mander(fc, fl, rho_v, fyh, eps_su_ties)
    # (strips with an edge at the core's own: the stress jumps there)
    e = np.unique(np.concatenate([np.linspace(bot, top, n + 1), np.clip([-tc if circular else lo[0], tc], bot, top)]))
    t = 0.5 * (e[1:] + e[:-1])
    h = np.diff(e)
    # (the chords of the outline and of the core: widths along the strips)
    w = _chords([pl], t, 0)
    wc = np.minimum(_chords([core], t, 0), w)

    def core_law(eps):
        return popovics(eps, fcc, ecc, Ec)

    def cov_law(eps):
        return cover_stress(eps, fc, Ec)

    def section(k):
        return _Section([(t, wc * h, core_law), (t, (w - wc) * h, cov_law)], top, bot, (
            bt[:, 0], bb[:, 2], lambda eps: bar_stress(eps, k * fy, k * fu, Es, max(eps_sh, 1.05 * k * fy / Es), eps_su),
            lambda tt, eps: core_law(eps)))
    sec = section(1.0)
    tb = float(bt[:, 0].min())
    ey = fy / Es
    phi1, M1, _w = _first(sec, P, [(-ey, tb, "bar yields"), (0.002, top, "concrete 0.002")])
    _p, MN, _w = _first(sec, P, [(0.004, top, "concrete 0.004"), (-0.015, tb, "bar 0.015")])
    phi_y = phi1 * MN / M1
    es = 0.015 if P > 0 else 0.010
    phi_s, _m, why_s = _first(sec, P, [(0.004, top, "concrete 0.004"), (-es, tb, f"bar {es:g}")])
    s_max = (3.0 + 6.0 * (fu / fy - 1.0)) * float(dbars.min())
    et = min(0.6 * eps_su, EPS_BAR_T)
    cases = [(ecu, tc, f"core {ecu:.4f} (4.21)"), (-et, tb, f"bar {et:.3g} in tension"),
             (EPS_BAR_C, float(bt[:, 0].max()), "bar 0.02 in compression")]
    if not (0 < sh <= s_max):
        cases.append((EPS_UNCONF, top, "concrete 0.005, not confined"))
    phi_u, Mu, why_u = _first(sec, P, cases)
    Lp, note = plastic_hinge_length("PCK2007", LC, db, fy, fu, fy)
    lsp = 0.022 * fy / 1e6 * db
    if sh > s_max:
        notes.append(f"ties at {sh * 1e3:.0f} mm > {s_max * 1e3:.0f} mm (4.2.5(c)): the bars may buckle, the section "
                     "taken as not confined")
    cap = Capacity(P, M1, phi1, MN, phi_y, phi_s, phi_u, Mu, why_s, why_u, Lp, note, phi_y * (LC + lsp) / 3.0, notes)
    if shear:
        if beam:
            rho_l = float(bb[bt[:, 0] < 0.5 * (top + bot), 2].sum()) / abs(area)
        else:
            rho_l = float(bb[:, 2].sum()) / abs(area)
        sv = Shear(fc, abs(area), top - bot, LC, rho_l, (0.5 * math.pi if circular else along) * a_leg, fyh, sh,
                   top - tc, P, beam)
        cap.phi_v, cap.shear = shear_limit(section(over), P, sv, phi_y, phi_u)
        if cap.phi_v <= phi_y:
            raise NoPlastic(f"shear strength met before yield ({cap.shear}): no plastic rotation")
    if curve:
        cap.curve = _curve(sec, P, ecu, tc)
    return cap


def steel(loops, Fye: float, fu: float, fy: float, E: float, P: float, axis: int, sign: float, LC: float,
          n: int = 800, curve: bool = False) -> Capacity:
    """A steel section (oriented loops, x = local 3, y = local 2, about the centroid) bent about axis 3 (``axis`` 1:
    strips along y) or 2 (0: along x), compression towards ``sign``."""
    from ..model.section_shapes import _chords
    if not fu or fu <= fy:
        raise ValueError("the material needs fu (Eq. 4.31b)")
    lp = [np.asarray(q, float) for q in loops]
    allp = np.vstack(lp)[:, axis]
    lo, hi = float(allp.min()), float(allp.max())
    e = np.linspace(lo, hi, n + 1)
    m = 0.5 * (e[1:] + e[:-1])
    w = _chords(lp, m, axis)
    t = sign * m
    top, bot = (hi, lo) if sign > 0 else (-lo, -hi)

    def law(eps):
        return np.clip(E * eps, -Fye, Fye)
    sec = _Section([(t, w * (hi - lo) / n, law)], top, bot)
    ey = Fye / E
    phi1, M1, _w = _first(sec, P, [(ey, top, "yield"), (-ey, bot, "yield")])
    phi_u, Mu, why = _first(sec, P, [(EPS_STEEL, top, "compression 0.02 (4.3)")])
    phi_y = phi1 * Mu / M1
    k = min(0.2 * (fu / fy - 1.0), 0.08)
    Lp = k * LC
    cap = Capacity(P, M1, phi1, Mu, phi_y, math.inf, phi_u, Mu, "", why, Lp,
                   f"Lp = k LC = {k:.3g} x {LC:.3g} m = {Lp:.3g} m (4.31, no strain penetration)", phi_y * LC / 3.0)
    if curve:
        cap.curve = _curve(sec, P, EPS_STEEL, top)
    return cap


# ------------------------------------------------------------------ from the model
def _fu(mat, S) -> float:
    return (getattr(mat, "fu", None) or 0.0) * S


def _bar_strains(model, mat) -> dict:
    """(22 Dec 2026) eps_sh, eps_su of the bars' own stress - strain curve when it has them (SteelPlateau); {}: the
    book's typical values."""
    nm = model.nonlinear_materials.get(getattr(mat, "nonlinear", None) or "") if mat is not None else None
    if nm is None or nm.type != "SteelPlateau":
        return {}
    return {"eps_sh": float(nm.params["epssh"]), "eps_su": float(nm.params["epssu"])}


def of_column(model, frame: str, dof: str, P: float, LC: float, strength=(1.0, 1.0)) -> Capacity:
    """A concrete column's bending ``dof`` ("M3" / "M2"): of its two directions the smaller capacity.  The materials'
    f'c and fy as they are (as the hinge's own force scale factors) x ``strength``; P compression +, LC from the critical section to
    the point of contraflexure (m)."""
    from ..model.column_rebar import own_bars
    from ..model.reinforcement import is_round
    from .hinges_dpt1303 import _mat
    from .interaction import NotSupported, column_section, symmetric
    try:
        cs = column_section(model, frame)
    except NotSupported as exc:
        raise ValueError(str(exc)) from None
    fr = model.frames[frame]
    r = getattr(fr, "reinforcement", None)
    r = model.design.column_reinforcement.get(r) if isinstance(r, str) else (r or own_bars(fr))
    U = model.units
    L, S = U.factor("length"), U.factor("stress")
    sizes = model.rebar_sizes
    tie = sizes.get(r.tie_size) if r is not None else None
    a_leg, dh = (tie.area * L * L, tie.diameter * L) if tie is not None else (0.0, 0.0)
    sh = ((r.tie_spacing_end or r.tie_spacing) * L) if r is not None else 0.0
    bm = _mat(model, getattr(r, "long_material", ""))
    tm = _mat(model, getattr(r, "tie_material", "")) or bm
    fyh = tm.fy * S if tm is not None and tm.fy else cs.fy
    sec = model.frame_sections[fr.section]
    Ec = model.materials[sec.material].E * S
    db = max((sizes[z].diameter * L for z in cs.sizes if z in sizes), default=0.0)
    l2, l3 = int(getattr(r, "tie_legs_2", 2) or 2), int(getattr(r, "tie_legs_3", 2) or 2)
    along, across = (l2, l3) if dof == "M3" else (l3, l2)
    th = (0.0, math.pi) if dof == "M3" else (math.pi / 2, 3 * math.pi / 2)
    if symmetric(cs):
        th = th[:1]
    kc, ky = strength
    kw = _bar_strains(model, bm)
    su = _bar_strains(model, tm).get("eps_su", EPS_SU)
    return min((concrete(cs.outline, cs.bars, kc * cs.fc, ky * cs.fy, ky * _fu(bm, S), cs.Es, Ec, P, t, LC, db,
                         (a_leg, along, across, sh, dh), ky * fyh, circular=is_round(sec), eps_su_ties=su,
                         over=max(OVERSTRENGTH / ky, 1.0), **kw) for t in th),
               key=lambda c: c.theta_u)


def of_steel(model, frame: str, dof: str, P: float, LC: float, Fye: float) -> Capacity:
    """A steel member's bending ``dof``, the smaller of its two directions."""
    from ..model import section_shapes as SS
    U = model.units
    L, S = U.factor("length"), U.factor("stress")
    sec = model.frame_sections[model.frames[frame].section]
    mat = model.materials[sec.material]
    lo = SS.section_loops(sec)
    if lo is None:
        raise ValueError(f"section {sec.name} has no outline")
    loops = [np.asarray(q, float) * L for q in
             [p if SS.signed_area(p) > 0 else p[::-1] for p in lo[0]] +
             [p if SS.signed_area(p) < 0 else p[::-1] for p in lo[1]]]
    ax = 1 if dof == "M3" else 0
    pts = np.vstack(loops)[:, ax]
    signs = (1.0,) if abs(pts.max() + pts.min()) < 1e-6 * np.ptp(pts) else (1.0, -1.0)
    return min((steel(loops, Fye, _fu(mat, S), (mat.fy or 0.0) * S, mat.E * S, P, ax, sg, LC) for sg in signs),
               key=lambda c: c.theta_u)


def of_beam(model, frame: str, dof: str, LC: float, strength=(1.0, 1.0)) -> Tuple[Capacity, Capacity]:
    """(positive, negative bending) of a concrete beam with its bars, the smaller of its two ends; no axial force, its
    rectangle only (no slab)."""
    from ..model.beam_lines import beam_lines
    from .hinges_dpt1303 import _beam_ends, _mat
    if dof != "M3":
        raise ValueError("a concrete beam: M3 only")
    beams = [n for n, f in model.frames.items() if f.type == "Beam"]
    ends = _beam_ends(model, frame, beam_lines(model, beams))
    if not ends:
        raise ValueError("no beam bars (Detailing > Add/Edit Beam Rebar)")
    U = model.units
    L, S = U.factor("length"), U.factor("stress")
    sec = model.frame_sections[model.frames[frame].section]
    mat = model.materials[sec.material]
    if not mat.fc:
        raise ValueError("the concrete has no f'c")
    a, b = sec.t3 * L / 2, sec.t2 * L / 2
    out = {0.0: [], math.pi: []}
    for end in ("I", "J"):
        bars, tie, _sec, r = ends[end]
        bm = _mat(model, r.long_material)
        tm = _mat(model, r.tie_material) or bm
        if bm is None or not bm.fy:
            raise ValueError("choose the beam bars' material (its fy)")
        leg, legs, sh = tie or (0.0, 2, 0.0)
        dh = math.sqrt(4 * leg / math.pi)
        for th in out:
            low = [q for q in bars if q[0] * math.cos(th) < 0]
            if not low or len(low) == len(bars):
                raise ValueError("bars at one face only")
            db = math.sqrt(4 * max(q[2] for q in low) / math.pi)
            kc, ky = strength
            out[th].append(concrete([(-a, -b), (a, -b), (a, b), (-a, b)], bars, kc * mat.fc * S, ky * bm.fy * S,
                                    ky * _fu(bm, S), (bm.E or 200e9 / S) * S, mat.E * S, 0.0, th, LC, db,
                                    (leg, legs, 2, sh, dh), ky * tm.fy * S, beam=True,
                                    over=max(OVERSTRENGTH / ky, 1.0),
                                    eps_su_ties=_bar_strains(model, tm).get("eps_su", EPS_SU),
                                    **_bar_strains(model, bm)))
    return tuple(min(out[th], key=lambda c: c.theta_u) for th in (0.0, math.pi))
