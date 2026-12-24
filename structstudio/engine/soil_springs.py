"""Springs under a mat or slab worked out from a soil profile (24 Dec 2026).

Every formula is from one public document, NIST GCR 12-917-21, Soil-Structure Interaction for Building Structures (2012),
Chapter 2, with the solutions of Pais and Kausel (1988) as it gives them:

* one shear wave velocity for a layered ground: the mean by travel time over the depth z_p under the base (Eq. 2-18a);
  z_p = sqrt(B L) for translation (2-18b, used for the vertical direction too), (B^3 L)^1/4 and (B L^3)^1/4 for rocking (2-18c, d);
* static stiffness of a rigid rectangle on the surface: Table 2-2a; embedment factors: Table 2-2b;
* at a period: stiffness modifiers and radiation damping, Table 2-3a; c = 2 beta k / omega (2-13a), beta with the soil's own;
* per unit area: k / (4 B L), c / (4 B L) (2-20a, b); stiffer strips along the edges, so that the springs give the rocking
  stiffness too (2-21, see :func:`strips`).

B and L are half the sides of the rectangle, L >= B; x along L.  All values here are SI (N, m, kg, s).

Left out, on the safe side or for want of a formula, and said by :func:`foundation`: the growth of G under the building's weight
(2-17), a stiff layer below (stiffer than this), walls of a basement (their springs belong to the walls), limits of force
(bearing capacity, 2.2.4).  Consolidation settlement is another matter: these are springs for short loads, not for years.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

G_ACC = 9.80665


# ------------------------------------------------------------------ the tables of the document
def static_stiffness(G: float, nu: float, B: float, L: float) -> dict:
    """Table 2-2a, Pais and Kausel: x along L, y along B; yy: rocking that moves the ends of L up and down."""
    r = L / B
    return {"z": G * B / (1 - nu) * (3.1 * r ** 0.75 + 1.6),
            "y": G * B / (2 - nu) * (6.8 * r ** 0.65 + 0.8 * r + 1.6),
            "x": G * B / (2 - nu) * (6.8 * r ** 0.65 + 2.4),
            "zz": G * B ** 3 * (4.25 * r ** 2.45 + 4.06),
            "yy": G * B ** 3 / (1 - nu) * (3.73 * r ** 2.4 + 0.27),
            "xx": G * B ** 3 / (1 - nu) * (3.2 * r + 0.8)}


def embedment(B: float, L: float, D: float) -> dict:
    """Table 2-2b, Pais and Kausel."""
    r, d = L / B, D / B
    return {"z": 1 + (0.25 + 0.25 / r) * d ** 0.8,
            "yy": 1 + d + 1.6 / (0.35 + r ** 4) * d ** 2,
            "xx": 1 + d + 1.6 / (0.35 + r) * d ** 2}


def dynamic(a0: float, nu: float, B: float, L: float) -> Tuple[dict, dict]:
    """(stiffness modifiers, radiation damping ratios) of Table 2-3a at the dimensionless frequency a0 = omega B / Vs."""
    r, a2 = L / B, a0 * a0
    K = static_stiffness(1.0, nu, 1.0, r)  # (K / GB, K / GB^3)
    psi = min(math.sqrt(2 * (1 - nu) / (1 - 2 * nu)), 2.5)
    al = {"x": 1.0, "y": 1.0,
          "z": 1 - (0.4 + 0.2 / r) * a2 / (10 / (1 + 3 * (r - 1)) + a2),
          "yy": 1 - 0.55 * a2 / (0.6 + 1.4 / r ** 3 + a2),
          "xx": 1 - (0.55 + 0.01 * math.sqrt(r - 1)) * a2 / (2.4 - 0.4 / r ** 3 + a2)}
    be = {"z": 4 * psi * r / K["z"], "x": 4 * r / K["x"], "y": 4 * r / K["y"],
          "yy": (4 * psi / 3) * r ** 3 * a2 / (K["yy"] * (1.8 / (1 + 1.75 * (r - 1)) + a2)),
          "xx": (4 * psi / 3) * r * a2 / (K["xx"] * (2.2 - 0.4 / r ** 3 + a2))}
    return al, {k: v * a0 / (2 * al[k]) for k, v in be.items()}


def strips(ratio_yy: float, ratio_xx: float, Re: float) -> Tuple[float, float]:
    """The factors (ends, sides) on the vertical stiffness per area of strips Re L wide at the two ends of L and Re B wide
    along the two sides (a corner has both increases: ends + sides - 1), so that the springs under a rigid plate give both
    rocking stiffnesses.  ``ratio``: rocking stiffness / that of evenly spread springs, 3 k_yy / (4 k_z B L^3).

    Eq. 2-21a, b are this for one direction alone: with sides = 1, ends = (ratio - (1 - Re)^3) / (1 - (1 - Re)^3).  A plate
    in space rocks both ways: the strips of one direction hold in the other too, so the two are solved together."""
    p, s = 1 - (1 - Re) ** 3, Re  # (what a strip has of the integral of x^2, and of the area)
    a, b = ratio_yy - 1, ratio_xx - 1
    det = p * p - s * s
    return 1 + (p * a - s * b) / det, 1 + (p * b - s * a) / det


# ------------------------------------------------------------------ the ground under a base
@dataclass
class Ground:
    """One equivalent ground: of the layers from the base down to ``depth`` under it."""
    depth: float
    vs: float  # mean velocity by travel time, small strain
    rho: float
    nu: float
    used: List[Tuple[str, float, float]] = field(default_factory=list)  # (layer, thickness in the depth, Vs)

    @property
    def g0(self) -> float:
        return self.rho * self.vs ** 2


def ground(profile, units, base: float, depth: float) -> Ground:
    """``base``: elevation in model units, ``depth``: metres.  Raises ValueError with what is missing, in the user's words."""
    fl = units.factor("length")
    L = profile.layers
    if not L:
        raise ValueError(f"{profile.name} has no layer")
    z0, z1 = base * fl, base * fl - depth
    if z0 > L[0].top * fl + 1e-9:
        raise ValueError(f"The base is above the top of the soil ({L[0].top:g} {units.length})")
    t = m = pn = 0.0
    used = []
    for k, a in enumerate(L):
        top = min(a.top * fl, z0)
        bottom = max(L[k + 1].top * fl, z1) if k + 1 < len(L) else z1
        h = top - bottom
        if h <= 1e-9:
            continue
        if not a.unit_weight:
            raise ValueError(f"{a.name}: give its unit weight")
        rho = a.unit_weight * units.factor("weight_per_volume") / G_ACC
        if a.shear_modulus:
            vs = math.sqrt(a.shear_modulus * units.factor("stress") / rho)
        elif a.shear_wave_velocity:
            vs = a.shear_wave_velocity * units.factor("velocity")
        else:
            raise ValueError(f"{a.name}: give its G or Vs")
        if a.poisson is None:
            raise ValueError(f"{a.name}: give its Poisson's ratio")
        t += h / vs
        m += h * rho
        pn += h * a.poisson
        used.append((a.name, h, vs))
    return Ground(depth, depth / t, m / depth, pn / depth, used)


# ------------------------------------------------------------------ the springs
@dataclass
class SoilSprings:
    """SI.  ``k``: per area along L, along B, vertical; ``total``: z, x, y, xx, yy of the whole base (rigid), at the period;
    ``ends`` / ``sides`` / ``corners``: factors on the vertical one in the edge strips (None: even); ``vertical``: total
    vertical stiffness of the strips' arrangement / k_z; ``c``: dashpots per area as ``k`` (None: static)."""
    B: float
    L: float
    k: Tuple[float, float, float]
    total: dict
    ground: Ground
    g: float  # shear modulus at the strain of the design motion, over the depth of translation
    ends: Optional[float] = None
    sides: Optional[float] = None
    Re: float = 0.0
    vertical: float = 1.0
    c: Optional[Tuple[float, float, float]] = None
    beta: Optional[dict] = None
    a0: float = 0.0
    even: Tuple[float, float] = (1.0, 1.0)  # rocking of evenly spread springs / k_yy, k_xx
    notes: List[str] = field(default_factory=list)

    @property
    def corners(self) -> Optional[float]:
        return None if self.ends is None else self.ends + self.sides - 1


def foundation(profile, units, side_1: float, side_2: float, base: float, embed: float = 0.0, period: Optional[float] = None,
               Re: Optional[float] = None) -> SoilSprings:
    """The springs of a rectangular base ``side_1`` x ``side_2`` (whole sides) at elevation ``base``, lengths in model units;
    ``embed``: depth in the soil that is counted (0: none, the safe side); ``period`` (s): None = static; ``Re``: strips along
    the edges, their width / half the side (the document: 0.3 to 0.5), None = even springs."""
    fl = units.factor("length")
    for v, what in ((side_1, "side along local 1"), (side_2, "side along local 2")):
        if not (math.isfinite(v) and v > 0):
            raise ValueError(f"Give the {what}")
    if not math.isfinite(base):
        raise ValueError("Give the elevation of the base")
    if not (math.isfinite(embed) and embed >= 0):
        raise ValueError("The embedment is 0 or more")
    if period is not None and not (math.isfinite(period) and period > 0):
        raise ValueError("The period is more than 0 s (blank: static)")
    if Re is not None and not 0.05 <= Re <= 0.9:
        raise ValueError("The width of the strips is 0.05 to 0.9 of half the side")
    a, b = side_1 * fl / 2, side_2 * fl / 2
    L, B, D, red = max(a, b), min(a, b), embed * fl, profile.g_reduction
    grounds = {"t": ground(profile, units, base, math.sqrt(B * L)), "xx": ground(profile, units, base, (B ** 3 * L) ** 0.25),
               "yy": ground(profile, units, base, (B * L ** 3) ** 0.25)}
    om = 2 * math.pi / period if period else 0.0

    def stiff(which, keys):
        g = grounds[which]
        G = red * g.g0
        K, eta = static_stiffness(G, g.nu, B, L), embedment(B, L, D)
        a0 = om * B / math.sqrt(G / g.rho)
        al, be = dynamic(a0, g.nu, B, L)
        return {k: (K[k] * al[k], eta.get(k, 1.0), be[k] + profile.damping_ratio, a0) for k in keys}
    r = {**stiff("t", ("z", "x", "y")), **stiff("xx", ("xx",)), **stiff("yy", ("yy",))}
    tot = {k: v[0] * v[1] for k, v in r.items()}
    A, t = 4 * B * L, grounds["t"]
    kz = tot["z"] / A
    even = (tot["yy"] / (4 * kz * B * L ** 3 / 3), tot["xx"] / (4 * kz * B ** 3 * L / 3))
    along, across = tot["x"] / A, tot["y"] / A
    out = SoilSprings(B, L, (along, across, kz) if a >= b else (across, along, kz), tot, t, red * t.g0,
                      even=(1 / even[0], 1 / even[1]), a0=r["z"][3])
    share = 0.0
    if Re is not None:
        out.Re = Re
        out.ends, out.sides = strips(even[0], even[1], Re)
        out.vertical = 1 + (out.ends - 1) * Re + (out.sides - 1) * Re
        share = out.vertical - 1
        if min(out.ends, out.sides) <= 0:
            raise ValueError("The strips would need a stiffness below 0: choose another width")
    if period:
        cs = {k: 2 * r[k][2] * r[k][0] / om for k in r}  # (of the base alone: walls beside it are not counted on)
        ci = cs["z"] / A
        # evenly spread dashpots damp rocking too much: all of them less, by the worse of the two directions (2-21c, d)
        if out.ends is None:
            fy = fx = 1.0
        else:
            p = 1 - (1 - Re) ** 3
            fy = 1 + (out.ends - 1) * p + (out.sides - 1) * Re
            fx = 1 + (out.ends - 1) * Re + (out.sides - 1) * p
        rc = min(1.0, cs["yy"] / (4 * ci * B * L ** 3 / 3) / fy, cs["xx"] / (4 * ci * B ** 3 * L / 3) / fx)
        along, across = cs["x"] / A, cs["y"] / A
        out.c = (along, across, ci * rc) if a >= b else (across, along, ci * rc)
        out.beta = {k: r[k][2] for k in r}
        if rc < 1:
            out.notes.append(f"Vertical dashpots x {rc:.2f}, so that rocking is not damped too much")
    if out.ends is None and min(out.even) < 0.9:
        out.notes.append(f"Even springs give {100 * min(out.even):.0f} % of the rocking stiffness: stiffer edge strips give all of it")
    if share > 0.1:
        out.notes.append(f"With the strips the whole base is {100 * share:.0f} % stiffer vertically")
    z1 = base * fl - t.depth
    below = [x.name for x in profile.layers if x.top * fl <= z1 + 1e-9 and _vs(x, units) and _vs(x, units) > 2 * t.vs]
    if below:
        out.notes.append(f"{below[0]}, below the depth counted, is over 2 times faster: the ground is stiffer than this")
    if profile.g_reduction == 1.0 and period:
        out.notes.append("G is not reduced for the strain of an earthquake (the profile's factor is 1)")
    return out


def _vs(a, units) -> Optional[float]:
    if a.shear_modulus and a.unit_weight:
        return math.sqrt(a.shear_modulus * units.factor("stress") * G_ACC / (a.unit_weight * units.factor("weight_per_volume")))
    return a.shear_wave_velocity * units.factor("velocity") if a.shear_wave_velocity else None


SOURCE = "NIST GCR 12-917-21 (2012), Eq. 2-13 to 2-21, Tables 2-2 and 2-3 (Pais and Kausel 1988)"

__all__ = ["static_stiffness", "embedment", "dynamic", "strips", "ground", "foundation", "SoilSprings", "Ground", "SOURCE"]
