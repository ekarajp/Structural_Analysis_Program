"""Springs of the analysis model: every point, line and area spring as rows of joint supports.

A :class:`SpringSupport` is one spring of one object: its local axes, the joints it acts at, each joint's share
(1 for a joint, a length for a line, an area for a floor / wall) and its stiffness per unit of it.  The linear
stiffness goes into the joints (``Node.spring_global``) as before, so every linear analysis takes it; the part
of it that stands in for a law that is not linear is kept apart too (``Node.spring_nl``): the nonlinear cases
take it off and put the law itself.  SI units throughout.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..model.base import ModelError
from ..model.springs import AXIAL_DIRECTIONS, matrix_factor
from .geometry import frame_axes, skew

DOFS = ("U1", "U2", "U3", "R1", "R2", "R3")


@dataclass
class Curve:
    """A force-deformation line without memory: straight between its points, its end slopes beyond them."""

    d: np.ndarray
    f: np.ndarray

    def __post_init__(self):
        self.d, self.f = np.asarray(self.d, float), np.asarray(self.f, float)
        self.k = np.diff(self.f) / np.diff(self.d)

    def __call__(self, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Force and tangent at each deformation; at a corner the stiffer side (a support touched is a support)."""
        d = np.asarray(d, float)
        i = np.clip(np.searchsorted(self.d, d, side="right") - 1, 0, len(self.k) - 1)
        j = np.clip(np.searchsorted(self.d, d, side="left") - 1, 0, len(self.k) - 1)
        i = np.where(self.k[j] > self.k[i], j, i)
        return self.f[i] + self.k[i] * (d - self.d[i]), self.k[i]

    @classmethod
    def one_way(cls, k: float, sign: int, gap: float = 0.0) -> "Curve":
        """``sign`` -1: k (d + gap) once d < -gap (compression only / gap); +1: k (d - gap) once d > gap."""
        s = max(gap, 1.0)
        if sign < 0:
            return cls([-gap - s, -gap, -gap + s], [-k * s, 0.0, 0.0])
        return cls([gap - s, gap, gap + s], [0.0, 0.0, k * s])


@dataclass
class SpringSupport:
    kind: str  # Point | Line | Area
    object: str
    prop: str  # "" = values of the object's own
    item: str  # what of it: "Stiffness" or the link property
    axes: np.ndarray  # (3, 3) rows = local 1 2 3 in global
    nodes: np.ndarray  # (n,) joints
    trib: np.ndarray  # (n,) 1 / m / m2
    K: np.ndarray = field(default_factory=lambda: np.zeros((6, 6)))  # per unit, the linear directions only
    C: np.ndarray = field(default_factory=lambda: np.zeros((6, 6)))
    laws: Dict[int, Curve] = field(default_factory=dict)  # direction -> law per unit
    k_law: Dict[int, float] = field(default_factory=dict)  # direction -> its stiffness in linear analyses, per unit
    memory: Dict[int, object] = field(default_factory=dict)  # direction -> LinkDOF (with memory / rate), per unit, model units
    ways: Dict[int, int] = field(default_factory=dict)  # one-way directions: -1 compression only, +1 tension only
    fixed: Tuple[int, ...] = ()
    arms: Optional[np.ndarray] = None  # (n, 3) from the joint to the line (global)
    mass: float = 0.0  # per unit
    weight: float = 0.0
    lumped: bool = True  # False: a frame's own distributed springs (in its element, not at the joints)
    zones: Optional[np.ndarray] = None  # (n, 6, 6) global: of those, what is under the rigid end zones (at the joints)

    def b_matrix(self, k: int) -> np.ndarray:
        """Local deformations (6) of joint ``k`` from its global displacements."""
        B = np.zeros((6, 6))
        B[:3, :3] = B[3:, 3:] = self.axes
        if self.arms is not None and np.any(self.arms[k]):
            B[:3, 3:] = -self.axes @ skew(self.arms[k])
        return B

    def linear_unit(self) -> np.ndarray:
        """Stiffness per unit in linear analyses: the linear directions and what stands in for the laws."""
        K = self.K.copy()
        for d, k in self.k_law.items():
            K[d, d] += k
        return K

    @property
    def nonlinear(self) -> bool:
        return bool(self.laws or self.memory)


def _add(node, attr: str, K: np.ndarray) -> None:
    cur = getattr(node, attr)
    setattr(node, attr, K.copy() if cur is None else cur + K)


def put_on_joints(am, s: SpringSupport, units) -> None:
    """The linear stiffness, mass and weight of a support at its joints, and its fixed directions."""
    KL = s.linear_unit()
    law = np.zeros((6, 6))
    for d, k in s.k_law.items():
        law[d, d] = k
    plain = s.arms is None or not np.any(s.arms)
    B0 = s.b_matrix(0) if len(s.nodes) else None
    G0, L0 = (B0.T @ KL @ B0, B0.T @ law @ B0) if plain and B0 is not None else (None, None)
    if s.kind == "Area" and not np.any(s.nodes < 0) and G0 is not None:
        G0[np.abs(G0) < 1e-14 * max(np.abs(G0).max(), 1e-300)] = 0.0  # (a level floor: no round-off off its axes)
        L0[np.abs(L0) < 1e-14 * max(np.abs(L0).max(), 1e-300)] = 0.0
    for k, (nid, t) in enumerate(zip(s.nodes, s.trib)):
        node = am.nodes[int(nid)]
        if G0 is None:
            B = s.b_matrix(k)
            G, L = B.T @ KL @ B, B.T @ law @ B
        else:
            G, L = G0, L0
        if np.any(G):
            _add(node, "spring_global", G * t)
            if s.kind == "Point":  # (the ground end of a joint's own spring settles with the joint's ground displacement)
                T = np.zeros((6, 6))
                T[:3, :3] = T[3:, 3:] = np.eye(3) if node.local_axes is None else node.local_axes
                for pat, dg in node.ground_disp.items():
                    node.ground_force[pat] = node.ground_force.get(pat, np.zeros(6)) + G @ (T.T @ dg) * t
        if np.any(L):
            _add(node, "spring_nl", L * t)
        if s.mass:
            node.mass[:3] += s.mass * t
        if s.fixed:
            _fix(node, s, k)
    if s.weight:
        for pat, mult in am.self_weight.items():
            if mult:
                for nid, t in zip(s.nodes, s.trib):
                    am.add_nodal_load(pat, int(nid), np.array([0, 0, -s.weight * mult * t, 0, 0, 0.0]))


def rigid_zone_springs(am, frame: str, n: int) -> Optional[np.ndarray]:
    """(24 Dec 2026) A frame's own distributed springs across it under its rigid end zones: the element holds them on
    its flexible length only, so a 3 m footing beam between 0.3 m columns had 2.7 m of soil.  The zone moves with its
    joint: its springs are put there, exactly (integral of B^T k B along the zone)."""
    out = None
    for i, e in enumerate(am.object_to_frames.get(frame, [])):
        el = am.frames[e]
        k = np.diag([0.0, el.foundation[1], el.foundation[2]])
        if not np.any(k):
            continue
        for nid, off, a, sign, at in ((el.node_i, el.offset_i, el.rigid_i, 1.0, i), (el.node_j, el.offset_j, el.rigid_j, -1.0, i + 1)):
            if a <= 0:
                continue
            K = np.zeros((6, 6))
            for x, w in zip(0.5 * a * (1 + np.array([-1, 1]) / 3 ** 0.5), (0.5 * a, 0.5 * a)):
                B = np.hstack([el.axes, -el.axes @ skew(np.asarray(off, float) + sign * x * el.axes[0])])
                K += w * B.T @ k @ B
            _add(am.nodes[nid], "spring_global", K)
            out = np.zeros((n, 6, 6)) if out is None else out
            out[at] += K
    return out


def _fix(node, s: SpringSupport, k: int) -> None:
    """The fixed directions of a link as supports of the joint."""
    who = f"{s.kind} {s.object}, link {s.item}"
    if s.arms is not None and np.any(np.abs(s.arms[k]) > 1e-9):
        raise ModelError("FIXED_LINK_AXES", f"{who}: fixed directions need the member's axis on its joints (take its insertion "
                                            "point offset out of the analysis, or give a stiffness instead of Fixed)")
    if node.local_axes is None:
        flags, plain = np.zeros(6, dtype=bool), True
        for b in (0, 3):
            V = s.axes[[d - b for d in s.fixed if b <= d < b + 3]]
            P = V.T @ V if len(V) else np.zeros((3, 3))
            on = np.diag(P) > 0.5
            plain &= bool(np.abs(P - np.diag(on.astype(float))).max() < 1e-9)
            flags[b:b + 3] = on
        if plain:
            node.restraints |= flags
            return
        if np.any(node.restraints):
            raise ModelError("FIXED_LINK_AXES", f"{who}: its fixed directions are inclined to the joint's supports along X, Y, Z "
                                                "(turn the joint's local axes, or give a stiffness instead of Fixed)")
        # an inclined support of its own: the joint takes the link's axes; what it had is in global axes
        T = np.zeros((6, 6))
        T[:3, :3] = T[3:, 3:] = s.axes
        if np.any(node.springs):
            _add(node, "spring_global", np.diag(node.springs))
            for pat, dg in node.ground_disp.items():
                node.ground_force[pat] = node.ground_force.get(pat, np.zeros(6)) + node.springs * dg
            node.springs = np.zeros(6)
        node.ground_disp = {pat: T @ dg for pat, dg in node.ground_disp.items()}
        node.local_axes = s.axes.copy()
    elif not np.allclose(node.local_axes, s.axes, atol=1e-9):
        raise ModelError("FIXED_LINK_AXES", f"{who}: its fixed directions are inclined to the joint's local axes "
                                            "(turn one to the other, or give a stiffness instead of Fixed)")
    for d in s.fixed:
        node.restraints[d] = True


# ------------------------------------------------------------------ from the model's properties
def _link_parts(prop, units, per: float) -> dict:
    """The parts of a link property as a support, per unit (``per``: 1 / its reference length or area, SI)."""
    K, C = np.zeros((6, 6)), np.zeros((6, 6))
    laws, k_law, memory, ways, fixed = {}, {}, {}, {}, []
    linear = []
    for dof in prop.dofs:
        i = DOFS.index(str(dof.dof).upper())
        kq = units.factor("rotational_stiffness" if i > 2 else "translational_stiffness")
        fq, dq = units.factor("moment" if i > 2 else "force"), 1.0 if i > 2 else units.factor("length")
        t = dof.type
        k0 = None
        if t == "Fixed":
            fixed.append(i)
            continue
        if t == "Linear":
            linear.append(i)
            K[i, i], C[i, i] = dof.k * kq * per, dof.c * kq * per
            continue
        if t in ("Gap", "Hook"):
            sign = -1 if t == "Gap" else 1
            laws[i] = Curve.one_way(dof.k * kq * per, sign, dof.open * dq)
            ways[i] = sign
            k0 = dof.k * kq * per if not dof.open else 0.0
        elif t == "MultiLinearElastic":
            c = Curve([p[0] * dq for p in dof.points], [p[1] * fq * per for p in dof.points])
            laws[i] = c
            k0 = float(c(np.zeros(1))[1][0])
        else:  # with memory or rate: an element of the nonlinear domain at each joint
            memory[i] = scaled_dof(dof, per)
            k0 = dof.k * kq * per
            if t == "MultiLinear":
                pts = [p for p in dof.points if p[0] != 0]
                k0 = abs(pts[0][1] * fq / (pts[0][0] * dq)) * per if pts else 0.0
        k_law[i] = dof.k_linear * kq * per if dof.k_linear is not None else k0
    for M, A in ((prop.k_matrix, K), (prop.c_matrix, C)):
        if M is not None:
            A[:] = 0.0
            for i in linear:
                for j in linear:
                    A[i, j] = float(M[i][j]) * matrix_factor(units, i, j) * per
    return dict(K=K, C=C, laws=laws, k_law=k_law, memory=memory, ways=ways, fixed=tuple(sorted(fixed)),
                mass=prop.mass * units.factor("mass") * per, weight=prop.weight * units.factor("force") * per)


def scaled_dof(dof, s: float):
    """A link direction of ``s`` times the strength and stiffness (its deformations as they are)."""
    return dataclasses.replace(dof, k=dof.k * s, c=dof.c * s, yield_force=dof.yield_force * s,
                               points=[(d, f * s) for d, f in dof.points])


def link_axes(axis: str, angle: float) -> np.ndarray:
    """Axes of a grounded link: axis 1 along ``axis``, axis 2 by the rule of the lines, turned by ``angle`` deg about +1."""
    if axis not in AXIAL_DIRECTIONS:
        raise ModelError("SPRING_PROPERTY", f"Unknown axial direction {axis!r} of a link")
    v = np.zeros(3)
    v["XYZ".index(axis[1])] = -1.0 if axis[0] == "-" else 1.0
    return frame_axes(np.zeros(3), v, float(angle))


def _link(model, name: str, who: str):
    prop = model.link_properties.get(name)
    if prop is None:
        raise ModelError("UNKNOWN_LINK_PROPERTY", f"{who}: link property {name!r} is not defined")
    return prop


def point_supports(model, p, nid: int) -> List[SpringSupport]:
    """The supports of a joint's point spring property."""
    U = model.units
    prop = model.point_spring_properties.get(p.spring_property)
    if prop is None:
        raise ModelError("UNKNOWN_SPRING_PROPERTY", f"Point {p.name}: point spring {p.spring_property!r} is not defined")
    nodes, one = np.array([nid]), np.ones(1)
    out = []
    k = list(np.array(prop.stiffness, float) * U.factor("translational_stiffness")) + \
        list(np.array(prop.rotational, float) * U.factor("rotational_stiffness"))
    if any(k):
        out.append(SpringSupport("Point", p.name, prop.name, "Stiffness", np.eye(3), nodes, one, K=np.diag(k)))
    for row in prop.links:
        lk = _link(model, row.link, f"Point spring {prop.name}")
        out.append(SpringSupport("Point", p.name, prop.name, lk.name, link_axes(row.axis, row.angle), nodes, one,
                                 **_link_parts(lk, U, 1.0)))
    return out


def _distributed(model, kind: str, name: str, prop, k3, rot: float, options, axes, nodes, trib, arms) -> SpringSupport:
    U = model.units
    s = SpringSupport(kind, name, prop.name, "Stiffness", axes, np.asarray(nodes, int), np.asarray(trib, float), arms=arms)
    if prop.link is not None:
        lk = _link(model, prop.link, f"{kind} spring {prop.name}")
        per = 1.0 / (lk.ref_length * U.factor("length") if kind == "Line" else lk.ref_area * U.factor("area"))
        s.item = lk.name
        for key, v in _link_parts(lk, U, per).items():
            setattr(s, key, v)
        return s
    for i, v in enumerate(k3):
        opt = options.get(i, "None")
        if opt == "None" or not v:
            s.K[i, i] = v
        else:
            s.ways[i] = -1 if opt == "Compression Only" else 1
            s.laws[i] = Curve.one_way(v, s.ways[i])
            s.k_law[i] = v
    s.K[3, 3] = rot
    return s


def line_support(model, f, axes, nodes, trib, arms=None) -> SpringSupport:
    prop = model.line_spring_properties.get(f.spring_property)
    if prop is None:
        raise ModelError("UNKNOWN_SPRING_PROPERTY", f"Frame {f.name}: line spring {f.spring_property!r} is not defined")
    k3 = np.array(prop.stiffness, float) * model.units.factor("force_per_area")
    return _distributed(model, "Line", f.name, prop, k3, prop.rotational * model.units.factor("force"),
                        {1: prop.nonlinear2, 2: prop.nonlinear3}, axes, nodes, trib, arms)


def area_support(model, a, axes, nodes, trib) -> SpringSupport:
    prop = model.area_spring_properties.get(a.spring_property)
    if prop is None:
        raise ModelError("UNKNOWN_SPRING_PROPERTY", f"Area {a.name}: area spring {a.spring_property!r} is not defined")
    k3 = np.array(prop.stiffness, float) * model.units.factor("weight_per_volume")
    return _distributed(model, "Area", a.name, prop, k3, 0.0, {2: prop.nonlinear3}, axes, nodes, trib, None)


def line_pieces(model, f, L: float, EI: Sequence[float]) -> int:
    """How many pieces a frame on a line spring is cut into for the analysis: an eighth of the characteristic
    length (4 E I / k)^(1/4) at most, 0.5 m at most, 4 at least, 200 at most (a long beam under a point load then has
    its deflection and moment within 0.5 % of the closed solution)."""
    prop = model.line_spring_properties.get(f.spring_property)
    if prop is None or L <= 0:
        return 1
    h = 0.5
    U = model.units
    if prop.link is None:
        k = [prop.stiffness[1] * U.factor("force_per_area"), prop.stiffness[2] * U.factor("force_per_area")]
    else:
        lk = model.link_properties.get(prop.link)
        parts = _link_parts(lk, U, 1.0 / (lk.ref_length * U.factor("length"))) if lk is not None else None
        k = [parts["K"][i, i] + max([parts["k_law"].get(i, 0.0)] + ([float(np.abs(parts["laws"][i].k).max())]
             if i in parts["laws"] else [])) for i in (1, 2)] if parts else [0.0, 0.0]
    for ki, ei in zip(k, EI):
        if ki > 0 and ei > 0:
            h = min(h, 0.125 * (4.0 * ei / ki) ** 0.25)
    return int(min(max(np.ceil(L / h - 1e-9), 4), 200))


__all__ = ["Curve", "SpringSupport", "put_on_joints", "point_supports", "line_support", "area_support", "link_axes",
           "line_pieces", "scaled_dof", "rigid_zone_springs", "DOFS"]
