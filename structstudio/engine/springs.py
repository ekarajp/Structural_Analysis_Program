"""Springs in the solution: one-way and multilinear supports of the nonlinear cases, and the force of every spring.

:class:`Contacts` - the laws without memory (compression only, tension only, gap, hook, multilinear elastic) of all
springs, evaluated together: f = law(b . u) along a direction b of a joint.  With no memory the state is that of the
displacements alone: nothing to commit, unloading and re-contact follow by themselves.

:class:`SpringRows` - every spring at every joint as a row: its deformations and forces from the displacements of a
case, a step or a mode, in the spring's own axes.

:class:`SupportLink` - a link direction with memory or damping at one joint (an element of the nonlinear domain).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from ..mesh.geometry import skew
from .nonlinear.elements import Link


class Contacts:
    def __init__(self, am):
        rows, cols, vals, self.groups = [], [], [], []
        m = 0
        for s in am.supports:
            for d, curve in s.laws.items():
                n = len(s.nodes)
                for k in range(n):
                    b = s.b_matrix(k)[d]
                    nz = np.nonzero(b)[0]
                    rows += [m + k] * len(nz)
                    cols += (6 * int(s.nodes[k]) + nz).tolist()
                    vals += b[nz].tolist()
                self.groups.append((np.arange(m, m + n), curve, np.asarray(s.trib, float)))
                m += n
        self.m = m
        self.B = sparse.csr_matrix((vals, (rows, cols)), shape=(m, 6 * am.n_nodes))
        self.f = np.zeros(m)
        k0 = np.zeros(m)
        for idx, curve, t in self.groups:
            k0[idx] = curve(np.zeros(len(idx)))[1] * t
        self.k0 = k0

    def bind(self, Afree) -> list:
        """The rows in the free coordinates; returns the pairs of free equations they join (for the pattern)."""
        self.Bf = (self.B @ Afree).tocsr()
        self.BfT = self.Bf.T.tocsr()
        r, i, j, v = [], [], [], []
        B = self.Bf
        for k in range(self.m):
            c, x = B.indices[B.indptr[k]:B.indptr[k + 1]], B.data[B.indptr[k]:B.indptr[k + 1]]
            a, b = np.meshgrid(c, c, indexing="ij")
            i.append(a.ravel())
            j.append(b.ravel())
            v.append(np.outer(x, x).ravel())
            r.append(np.full(len(c) ** 2, k))
        cat = lambda q, t: np.concatenate(q) if q else np.zeros(0, t)  # noqa: E731
        self._row, self._i, self._j, self._v = cat(r, int), cat(i, np.int64), cat(j, np.int64), cat(v, float)
        return self._i, self._j

    def place(self, pos: np.ndarray, size: int) -> None:
        self._pos, self._size = pos, size

    def law(self, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f, k = np.zeros(self.m), np.zeros(self.m)
        for idx, curve, t in self.groups:
            a, b = curve(d[idx])
            f[idx], k[idx] = a * t, b * t
        return f, k

    def tangent(self, k: np.ndarray) -> np.ndarray:
        return np.bincount(self._pos, self._v * k[self._row], minlength=self._size)

    def full_forces(self, u_full: np.ndarray) -> np.ndarray:
        """Force of the structure on the springs over all DOFs."""
        return self.B.T @ self.law(self.B @ u_full)[0]


class SupportLink(Link):
    """Directions with memory (``materials``) and coupled damping ``C`` (6 x 6 local) of a spring at one joint.
    ``B``: local deformations from the joint's displacements; ``row``: its row in :class:`SpringRows`."""

    kind = "Support"

    def __init__(self, link_id, node, B, materials, C, name, row):
        super().__init__(link_id, node, None, np.eye(3), materials, name)
        self.Tg = B
        self.C6 = C if C is not None and np.any(C) else None
        self.Cg = B.T @ self.C6 @ B if self.C6 is not None else None
        self.rate_dependent = self.rate_dependent or self.C6 is not None
        self.row = row

    def set_trial(self, ug, vg=None):
        super().set_trial(ug, vg)
        if self.C6 is not None:
            fc = self.C6 @ (self.Tg @ vg) if vg is not None else np.zeros(6)
            self.f = self.f + fc
            self.p = self.p + self.Tg.T @ fc
            self.c = self.Cg if self.c is None else self.c + self.Cg


class SpringRows:
    """Every spring at every joint, in the order of ``am.supports``."""

    def __init__(self, am, asm=None):
        """``asm``: the assembler - a frame's own distributed springs then give their forces consistent with its
        deflected shape (their resultant is the reaction); without it, those of the joints' tributary lengths."""
        self.am = am
        self.supports = list(am.supports)
        self.elements = {}
        for k, s in enumerate(self.supports):
            if asm is not None and not s.lumped:
                self.elements[k] = [(i, asm.frames[e].foundation_stiffness_global(), asm.frames[e].el.nodes)
                                    for i, e in enumerate(am.object_to_frames[s.object])]
        self.start = np.cumsum([0] + [len(s.nodes) for s in self.supports])
        self.n = int(self.start[-1])
        rows, cols, vals = [], [], []
        for s, r0 in zip(self.supports, self.start):
            same = s.arms is None or not np.any(s.arms)
            B0 = s.b_matrix(0) if same and len(s.nodes) else None
            for k, nid in enumerate(s.nodes):
                B = B0 if same else s.b_matrix(k)
                i, j = np.nonzero(B)
                rows += (6 * (r0 + k) + i).tolist()
                cols += (6 * int(nid) + j).tolist()
                vals += B[i, j].tolist()
        self.B = sparse.csr_matrix((vals, (rows, cols)), shape=(6 * self.n, 6 * am.n_nodes))
        self.node = np.concatenate([s.nodes for s in self.supports]).astype(int) if self.supports else np.zeros(0, int)
        self.trib = np.concatenate([s.trib for s in self.supports]) if self.supports else np.zeros(0)
        self.nonlinear = any(s.nonlinear for s in self.supports)

    def parts(self):
        for s, a, b in zip(self.supports, self.start[:-1], self.start[1:]):
            yield s, slice(int(a), int(b))

    def deformations(self, u_full: np.ndarray, ground: Optional[np.ndarray] = None) -> np.ndarray:
        """``ground``: how far the ground end of each spring has moved (:meth:`ground_of`)."""
        D = (self.B @ np.asarray(u_full, float).reshape(-1)).reshape(-1, 6)
        return D if ground is None else D - ground

    def ground_of(self, loads: Dict[str, float]) -> Optional[np.ndarray]:
        """The movement of the ground end of the springs (n, 6), local, under the ground displacements of the load patterns
        ``loads`` {pattern: factor}: of the springs given to the joints themselves (the soil along a frame or under a shell
        does not follow one joint's).  None when there is none."""
        out = None
        for s, sl in self.parts():
            if s.kind != "Point":
                continue
            for k, nid in enumerate(s.nodes):
                node = self.am.nodes[int(nid)]
                for pat, f in loads.items():
                    dg = node.ground_disp.get(pat)
                    if not f or dg is None or not np.any(dg):
                        continue
                    T = np.zeros((6, 6))
                    T[:3, :3] = T[3:, 3:] = np.eye(3) if node.local_axes is None else node.local_axes
                    out = np.zeros((self.n, 6)) if out is None else out
                    out[sl.start + k] += f * (s.b_matrix(k) @ (T.T @ dg))
        return out

    def linear(self, u_full: np.ndarray, ground: Optional[np.ndarray] = None) -> np.ndarray:
        """Force of the object on each spring (n, 6), local, in linear analyses (one-way springs acting both ways)."""
        D = self.deformations(u_full, ground)
        F = np.zeros_like(D)
        for s, sl in self.parts():
            F[sl] = (D[sl] @ s.linear_unit().T) * s.trib[:, None]
        return self._consistent(F, u_full)

    def _consistent(self, F: np.ndarray, u_full) -> np.ndarray:
        if not self.elements:
            return F
        U = np.asarray(u_full, float).reshape(-1, 6)
        for k, els in self.elements.items():
            s, r0 = self.supports[k], int(self.start[k])
            G = np.zeros((len(s.nodes), 6))
            for i, Kf, (a, b) in els:
                p = Kf @ np.concatenate([U[a], U[b]])
                G[i] += p[:6]
                G[i + 1] += p[6:]
            if s.zones is not None:
                G += np.einsum("kij,kj->ki", s.zones, U[s.nodes])
            for i in range(len(G)):  # (at the member's axis, in its axes)
                F[r0 + i] = np.linalg.solve(s.b_matrix(i).T, G[i])
        return F

    def laws(self, u_full: np.ndarray, memory: Optional[np.ndarray] = None) -> np.ndarray:
        """The same with the springs' own laws; ``memory``: the forces of the directions with memory / damping (n, 6)."""
        D = self.deformations(u_full)
        F = np.zeros_like(D)
        for s, sl in self.parts():
            F[sl] = (D[sl] @ s.K.T) * s.trib[:, None]
            for d, curve in s.laws.items():
                F[sl, d] += curve(D[sl, d])[0] * s.trib
        F = self._consistent(F, u_full)
        return F if memory is None else F + memory

    def memory_of(self, links) -> Optional[np.ndarray]:
        """The forces of the :class:`SupportLink` elements of a domain, as rows; None without any."""
        out = None
        for lk in links:
            if isinstance(lk, SupportLink):
                out = np.zeros((self.n, 6)) if out is None else out
                out[lk.row] += lk.f
        return out

    def objects(self) -> List[Tuple[str, str]]:
        """(kind, object) in order, each once."""
        return list(dict.fromkeys((s.kind, s.object) for s in self.supports))

    def totals(self, F: np.ndarray) -> np.ndarray:
        """(objects, 6): the resultant on the structure (-F) of each object's springs, global, about the origin."""
        if getattr(self, "_T", None) is None:
            place = {k: i for i, k in enumerate(self.objects())}
            rows, cols, vals = [], [], []
            for s, sl in self.parts():
                g = place[(s.kind, s.object)]
                for k, i in enumerate(range(sl.start, sl.stop)):
                    M = np.eye(6)
                    M[3:, :3] = skew(np.asarray(self.am.nodes[self.node[i]].xyz, float))
                    A = -M @ s.b_matrix(k).T
                    a, b = np.nonzero(A)
                    rows += (6 * g + a).tolist()
                    cols += (6 * i + b).tolist()
                    vals += A[a, b].tolist()
            self._T = sparse.csr_matrix((vals, (rows, cols)), shape=(6 * len(place), 6 * self.n))
        return (self._T @ np.asarray(F, float).reshape(-1)).reshape(-1, 6)


class SpringEnvelope:
    """The extremes of every spring's deformations and forces over every step of a time history."""

    def __init__(self, am, asm=None, linear: bool = False):
        self.rows = SpringRows(am, asm) if am.supports else None
        self.linear = linear
        self.d = self.f = self.t = None

    def update(self, u_full, links=()) -> None:
        r = self.rows
        if r is None or not r.n:
            return
        u = np.asarray(u_full, float).reshape(-1)
        D = r.deformations(u)
        F = r.linear(u) if self.linear else r.laws(u, None)
        mem = r.memory_of(links)
        if mem is not None:
            F = F + mem
        T = r.totals(F)
        if self.d is None:
            self.d, self.f, self.t = [D.copy(), D.copy()], [F.copy(), F.copy()], [T.copy(), T.copy()]
        else:
            np.maximum(self.t[0], T, out=self.t[0])
            np.minimum(self.t[1], T, out=self.t[1])
            np.maximum(self.d[0], D, out=self.d[0])
            np.minimum(self.d[1], D, out=self.d[1])
            np.maximum(self.f[0], F, out=self.f[0])
            np.minimum(self.f[1], F, out=self.f[1])

    def as_dict(self) -> dict:
        if self.d is None:
            return {}
        return {"spring_d_max": self.d[0], "spring_d_min": self.d[1], "spring_f_max": self.f[0], "spring_f_min": self.f[1],
                "spring_t_max": self.t[0], "spring_t_min": self.t[1]}


def support_links(am, builder, linear: bool) -> List[SupportLink]:
    """The elements of the springs with memory or damping: at every joint of them.  ``linear``: a linear time
    history - the damping only (their linear stiffness is in the joints)."""
    from ..mesh.supports import scaled_dof
    out: List[SupportLink] = []
    row = 0
    for s in am.supports:
        damp = np.any(s.C)
        if damp or (s.memory and not linear):
            for k, (nid, t) in enumerate(zip(s.nodes, s.trib)):
                mats = {} if linear else {d: builder._link_material(scaled_dof(dof, float(t))) for d, dof in s.memory.items()}
                out.append(SupportLink(1_000_000 + row + k, int(nid), s.b_matrix(k), mats, s.C * t if damp else None,
                                       f"{s.object}: {s.item}", row + k))
        row += len(s.nodes)
    return out


def wrong_way(rows: SpringRows, F: np.ndarray) -> Tuple[int, int]:
    """(one-way springs pulled the way they cannot act, one-way springs) of the forces of a linear case."""
    bad = total = 0
    top = float(np.abs(F).max()) if F.size else 0.0
    for s, sl in rows.parts():
        for d, sign in s.ways.items():
            f = F[sl, d] * sign
            bad += int(np.count_nonzero(f < -1e-9 * top))
            total += len(s.nodes)
    return bad, total


__all__ = ["Contacts", "SupportLink", "SpringRows", "SpringEnvelope", "support_links", "wrong_way"]
