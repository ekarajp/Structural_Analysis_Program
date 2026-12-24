"""Nonlinear finite element domain over the linear engine's DOF numbering.

The free equations are the same as in the linear engine: rigid diaphragms
are master-slave constraints, restrained / inactive DOFs are removed
(``u_full = A u_free``).  Shells, elastic frames and joint springs keep their
linear stiffness in one constant sparse matrix; only nonlinear frames and
links are evaluated element by element.  Elastic frames get the P-Delta
string stiffness of their current axial force when the analysis is
geometrically nonlinear, exactly like the nonlinear frames.
"""
from __future__ import annotations

import copy as _copy
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.linalg.blas import dnrm2

from ...mesh.analysis_model import ElementLoad
from ..assembly import Assembler, node_transform
from .elements import ElementNonConvergence, Link, NLFrame


def _scale_load(ld: ElementLoad, sf: float) -> ElementLoad:
    return ElementLoad(ld.pattern, ld.kind, ld.load_type, ld.x_a, ld.x_b, ld.value_a * sf, ld.value_b * sf)


class NonlinearDomain:
    monitor = None  # (monitor.Monitor of the running case)
    _extent = None

    def extent(self) -> float:
        """The largest dimension of the model (m), at least 1."""
        if self._extent is None:
            xyz = np.asarray(self.am.coords(), float)
            self._extent = max(float(np.max(np.ptp(xyz, axis=0))) if len(xyz) else 1.0, 1.0)
        return self._extent

    def __init__(self, asm: Assembler, nl_frames: Dict[int, NLFrame], links: Sequence[Link] = (),
                 geometry: str = "None", patterns: Iterable[str] = (), walls: Sequence = (), linear_springs: bool = False):
        """``linear_springs``: a linear analysis - one-way and other nonlinear springs act by their linear stiffness."""
        self.asm = asm
        self.am = asm.am
        self.dofs = asm.dofs
        self.nl_frames = dict(nl_frames)
        self.links = list(links)
        # (22 Dec 2026) nonlinear wall elements (wall.NLWallShell): each replaces the linear shell
        # element of the same id
        self.walls = list(walls)
        self.elements = list(self.nl_frames.values()) + self.links + self.walls
        # (22 Dec 2026) interacting hinges on polyhedral yield surfaces (pmm_hinge.CoupledHinge itself)
        self.faceted = any(type(c).__name__ == "CoupledHinge" for e in self.nl_frames.values()
                           for c in getattr(e, "chinges", ()) or ())
        self.geometry = geometry.lower().replace("-", "")
        # (24 Dec 2026) the one-way / multilinear elastic springs (engine.springs)
        from ..springs import Contacts
        self.linear_springs = bool(linear_springs)
        self.contacts = None
        if not linear_springs and any(s.laws for s in self.am.supports):
            self.contacts = Contacts(self.am)
        d = self.dofs
        T = d.T.tocsc()
        self.Afree = T[:, d.free].tocsr()  # full x free
        self.AfreeT = self.Afree.T.tocsr()
        self.n = d.n_free
        self.n_full = d.n_full
        # element DOF lists (full numbering)
        for e in self.elements:
            e.dofs = np.concatenate([np.arange(6 * n, 6 * n + 6) for n in e.nodes])
        self._build_linear()
        M = asm.mass_full()
        self.M_full = M
        self.M = (self.AfreeT @ sparse.diags(M) @ self.Afree).tocsr()
        self._build_pattern()
        self._pattern_cache: Dict[str, np.ndarray] = {}
        self._elem_loads_cache: Dict[str, Dict[int, List[ElementLoad]]] = {}
        self.factors: Dict[str, float] = {}
        self.load_norm = 0.0
        # state
        self.u = np.zeros(self.n)
        self.u_c = np.zeros(self.n)
        self.R_full = np.zeros(self.n_full)
        self._K_init = None

    # ------------------------------------------------------------ linear part
    def _build_linear(self):
        asm = self.asm
        n_full = self.n_full
        rows, cols, vals = [], [], []
        self.linear_frames = [fe for fe in asm.frames if fe.el.id not in self.nl_frames]
        # (24 Dec 2026) the frame springs of members that are elements of their own (hinges, fibers, limits): their
        # elements have none - they were lost, and the base reaction showed soil that was not in the equations
        self.nl_foundation = {}
        for eid in self.nl_frames:
            fe = asm.frames[eid]
            Kf = fe.foundation_stiffness_global()
            if Kf is not None:
                self.nl_foundation[eid] = Kf
                dd = asm._element_dofs(fe.el.nodes)
                r, c = np.meshgrid(dd, dd, indexing="ij")
                rows.append(r.ravel())
                cols.append(c.ravel())
                vals.append(Kf.ravel())
        for fe in self.linear_frames:
            K = fe.stiffness_global()
            dd = asm._element_dofs(fe.el.nodes)
            r, c = np.meshgrid(dd, dd, indexing="ij")
            rows.append(r.ravel())
            cols.append(c.ravel())
            vals.append(K.ravel())
        replaced = {w.replaces_shell for w in self.walls}
        shell_parts = list(asm.shell_stiffness_parts(
            [se for se in asm.shells if se.el.id not in replaced] if replaced else None))
        for node in self.am.nodes:
            if not node.has_springs():
                continue
            Tn = node_transform(node)
            Kn = Tn.T @ np.diag(node.springs) @ Tn
            if node.spring_global is not None:
                Kn = Kn + node.spring_global
            if node.spring_nl is not None and not self.linear_springs:
                Kn = Kn - node.spring_nl
                Kn[np.abs(Kn) <= 1e-12 * np.abs(node.spring_nl).max()] = 0.0
            r, c = np.nonzero(Kn)
            rows.append(6 * node.id + r)
            cols.append(6 * node.id + c)
            vals.append(Kn[r, c])
        if rows:
            shell_parts.append(sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                                 shape=(n_full, n_full)).tocsr())
        from ..assembly import sum_csr
        K = sum_csr(shell_parts, n_full)
        self.K_lin_full = K
        self.K_lin = (self.AfreeT @ K @ self.Afree).tocsr()
        # P-Delta strings of the elastic frames: N = Nrow . u + N0(loads); Kg = sum N_e G_e
        self._pd_avail = bool(self.linear_frames)
        self._pd = self.geometry in ("pdelta",) and self._pd_avail
        if self._pd_avail:
            nr, nc, nv = [], [], []
            gr, gc, gv, ge = [], [], [], []
            for k, fe in enumerate(self.linear_frames):
                kin = fe.kin
                Kc, _, _ = fe.condense(fe.local_stiffness_unreleased())
                Ag = kin.R12 @ kin.T_off
                row = -(Kc[0] @ Ag)  # N (tension +) = -f[0]
                dd = asm._element_dofs(fe.el.nodes)
                nz = np.nonzero(row)[0]
                nr += [k] * len(nz)
                nc += list(dd[nz])
                nv += list(row[nz])
                S = np.zeros((12, 12))
                g = 1.0 / kin.Lf
                for a, b in ((1, 7), (2, 8)):
                    S[a, a] += g
                    S[b, b] += g
                    S[a, b] -= g
                    S[b, a] -= g
                A = kin.T_rigid @ kin.R12 @ kin.T_off
                G = A.T @ S @ A
                r, c = np.meshgrid(dd, dd, indexing="ij")
                gr.append(r.ravel())
                gc.append(c.ravel())
                gv.append(G.ravel())
                ge.append(np.full(144, k))
            self._N_mat = sparse.csr_matrix((nv, (nr, nc)), shape=(len(self.linear_frames), n_full))
            self._G_rows = np.concatenate(gr)
            self._G_cols = np.concatenate(gc)
            self._G_vals = np.concatenate(gv)
            self._G_elem = np.concatenate(ge)
            self._N0 = np.zeros(len(self.linear_frames))

    def _build_pattern(self):
        """Fixed sparsity pattern of the free tangent and the scatter maps of every
        element (element DOFs -> free equations through the constraint matrix)."""
        Af = self.Afree.tocsr()
        n = self.n
        keys = []
        K = self.K_lin.tocoo()
        keys.append(K.row.astype(np.int64) * n + K.col)
        Mc = self.M.tocoo()
        keys.append(Mc.row.astype(np.int64) * n + Mc.col)
        for e in self.elements:
            sub = Af[e.dofs]
            cols = np.unique(sub.indices)
            e._cols = cols
            e._E = sub[:, cols].toarray()  # (12, m)
            r, c = np.meshgrid(cols, cols, indexing="ij")
            keys.append(r.ravel().astype(np.int64) * n + c.ravel())
        if self._pd_avail:
            Gf = []
            for k, fe in enumerate(self.linear_frames):
                d = self.asm._element_dofs(fe.el.nodes)
                sub = Af[d]
                cols = np.unique(sub.indices)
                E = sub[:, cols].toarray()
                G = self._G_vals[self._G_elem == k].reshape(12, 12)
                Gf.append((cols, E.T @ G @ E))
                r, c = np.meshgrid(cols, cols, indexing="ij")
                keys.append(r.ravel().astype(np.int64) * n + c.ravel())
        if self.contacts is not None:
            # (64-bit, as every key here: row * n + column passes 2^31 from 46 341 equations on - a mat of 88 x 88 pieces)
            ci, cj = (np.asarray(v, dtype=np.int64) for v in self.contacts.bind(self.Afree))
            keys.append(ci * n + cj)
        allk = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
        rows, cols = allk // n if n else allk, allk % n if n else allk
        self._P_keys = allk
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.add.at(indptr, rows + 1, 1)
        self._P_indptr = np.cumsum(indptr)
        self._P_indices = cols.astype(np.int64)
        self._K_lin_data = np.zeros(len(allk))
        self._K_lin_data[np.searchsorted(allk, K.row.astype(np.int64) * n + K.col)] += 0.0
        np.add.at(self._K_lin_data, np.searchsorted(allk, K.row.astype(np.int64) * n + K.col), K.data)
        if self.contacts is not None:
            self.contacts.place(np.searchsorted(allk, ci * n + cj), len(allk))
        self.M_data = np.zeros(len(allk))
        np.add.at(self.M_data, np.searchsorted(allk, Mc.row.astype(np.int64) * n + Mc.col), Mc.data)
        for e in self.elements:
            r, c = np.meshgrid(e._cols, e._cols, indexing="ij")
            e._pos = np.searchsorted(allk, r.ravel().astype(np.int64) * n + c.ravel())
        if self._pd_avail:
            gpos, gval, gel = [], [], []
            for k, (cols_k, Gk) in enumerate(Gf):
                r, c = np.meshgrid(cols_k, cols_k, indexing="ij")
                gpos.append(np.searchsorted(allk, r.ravel().astype(np.int64) * n + c.ravel()))
                gval.append(Gk.ravel())
                gel.append(np.full(Gk.size, k))
            self._Gf_pos = np.concatenate(gpos)
            self._Gf_val = np.concatenate(gval)
            self._Gf_el = np.concatenate(gel)
            self._N_free = (self._N_mat @ self.Afree).tocsr()
            self._Kg_free_pattern = None

    def set_geometry(self, geometry: str):
        """Geometric nonlinearity of the next analysis: "None", "PDelta" or
        "Corotational" (large displacements; every frame must then be an element
        of the domain, see :class:`NonlinearRunner`)."""
        g = (geometry or "None").lower().replace("-", "").replace(" ", "").replace("_", "")
        if g in ("largedisplacement", "largedisplacements", "pdeltalargedisplacements", "corot"):
            g = "corotational"
        if g not in ("none", "pdelta", "linear", "corotational"):
            raise ValueError(f"Geometric nonlinearity {geometry!r} is not supported (None, PDelta, Corotational)")
        if g == "corotational" and self.linear_frames:
            raise ValueError("Corotational analysis needs every frame as a nonlinear element; start the chain of "
                             "cases with geometric nonlinearity 'Corotational'")
        self.geometry = {"pdelta": "pdelta", "corotational": "corotational"}.get(g, "none")
        self._pd = self.geometry == "pdelta" and self._pd_avail
        for e in self.nl_frames.values():
            e.set_geometry({"pdelta": "pdelta", "corotational": "corotational"}.get(self.geometry, "linear"))
        for w in self.walls:  # (fiber walls: their equivalent frame; P-Delta, else linear)
            if hasattr(w, "set_geometry"):
                w.set_geometry("pdelta" if self.geometry == "pdelta" else "linear")
        self._K_init = None

    def _csr(self, data):
        return sparse.csr_matrix((data, self._P_indices, self._P_indptr), shape=(self.n, self.n))

    # ------------------------------------------------------------------ loads
    def _pattern_vector(self, pattern: str) -> np.ndarray:
        """Full load vector of a pattern without the span loads of nonlinear frames
        (those are carried inside the elements)."""
        if pattern not in self._pattern_cache:
            F = self.asm.load_vector_full(pattern).copy()
            self._total_cache = getattr(self, "_total_cache", {})
            self._total_cache[pattern] = self.AfreeT @ F  # every load as equivalent joint load
            sw = self.am.self_weight.get(pattern, 0.0)
            per_elem = {}
            for eid, e in self.nl_frames.items():
                loads = e.fe.element_loads(pattern, sw, self.am.gravity)
                if loads:
                    f, _ = e.fe.load_vector_global(loads)
                    F[e.dofs] -= f
                    per_elem[eid] = loads
            self._pattern_cache[pattern] = F
            self._elem_loads_cache[pattern] = per_elem
            if self._pd_avail:
                n0 = np.zeros(len(self.linear_frames))
                for k, fe in enumerate(self.linear_frames):
                    loads = fe.element_loads(pattern, sw, self.am.gravity)
                    if loads:
                        _, fc, _ = fe.condense(fe.local_stiffness_unreleased(), fe.fixed_end_load_vector(loads))
                        n0[k] = fc[0]
                self._n0_cache = getattr(self, "_n0_cache", {})
                self._n0_cache[pattern] = n0
        return self._pattern_cache[pattern]

    def set_factors(self, factors: Dict[str, float]):
        """Current pattern multipliers (gravity held constant, lateral scaled ...)."""
        self.factors = {p: f for p, f in factors.items() if f != 0.0}
        F = np.zeros(self.n_full)
        for p, f in self.factors.items():
            F += f * self._pattern_vector(p)
        self.F_full = F
        self.F = self.AfreeT @ F
        Ft = np.zeros(self.n)
        for p, f in self.factors.items():
            Ft += f * self._total_cache[p]
        # reference force for relative convergence tests (span loads of nonlinear members included)
        self.load_norm = float(dnrm2(Ft)) if Ft.size else 0.0
        loads: Dict[int, List[ElementLoad]] = {}
        for p, f in self.factors.items():
            for eid, lds in self._elem_loads_cache[p].items():
                loads.setdefault(eid, []).extend(_scale_load(ld, f) for ld in lds)
        for eid, e in self.nl_frames.items():
            e.set_loads(loads.get(eid, []))
        self.elem_loads = loads
        if self._pd_avail:
            n0 = np.zeros(len(self.linear_frames))
            for p, f in self.factors.items():
                n0 += f * self._n0_cache[p]
            self._N0 = n0

    def frame_loads_scaled(self) -> Dict[int, list]:
        """Span loads of every frame element for the current factors (for station forces)."""
        out: Dict[int, list] = {}
        for p, f in self.factors.items():
            sw = self.am.self_weight.get(p, 0.0)
            for fe in self.asm.frames:
                for ld in fe.element_loads(p, sw, self.am.gravity):
                    out.setdefault(fe.el.id, []).append(_scale_load(ld, f))
        return out

    # --------------------------------------------------------------- response
    def full(self, u_free: np.ndarray) -> np.ndarray:
        return self.Afree @ u_free

    def resisting(self, u: np.ndarray, v: Optional[np.ndarray] = None, tangent: bool = True):
        """Internal force R(u) (free) and tangent K (sparse, free).  Also returns the
        element damping tangent (rate dependent links) or None."""
        if self.monitor is not None:
            self.monitor.beat()  # (progress; raises when the run is cancelled)
        R = self.K_lin @ u
        data = self._K_lin_data.copy() if tangent else None
        cdata = None
        for e in self.elements:
            E = e._E
            ue = E @ u[e._cols]
            ve = None if v is None else E @ v[e._cols]
            e.set_trial(ue, ve)
            R[e._cols] += E.T @ e.p
            if tangent:
                data[e._pos] += (E.T @ e.k @ E).ravel()
                c = getattr(e, "c", None)
                if c is not None:
                    if cdata is None:
                        cdata = np.zeros_like(data)
                    cdata[e._pos] += (E.T @ c @ E).ravel()
        if self.contacts is not None:
            f, k = self.contacts.law(self.contacts.Bf @ u)
            R += self.contacts.BfT @ f
            if tangent:
                data += self.contacts.tangent(k)
        if self._pd:
            N = self._N_free @ u + self._N0
            self._N_lin = N
            gdata = np.bincount(self._Gf_pos, self._Gf_val * N[self._Gf_el], minlength=len(self._P_keys))
            R += self._csr(gdata) @ u
            if tangent:
                data += gdata
        self._u_last = u
        if not tangent:
            return R, None, None
        return R, self._csr(data), (self._csr(cdata) if cdata is not None else None)

    def resisting_full(self, u: np.ndarray) -> np.ndarray:
        """Internal force over the full DOF set (for reactions); uses the element
        states of the last :meth:`resisting` call at ``u``."""
        uf = self.Afree @ u
        R = self.K_lin_full @ uf
        for e in self.elements:
            R[e.dofs] += e.p
        if self.contacts is not None:
            R += self.contacts.full_forces(uf)
        if self._pd:
            N = self._N_free @ u + self._N0
            gv = self._G_vals * N[self._G_elem]
            Kg = sparse.coo_matrix((gv, (self._G_rows, self._G_cols)), shape=(self.n_full,) * 2).tocsr()
            R += Kg @ uf
        return R

    def initial_stiffness(self) -> sparse.csr_matrix:
        if self._K_init is None:
            data = self._K_lin_data.copy()
            for e in self.elements:
                E = e._E
                data[e._pos] += (E.T @ e.initial_stiffness_global() @ E).ravel()
            if self.contacts is not None:
                data += self.contacts.tangent(self.contacts.k0)
            self._K_init = self._csr(data)
        return self._K_init

    # ----------------------------------------------------------------- state
    def commit(self):
        for e in self.elements:
            e.commit()
            if hasattr(e, "commit_geometry"):
                e.commit_geometry()
        self.u_c = self.u.copy()

    def revert(self):
        for e in self.elements:
            e.revert()
        self.u = self.u_c.copy()

    def snapshot(self) -> "NonlinearDomain":
        return _copy.deepcopy(self)

    # -------------------------------------------------------------- recovery
    def reactions(self, u_full: np.ndarray, R_full: np.ndarray, F_full: np.ndarray,
                  inertia_full: Optional[np.ndarray] = None) -> Dict[int, np.ndarray]:
        """Support reactions (global, force the support applies to the structure) for
        restrained joints, joint springs and grounded links."""
        am = self.am
        res = R_full - F_full
        if inertia_full is not None:
            res = res + inertia_full
        out: Dict[int, np.ndarray] = {}
        support_res = self.asm.support_residual(res)
        law = self.contacts.full_forces(u_full) if self.contacts is not None else None
        for node in am.nodes:
            if np.any(node.restraints) or node.has_springs():
                Tn = node_transform(node)
                sl = slice(6 * node.id, 6 * node.id + 6)
                r_l = support_res(node, Tn)  # with the constrained nodes hanging on it
                u_l = Tn @ u_full[sl]
                r = np.zeros(6)
                sel = node.restraints.astype(bool)
                r[sel] = r_l[sel]
                g = Tn @ (-node.spring_global @ u_full[sl]) if node.spring_global is not None else np.zeros(6)
                if node.spring_nl is not None and not self.linear_springs:
                    g = g + Tn @ (node.spring_nl @ u_full[sl])
                if law is not None:
                    g = g - Tn @ law[sl]
                for k in range(6):
                    if not node.restraints[k]:
                        r[k] = (-node.springs[k] * u_l[k] if node.springs[k] > 0 else 0.0) + g[k]
                out[node.id] = Tn.T @ r
        for lk in self.links:
            if len(lk.nodes) == 1:
                nid = lk.nodes[0]
                out[nid] = out.get(nid, np.zeros(6)) - lk.p
        return out

    def frame_end_forces(self, u_full: np.ndarray) -> np.ndarray:
        """Local end forces (n_frames, 12) of every frame element at the current state."""
        out = np.zeros((len(self.am.frames), 12))
        loads = self.frame_loads_scaled()
        for fe in self.asm.frames:
            eid = fe.el.id
            if eid in self.nl_frames:
                out[eid] = self.nl_frames[eid].end_forces_local()
                if eid in self.nl_foundation:  # (with the soil along it, as an elastic member's)
                    out[eid] = out[eid] + fe.local_end_forces(self.nl_foundation[eid] @ u_full[self.asm._element_dofs(fe.el.nodes)])
            else:
                d = self.asm._element_dofs(fe.el.nodes)
                out[eid] = fe.end_forces_local(u_full[d], loads.get(eid, []))
        return out

    def shell_resultants(self, u_full: np.ndarray, shells=None) -> dict:
        """Resultants of the shells; a nonlinear wall's membrane forces (F11 F22 F12) are its own -
        the element's last state (the converged one when called after a step)."""
        res = self.asm.shell_resultants(u_full, shells)
        if not self.walls:
            return res
        from ..elements import shell as S
        pos = res._index() if hasattr(res, "_index") else None
        s3 = np.sqrt(3.0)
        ext = np.array([[S._shape(s3 * a, s3 * b)[0][k] for k in range(4)]
                        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        order = [0, 2, 3, 1]
        for w in self.walls:
            if pos is not None:
                k = pos.get(int(w.id))
                if k is None:
                    continue
                Fw = w.membrane(res.F[k]) if hasattr(w, "membrane") else w.N
                res.F[k] = Fw
                res.Fn[k] = ext @ Fw[order]
            elif w.id in res:
                Fw = w.membrane(np.asarray(res[w.id]["F"])) if hasattr(w, "membrane") else w.N
                res[w.id]["F"] = np.asarray(Fw).copy()
                res[w.id]["F_nodes"] = ext @ np.asarray(Fw)[order]
        return res

    # ---- vertical hinge drops ----------------------------------------------
    def hinge_materials(self):
        out = []
        frames = list(self.nl_frames.values()) + [w.frame for w in self.walls if hasattr(w, "frame")]
        for e in frames:
            for hg in getattr(e, "hinges", []):
                if getattr(hg.material, "vertical", None) is not None:
                    out.append(hg.material)
            out += [c for c in getattr(e, "chinges", ()) if getattr(c, "brittle", None) and c.brittle["lose"] and c.fall_k is None]
        return out

    def start_case(self) -> int:
        """(22 Dec 2026) A case continuing from another starts: the P-M3 wall hinges take the axial
        force then for their ASCE 41-17 Table 10-19 ratios (wall.WallPMFrame.start_case)."""
        return sum(1 for w in self.walls if hasattr(w, "start_case") and w.start_case())

    def set_drop_mode(self, mode: str) -> int:
        """``redistribute`` (vertical drops released by the static solver) or
        ``regularise``; returns the number of hinges with vertical drops."""
        mats = self.hinge_materials()
        for m in mats:
            m.drop_mode = mode
        return len(mats)

    def pending_drops(self):
        """[(material, point, key, level)] for drops passed and not yet released."""
        return [(m, pt, key, lev) for m in self.hinge_materials() for pt, key, lev in m.pending_drops()]

    def dropping(self) -> bool:
        """(23 Dec 2026) A hinge passes a drop of its strength in the trial state (static cases)."""
        return any(getattr(m, "dropping", False) for m in self.hinge_materials())

    def drop_shares(self):
        """(24 Dec 2026) How far each hinge has come to a drop of its strength it has not passed yet, 1 at the drop: arrays
        (committed state, trial state, whether the trial passes it)."""
        out = [x for m in self.hinge_materials() for x in m.drop_shares()]
        a = np.array(out, float).reshape(-1, 3)
        return a[:, 0], a[:, 1], a[:, 2] > 0.0

    def _yielding(self):
        """(element, hinge, what holds its state) of the hinges whose first yield can be told (not the fibers')."""
        for e in self.nl_frames.values():
            for hg in getattr(e, "hinges", ()):
                if hasattr(hg.material, "yield_shares"):
                    yield e, hg, hg.material
            for c in getattr(e, "chinges", ()):
                if hasattr(c, "yield_shares"):
                    yield e, c, c

    def yield_shares(self):
        """As ``drop_shares``, of the yield points (24 Dec 2026)."""
        out = [x for _e, _h, m in self._yielding() for x in m.yield_shares()]
        a = np.array(out, float).reshape(-1, 3)
        return a[:, 0], a[:, 1], a[:, 2] > 0.0

    def yielded(self, trial: bool = False) -> List[dict]:
        """The hinges past their yield point in the committed state (``trial``: that pass it in the trial one)."""
        return [{"element": e.id, "name": h.name, "dof": h.dof, "end": h.end} for e, h, m in self._yielding()
                if (any(x[2] for x in m.yield_shares()) if trial else m.yielded)]

    def breaking(self) -> bool:
        """(23 Dec 2026) A force-controlled hinge reaches its strength in the trial state: its loss belongs at that instant, not
        at the end of the time step."""
        return any(getattr(m, "breaking", False) for m in self.hinge_materials())

    def wall_results(self) -> List[dict]:
        """(22 Dec 2026) the nonlinear walls' element states (wall.NLWallShell.result)."""
        return [w.result() for w in self.walls]

    def hinge_points(self) -> np.ndarray:
        """(23 Dec 2026) (deformation, force) of every hinge at the committed state, in the order of ``hinge_results``: what a
        time history keeps of each saved step."""
        out = [p for e in self.nl_frames.values() if hasattr(e, "hinge_points") for p in e.hinge_points()]
        return np.array(out, np.float32).reshape(-1, 2)

    FIBERS_KEPT = 200_000

    def fiber_states(self) -> List[dict]:
        """(23 Dec 2026) The fibers of every fiber hinge at the committed state: {element, end, name, material, rows (coordinate 2,
        coordinate 3, area, strain, stress; SI)}, tension +.  None kept where there are more than FIBERS_KEPT."""
        out, n = [], 0
        for e in self.nl_frames.values():
            for h in getattr(e, "fiber_hinges", None) or []:
                at = 0 if h["end"] == "I" else e.secs.n - 1
                sec = next(blk.template for blk, idx in e.secs.blocks if at in idx)
                for (law, y, z, A), (_t, _y, _z, eps, sig) in zip(sec.groups, e.secs.fiber_states(at)):
                    n += len(y)
                    out.append({"element": e.id, "end": h["end"], "name": h["name"], "material": getattr(law, "label", "") or law.type_name,
                                "rows": np.column_stack([y, z, A, eps, sig])})
        return out if n <= self.FIBERS_KEPT else []

    def hinge_results(self) -> List[dict]:
        out = []
        for e in self.nl_frames.values():
            if hasattr(e, "hinge_results"):
                out.extend(e.hinge_results())
        return out

    # ---------------------------------------------------------------- helpers
    def free_row(self, node: int, dof: int) -> np.ndarray:
        """Vector c with c . u_free = global displacement component ``dof`` of ``node``."""
        r = self.Afree.getrow(6 * node + dof).toarray().ravel()
        return r

    def influence(self, direction: str) -> np.ndarray:
        """Rigid body ground motion pattern in free coordinates (UX, UY, UZ)."""
        r_red = self.asm.influence_vector_reduced(direction)
        return r_red[self.dofs.free]


__all__ = ["NonlinearDomain", "ElementNonConvergence"]
