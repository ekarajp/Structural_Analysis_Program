"""Nonlinear elements.

Frame elements work in the *basic system* of a simply supported member
(OpenSees convention, Filippou & Fenves 2004):

    v = [elongation, theta_zI, theta_zJ, theta_yI, theta_yJ, twist]
    q = [N,          Mz_I,     Mz_J,     My_I,     My_J,     T    ]

Local axes are the CSI axes (1 along the member, y = 2, z = 3).  The basic
deformations are taken between the faces of the flexible span: joint
offsets and rigid end zones are rigid (the 12x12 ``A`` matrix of the linear
frame formulation is reused), so a nonlinear member sees exactly the same
geometry as the linear one.

Element types
-------------
* :class:`ForceBeamColumn` - force (flexibility) based, exact equilibrium
  along the member, iterative element state determination with
  subdivision (Spacone, Filippou & Taucer 1996; Neuenhofer & Filippou 1997).
* :class:`DispBeamColumn`  - displacement based, cubic transverse / linear
  axial interpolation.
* :class:`ElasticHingeFrame` - elastic (Timoshenko) member with CSI-style
  concentrated hinges (M3, M2, P) in series at its ends: the ETABS / SAP2000
  "frame hinge" model.
* :class:`Link` - zero-length two-joint or grounded link with one uniaxial
  material per DOF (CSI link / OpenSees zeroLength).

Geometric transformations: ``Linear`` and ``PDelta`` (leaning column P-Delta
string stiffness, OpenSees ``PDelta``).  Element span loads (uniform,
trapezoidal, point, self weight) are carried exactly: the simply supported
reactions go straight to the joints and, for the force based element, the
particular section forces enter every integration point.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...mesh.analysis_model import ElementLoad
from ..elements.frame import FrameFormulation, _load_resultant_left
from .materials import ElementNonConvergence, MaterialNonConvergence, UniaxialMaterial
from .sections import BeamIntegration, ElasticSection3D, Section3D

EPS = np.finfo(float).eps




def basic_matrix(L: float) -> np.ndarray:
    """6x12 linear map local face displacements -> basic deformations."""
    B = np.zeros((6, 12))
    B[0, 0], B[0, 6] = -1.0, 1.0
    B[1, 1], B[1, 7], B[1, 5] = 1.0 / L, -1.0 / L, 1.0
    B[2, 1], B[2, 7], B[2, 11] = 1.0 / L, -1.0 / L, 1.0
    B[3, 2], B[3, 8], B[3, 4] = -1.0 / L, 1.0 / L, 1.0
    B[4, 2], B[4, 8], B[4, 10] = -1.0 / L, 1.0 / L, 1.0
    B[5, 3], B[5, 9] = -1.0, 1.0
    return B


def _face_loads(loads: Sequence[ElementLoad], L: float, ri: float, rj: float) -> List[ElementLoad]:
    """Loads re-expressed on the flexible span (x from face I).  Parts lying in
    rigid zones are moved to the faces as point forces."""
    if not ri and not rj:
        return [ld for ld in loads if ld.kind != "temperature"]
    out = []
    a, b = ri, L - rj
    for ld in loads:
        if ld.kind == "temperature":
            continue
        if ld.kind == "point":
            x = min(max(ld.x_a, a), b) - a
            out.append(dataclasses.replace(ld, x_a=x, x_b=x))
            continue
        span = ld.x_b - ld.x_a

        def val(x):
            t = (x - ld.x_a) / span if span > 0 else 0.0
            return ld.value_a + (ld.value_b - ld.value_a) * t

        lo, hi = max(ld.x_a, a), min(ld.x_b, b)
        if hi > lo:
            out.append(ElementLoad(ld.pattern, "distributed", ld.load_type, lo - a, hi - a, val(lo), val(hi)))
        for z0, z1, xf in ((ld.x_a, min(ld.x_b, a), 0.0), (max(ld.x_a, b), ld.x_b, b - a)):
            if z1 > z0:
                tot = 0.5 * (val(z0) + val(z1)) * (z1 - z0)
                out.append(ElementLoad(ld.pattern, "point", ld.load_type, xf, xf, tot, tot.copy()))
    return out


def ss_reactions(loads: Sequence[ElementLoad], L: float) -> np.ndarray:
    """Reactions (12, local, force the supports apply to the member) of the
    simply supported basic system: pin + torsion support at I, roller at J."""
    F = np.zeros(3)
    M = np.zeros(3)
    for ld in loads:
        f, m = _load_resultant_left(ld, L, None)
        F += f
        M += m
    R = np.zeros(12)
    R[0] = -F[0]
    R[3] = -M[0]
    R[1] = M[2] / L
    R[2] = -M[1] / L
    R[7] = -F[1] - R[1]
    R[8] = -F[2] - R[2]
    return R


def ss_section_forces(loads: Sequence[ElementLoad], L: float, R: np.ndarray, x: float) -> np.ndarray:
    """Particular section forces [P, Mz, My, T] of the simply supported member at x."""
    Fs = R[:3].copy()
    Ms = R[3:6].copy() + np.cross(np.array([-x, 0.0, 0.0]), R[:3])
    for ld in loads:
        f, m = _load_resultant_left(ld, x, L)
        Fs += f
        Ms += m
    S, Mm = -Fs, -Ms
    return np.array([S[0], Mm[2], Mm[1], Mm[0]])


# ============================================================================
class NLFrame:
    """Common machinery of the nonlinear frame elements."""

    kind = "Frame"
    uses_flexible_length_axial = True

    def __init__(self, fe: FrameFormulation, geom: str = "Linear"):
        self.fe = fe
        self.el = fe.el
        self.id = fe.el.id
        self.nodes = (fe.el.node_i, fe.el.node_j)
        k = fe.kin
        self.L = k.Lf
        self.A = k.T_rigid @ k.R12 @ k.T_off
        self.B = basic_matrix(self.L)
        self.crd = None
        self.set_geometry(geom)
        # Fiber members deform over the flexible span only (rigid zones are rigid in every
        # direction).  CSI's linear frame lets axial and torsion act over the full length;
        # the hinged elastic member follows CSI, fiber members follow the physics.
        self.D = np.ones(6)
        self._loads_key = None
        self.loads: List[ElementLoad] = []
        self.R_ss = np.zeros(12)
        self.q0 = np.zeros(6)
        self.p = np.zeros(12)
        self.k = None
        self.pl = np.zeros(12)
        self.q = np.zeros(6)
        self.v = np.zeros(6)
        self.c = None  # no element damping tangent

    # ------------------------------------------------------------ geometry
    def set_geometry(self, geom: str):
        g = geom.lower().replace("-", "").replace("_", "").replace(" ", "")
        if g in ("none",):
            g = "linear"
        if g in ("largedisplacement", "pdeltalargedisplacements", "corot"):
            g = "corotational"
        if g not in ("linear", "pdelta", "corotational"):
            raise ValueError(f"Geometric transformation {geom!r} not supported for nonlinear frames "
                             "(use 'Linear', 'PDelta' or 'Corotational')")
        if g == "corotational" and self.crd is None:
            el = self.el
            if np.any(el.offset_i) or np.any(el.offset_j) or el.rigid_i or el.rigid_j:
                raise ValueError(f"frame element {el.id}: the corotational transformation does not support joint "
                                 "offsets or rigid end zones")
            from .corotational import CorotTransform3D
            self.crd = CorotTransform3D(self.fe.xi, self.fe.xj, self.fe.kin.axes)
        self.geom = g

    def commit_geometry(self):
        if self.geom == "corotational" and self.crd is not None:
            self.crd.commit()

    def reset_geometry(self):
        if self.crd is not None:
            self.crd.reset()

    # --------------------------------------------------------------- loads
    def set_loads(self, loads: Sequence[ElementLoad]):
        key = tuple((ld.kind, ld.load_type, ld.x_a, ld.x_b, tuple(np.round(ld.value_a, 12)),
                     tuple(np.round(ld.value_b, 12))) for ld in loads)
        if key == self._loads_key:
            return False
        self._loads_key = key
        el = self.el
        self.loads = _face_loads(loads, self.fe.kin.L, el.rigid_i, el.rigid_j)
        self.R_ss = ss_reactions(self.loads, self.L) if self.loads else np.zeros(12)
        self._loads_changed()
        return True

    def _loads_changed(self):
        pass

    def _clamped_basic_forces(self) -> np.ndarray:
        """Basic forces of the clamped elastic member under the span loads (q0)."""
        if not self.loads:
            return np.zeros(6)
        el = self.el
        face = dataclasses.replace(el, offset_i=np.zeros(3), offset_j=np.zeros(3), rigid_i=0.0, rigid_j=0.0,
                                   releases_i=np.zeros(6, bool), releases_j=np.zeros(6, bool), loads=[],
                                   axes=np.eye(3), foundation=np.zeros(3), bending_flex=None,
                                   tension_limit=None, compression_limit=None)
        ff = FrameFormulation(face, np.zeros(3), np.array([self.L, 0.0, 0.0]))
        fef = ff.fixed_end_load_vector(self.loads)  # load applied to the element (equivalent nodal load)
        rhs = -fef - self.R_ss
        q0, *_ = np.linalg.lstsq(self.B.T, rhs, rcond=None)
        return q0

    # ------------------------------------------------------------- response
    def basic_state(self, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def basic_initial_stiffness(self) -> np.ndarray:
        raise NotImplementedError

    def set_trial(self, ug: np.ndarray, vg: Optional[np.ndarray] = None):
        if self.geom == "corotational":
            v, B = self.crd.update(ug)
            q, kb = self.basic_state(v)
            self.v, self.q = v, q
            S = self.crd.spin_map()
            p = S @ (B.T @ q) + self.A.T @ self.R_ss  # span loads keep their initial direction
            self.p = p
            self.k = S @ (B.T @ kb @ B + self.crd.geometric_stiffness(q))
            self.pl = self.A @ p  # end forces in the initial local axes
            return
        ul = self.A @ ug
        v = self.B @ ul
        q, kb = self.basic_state(v)
        self.v, self.q = v, q
        pl = self.B.T @ q + self.R_ss
        kl = self.B.T @ kb @ self.B
        if self.geom == "pdelta":
            P = q[0]
            g = P / self.L
            for a, b in ((1, 7), (2, 8)):
                d = ul[a] - ul[b]
                pl[a] += g * d
                pl[b] -= g * d
                kl[a, a] += g
                kl[b, b] += g
                kl[a, b] -= g
                kl[b, a] -= g
        self.pl = pl
        self.p = self.A.T @ pl
        self.k = self.A.T @ kl @ self.A

    def initial_stiffness_global(self) -> np.ndarray:
        kb = self.basic_initial_stiffness()
        return self.A.T @ (self.B.T @ kb @ self.B) @ self.A

    def end_forces_local(self) -> np.ndarray:
        """Forces the joints apply to the member at its element ends (local, 12),
        the convention of :meth:`FrameFormulation.end_forces_local`."""
        return self.fe.kin.T_rigid.T @ self.pl

    # ----------------------------------------------------------------- state
    def commit(self):
        raise NotImplementedError

    def revert(self):
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError

    def response(self) -> dict:
        return {"basic_forces": self.q.copy(), "basic_deformations": self.v.copy()}


def _b_matrix(xi: float) -> np.ndarray:
    b = np.zeros((4, 6))
    b[0, 0] = 1.0
    b[1, 1], b[1, 2] = xi - 1.0, xi
    b[2, 3], b[2, 4] = xi - 1.0, xi
    b[3, 5] = 1.0
    return b


def _inv(k: np.ndarray) -> np.ndarray:
    try:
        f = np.linalg.inv(k)
        if np.all(np.isfinite(f)):
            return f
    except np.linalg.LinAlgError:
        pass
    d = np.abs(np.diag(k)).max()
    return np.linalg.inv(k + np.eye(len(k)) * 1e-10 * max(d, 1.0))


def _binv(k: np.ndarray) -> np.ndarray:
    """Batched inverse of (n, 4, 4) section stiffnesses (regularised if singular)."""
    try:
        f = np.linalg.inv(k)
        if np.all(np.isfinite(f)):
            return f
    except np.linalg.LinAlgError:
        pass
    out = np.empty_like(k)
    for i in range(len(k)):
        out[i] = _inv(k[i])
    return out


def _as_sections(sections, n: int):
    from .sections import ElementSections
    if isinstance(sections, ElementSections):
        return sections
    if isinstance(sections, Section3D):
        return ElementSections([sections] * n)
    sections = list(sections)
    if len(sections) != n:
        raise ValueError("one section per integration point is required")
    return ElementSections(sections)


# ============================================================================
class ForceBeamColumn(NLFrame):
    """Force-based beam-column (OpenSees ``forceBeamColumn``).

    ``sections``: one section for every integration point (points sharing the
    same section object are evaluated as one vector block) or a single section."""

    kind = "ForceBeamColumn"

    def __init__(self, fe: FrameFormulation, sections, integration: BeamIntegration,
                 geom: str = "Linear", max_iters: int = 10, tol: float = 1e-12, max_subdivisions: int = 10,
                 shear: Tuple[float, float] = (0.0, 0.0)):
        """``shear``: G As of the bending about z and about y (0: no shear deformation)."""
        super().__init__(fe, geom)
        self.fv = tuple(1.0 / (g * self.L) if g > 0 else 0.0 for g in shear)
        self.secs = _as_sections(sections, integration.n)
        self.bi = integration
        self.max_iters, self.tol, self.max_sub = max_iters, tol, max_subdivisions
        self.b = np.array([_b_matrix(x) for x in integration.xi])  # (n, 4, 6)
        self.wL = integration.w * self.L
        self._fs0 = _binv(self.secs.initial_stiffness())
        self.K0 = _inv(self._flex(self._fs0))
        n = integration.n
        self.sp = np.zeros((n, 4))
        self._sp_used = np.zeros((n, 4))
        self._init_state()

    fv = (0.0, 0.0)  # elastic shear flexibility 1 / (G As L) of the bending about z and y (0: none, as OpenSees)

    def _flex(self, fs):
        F = np.einsum("n,nki,nkl,nlj->ij", self.wL, self.b, fs, self.b)
        for k, f in zip((1, 3), self.fv):
            if f:
                F[k:k + 2, k:k + 2] += f
        return F

    def _v_extra(self, q):
        """Basic deformations not from the sections: of the shear, the constant (Mi + Mj) / L of the end moments."""
        if not any(self.fv):
            return 0.0
        v = np.zeros(6)
        for k, f in zip((1, 3), self.fv):
            v[k] = v[k + 1] = f * (q[k] + q[k + 1])
        return v

    def _init_state(self):
        n = self.bi.n
        self.T = dict(Se=np.zeros(6), kv=self.K0.copy(), e=np.zeros((n, 4)), Sr=np.zeros((n, 4)),
                      fs=self._fs0.copy(), v=np.zeros(6), sp=np.zeros((n, 4)))
        self.C = {k: v.copy() for k, v in self.T.items()}

    def _loads_changed(self):
        self.sp = np.array([ss_section_forces(self.loads, self.L, self.R_ss, x * self.L) for x in self.bi.xi])

    def basic_initial_stiffness(self):
        return self.K0.copy()

    def basic_state(self, v):
        T = self.T
        b, wL = self.b, self.wL
        dv = v - T["v"]
        vin = T["v"].copy()
        dv_todo = dv.copy()
        dv_trial = dv.copy()
        n_sub = 1
        converged = np.linalg.norm(dv) <= EPS and np.array_equal(self.sp, T["sp"])
        while not converged and n_sub <= self.max_sub:
            done = False
            for l in range(3):
                eT = T["e"].copy()
                SrT = T["Sr"].copy()
                fsT = T["fs"].copy()
                kvT = T["kv"] if l == 0 else self.K0
                SeT = T["Se"] + kvT @ dv_trial
                # tangent iterations can cycle at material kinks; the initial-flexibility
                # passes converge monotonically and get many more iterations
                n_it = 4 * self.max_iters if l == 0 else 10 * self.max_iters
                omega, dW_prev = 1.0, None
                for j in range(n_it):
                    Ss = np.einsum("nij,j->ni", b, SeT) + self.sp
                    fuse = fsT if l == 0 else self._fs0
                    eT = eT + np.einsum("nij,nj->ni", fuse, Ss - SrT)
                    SrT, ks = self.secs.set_trial(eT)
                    fsT = _binv(ks)
                    dvs = np.einsum("nij,nj->ni", fsT, Ss - SrT)
                    kvT = _inv(self._flex(fsT))
                    vr = np.einsum("n,nki,nk->i", wL, b, eT + dvs) + self._v_extra(SeT)
                    dvr = vin + dv_trial - vr
                    dSe = kvT @ dvr
                    dW = float(dvr @ dSe)
                    # under-relax when the energy norm stops decreasing (cycling at kinks)
                    if dW_prev is not None and abs(dW) > 0.9 * abs(dW_prev):
                        omega = max(0.5 * omega, 0.05)
                    elif omega < 1.0:
                        omega = min(1.0, 1.5 * omega)
                    dW_prev = dW
                    SeT = SeT + omega * dSe
                    scale = 1e-15 * (np.abs(SeT) @ np.abs(vin + dv_trial) + 1.0)
                    if abs(dW) < max(self.tol, scale):
                        done = True
                        break
                if done:
                    break
            if done:
                dv_todo = dv_todo - dv_trial
                vin = vin + dv_trial
                T["e"], T["Sr"], T["fs"], T["kv"], T["Se"] = eT, SrT, fsT, kvT, SeT
                T["v"] = vin.copy()
                T["sp"] = self.sp.copy()
                if np.linalg.norm(dv_todo) <= EPS * max(1.0, np.linalg.norm(v)):
                    converged = True
                else:
                    dv_trial = dv_todo.copy()
                    n_sub = 1
            else:
                dv_trial = dv_trial / 10.0
                n_sub += 1
        if not converged:
            raise ElementNonConvergence(f"force-based element {self.id}: state determination did not converge")
        T["v"] = v.copy()
        return T["Se"].copy(), T["kv"].copy()

    def commit(self):
        self.secs.commit()
        self.C = {k: v.copy() for k, v in self.T.items()}
        for h in getattr(self, "fiber_hinges", None) or []:
            st = self._fiber_hinge_state(h)
            h["max"], h["max_pl"] = max(h["max"], st["deformation"]), max(h.get("max_pl", 0.0), st["plastic"])

    def hinge_loads(self) -> List[np.ndarray]:
        """As ElasticHingeFrame.hinge_loads: unit rotations at the ends with a fiber hinge (a fiber member: both), and the
        elongation."""
        kb = self.basic_initial_stiffness()
        idx = sorted({i for h in getattr(self, "fiber_hinges", None) or [{"end": "I"}, {"end": "J"}] for i in ((0, 1, 3) if h["end"] == "I" else (0, 2, 4))})
        return [self.A.T @ (self.B.T @ kb[:, i]) for i in idx]

    def _fiber_hinge_state(self, h):
        k = 0 if h["end"] == "I" else self.bi.n - 1
        e = self.T["e"][k]
        sr = self.T["Sr"][k]
        lp = h["lp"]
        thz, thy = e[1] * lp, e[2] * lp
        pz = (e[1] - sr[1] / self.EIz) * lp if self.EIz else 0.0
        py = (e[2] - sr[2] / self.EIy) * lp if self.EIy else 0.0
        return {"deformation": float(np.hypot(thz, thy)), "plastic": float(np.hypot(pz, py)),
                "M3": float(sr[1]), "M2": float(-sr[2]), "P": float(sr[0]), "R3": float(thz), "R2": float(-thy)}

    def hinge_points(self):
        out = []
        for h in getattr(self, "fiber_hinges", None) or []:
            st = self._fiber_hinge_state(h)
            out.append((st["deformation"], float(np.hypot(st["M3"], st["M2"]))))
        return out

    def hinge_results(self):
        """Fiber P-M2-M3 hinges: rotation = curvature x hinge length at the end section."""
        out = []
        for h in getattr(self, "fiber_hinges", None) or []:
            st = self._fiber_hinge_state(h)

            def level(pl):
                if not h["acceptance"]:
                    return ""
                io, ls, cp = h["acceptance"]
                return "<IO" if pl <= io else "IO to LS" if pl <= ls else "LS to CP" if pl <= cp else ">CP"
            perf, top = level(st["plastic"]), max(h.get("max_pl", 0.0), st["plastic"])
            out.append({"element": self.id, "dof": h.get("dof", "PMM"), "end": h["end"], "name": h["name"],
                        "deformation": st["deformation"], "force": float(np.hypot(st["M3"], st["M2"])),
                        "plastic_deformation": st["plastic"], "state": "B to C" if st["plastic"] > 1e-5 else "A to B",
                        "performance": perf, "max_deformation": max(h["max"], st["deformation"]), "min_deformation": 0.0,
                        "P": st["P"], "M2": st["M2"], "M3": st["M3"], "R2": st["R2"], "R3": st["R3"],
                        "lp": h["lp"], "worst": ("B to C" if top > 1e-5 else "A to B", level(top))})
        pcl = getattr(self, "pcl", None)
        if pcl:  # (22 Dec 2026) ASCE 41-13 9.4.2.4.3 - the axial force at the hinge's section
            for row in out:
                row.update(member_axial=float(row["P"]), pcl=float(pcl), pcl_k=float(getattr(self, "pcl_k", 1.0)))
        return out

    def revert(self):
        self.secs.revert()
        self.T = {k: v.copy() for k, v in self.C.items()}

    def reset(self):
        self.secs.reset()
        self._init_state()

    def response(self):
        out = super().response()
        out["section_forces"] = self.T["Sr"].copy()
        out["section_deformations"] = self.T["e"].copy()
        out["xi"] = self.bi.xi.copy()
        return out


# ============================================================================
class DispBeamColumn(NLFrame):
    """Displacement-based beam-column (OpenSees ``dispBeamColumn``)."""

    kind = "DispBeamColumn"

    def __init__(self, fe: FrameFormulation, sections, integration: BeamIntegration, geom: str = "Linear"):
        super().__init__(fe, geom)
        self.secs = _as_sections(sections, integration.n)
        self.bi = integration
        L = self.L
        Bs = []
        for x in integration.xi:
            Bm = np.zeros((4, 6))
            Bm[0, 0] = 1.0 / L
            Bm[1, 1], Bm[1, 2] = (6 * x - 4) / L, (6 * x - 2) / L
            Bm[2, 3], Bm[2, 4] = (6 * x - 4) / L, (6 * x - 2) / L
            Bm[3, 5] = 1.0 / L
            Bs.append(Bm)
        self.Bs = np.array(Bs)
        self.wL = integration.w * L

    def _loads_changed(self):
        self.q0 = self._clamped_basic_forces()

    def basic_initial_stiffness(self):
        return np.einsum("n,nki,nkl,nlj->ij", self.wL, self.Bs, self.secs.initial_stiffness(), self.Bs)

    def basic_state(self, v):
        e = np.einsum("nij,j->ni", self.Bs, v)
        s, ks = self.secs.set_trial(e)
        q = np.einsum("n,nki,nk->i", self.wL, self.Bs, s)
        kb = np.einsum("n,nki,nkl,nlj->ij", self.wL, self.Bs, ks, self.Bs)
        return q + self.q0, kb

    def commit(self):
        self.secs.commit()

    def revert(self):
        self.secs.revert()

    def reset(self):
        self.secs.reset()

    def response(self):
        out = super().response()
        e, s = self.secs.state()
        out["section_forces"], out["section_deformations"], out["xi"] = s, e, self.bi.xi.copy()
        return out


# ============================================================================
class FrameHinge:
    """A concentrated hinge in an :class:`ElasticHingeFrame`.

    ``dof``: "M3", "M2" or "P"; ``end``: "I" or "J".  The material works in the
    CSI sign convention of the member force at that end (moment M3/M2 and its
    rotation, or axial force P / elongation).  ``acceptance``: optional (IO, LS,
    CP) plastic deformations; ``yield_deformation``: deformation at point B of
    the backbone (to report plastic deformations)."""

    _INDEX = {("M3", "I"): (1, -1.0), ("M3", "J"): (2, 1.0), ("M2", "I"): (3, 1.0), ("M2", "J"): (4, -1.0),
              ("P", "I"): (0, 1.0), ("P", "J"): (0, 1.0), ("T", "I"): (5, 1.0), ("T", "J"): (5, 1.0)}
    # (20 Dec 2026) shear hinges act on the end shear: the local end-force row (B^T q + R_ss) of
    # that end; the internal shear sign (CSI V2 / V3 at a station: minus the force on the I end)
    _LOCAL = {("V2", "I"): (1, -1.0), ("V2", "J"): (7, 1.0), ("V3", "I"): (2, -1.0), ("V3", "J"): (8, 1.0)}

    def __init__(self, dof: str, end: str, material: UniaxialMaterial, name: str = "",
                 acceptance: Optional[Tuple[float, float, float]] = None, yield_deformation: float = 0.0,
                 backbone_points: Optional[Sequence[Tuple[float, float]]] = None,
                 acceptance_neg: Optional[Tuple[float, float, float]] = None, yield_deformation_neg: Optional[float] = None,
                 backbone_points_neg: Optional[Sequence[Tuple[float, float]]] = None,
                 state_points: Optional[Sequence[float]] = None, state_points_neg: Optional[Sequence[float]] = None,
                 brittle: Optional[dict] = None, pm=None):
        self.dof, self.end = dof.upper(), end.upper()
        # (21 Dec 2026) P-M interaction of an M2 / M3 hinge (isotropic, as ETABS's P-M hinges with
        # the curve normalised by the yield moment at the present axial force): (P (N, compression
        # +, increasing), My(P)/My_ref of the positive side, of the negative side); the hinge's
        # moment is the curve's times the ratio at the element's axial force
        self.pm = None
        if pm is not None:
            P, rp, rn = (np.asarray(x, float) for x in pm)
            self.pm = (P, rp, rn)
        self.pm_state = (0.0, 1.0)  # (P compression +, ratio) of the last evaluation
        if (self.dof, self.end) in self._INDEX:
            self.index, self.sign = self._INDEX[(self.dof, self.end)]
            self.local = None
        elif (self.dof, self.end) in self._LOCAL:
            self.index = None
            self.local, self.sign = self._LOCAL[(self.dof, self.end)]
        else:
            raise ValueError(f"Unsupported hinge {dof}/{end}")
        # deformations of B, C, D, E (total) where the state changes (extra points between them
        # are not states); None: the first four backbone points
        self.state_points = list(state_points) if state_points else None
        self.state_points_neg = list(state_points_neg) if state_points_neg else None
        # force controlled: {"fmax": F+, "fmax_neg": F-, "lose": bool} - performance as |F| / Fmax
        self.brittle = brittle
        self.material = material
        self.name = name
        self.acceptance = acceptance
        self.yield_deformation = yield_deformation
        self.backbone_points = list(backbone_points) if backbone_points else None
        # (20 Dec 2026) the negative side of an unsymmetric hinge (a beam's hogging): its own
        # backbone, yield and acceptance for the state and the range of a negative deformation
        self.acceptance_neg = acceptance_neg
        self.yield_deformation_neg = yield_deformation_neg
        self.backbone_points_neg = list(backbone_points_neg) if backbone_points_neg else None
        self.typed_points: Optional[list] = None  # total deformations of B, C, D, E as typed (static cases)
        self.typed_points_neg: Optional[list] = None
        # (22 Dec 2026, Codex P0-01) within the element, 0..1 along its flexible length; None: at the end
        self.xi: Optional[float] = None
        self.max_def = 0.0
        self.min_def = 0.0
        self.max_share = 0.0  # (force controlled: the largest share of the strength reached)
        self._c_ext = (0.0, 0.0)

    PM_FLOOR = 0.02  # (the ratio kept above this: at the axial capacity the moment tends to 0)

    def pm_ratio(self, Pc: float, positive: bool) -> Tuple[float, float]:
        """(My(P) / My_ref, its derivative with P) at the axial force Pc (N, compression +)."""
        P, rp, rn = self.pm
        r = rp if positive else rn
        if Pc <= P[0]:
            return max(float(r[0]), self.PM_FLOOR), 0.0
        if Pc >= P[-1]:
            return max(float(r[-1]), self.PM_FLOOR), 0.0
        k = int(np.searchsorted(P, Pc)) - 1
        t = (Pc - P[k]) / (P[k + 1] - P[k])
        val = float(r[k] + t * (r[k + 1] - r[k]))
        if val <= self.PM_FLOOR:
            return self.PM_FLOOR, 0.0
        return val, float((r[k + 1] - r[k]) / (P[k + 1] - P[k]))

    def pm_beyond(self, Pc: float) -> bool:
        """The axial force at or past the ends of the interaction curve (the section's axial
        capacity in compression or tension)."""
        P = self.pm[0]
        return Pc >= P[-1] or Pc <= P[0]

    def yield_of(self, d: float) -> float:
        return self.yield_deformation_neg if (d < 0 and self.yield_deformation_neg is not None) \
            else self.yield_deformation

    def state_label(self, d: float) -> str:
        """CSI hinge state (A-B, B-C, C-D, D-E, >E) from the backbone points."""
        if self.brittle is not None:  # (rigid up to the maximum force; lost: beyond E; staying elastic: A to B)
            return ">E" if self.lost else "A to B"
        if not self.backbone_points:
            return ""
        m, a = self.material, abs(d)
        typed = self.typed_points_neg if d < 0 and self.typed_points_neg else self.typed_points
        if typed and getattr(m, "vertical", None) is not None and m.drop_mode == "redistribute":
            # (22 Dec 2026, Codex P0-05) the curve this case follows: the drops where they are defined, each held until it
            # is released - not the sloped curve of the time histories
            sgn = -1.0 if d < 0 else 1.0
            drops = m.vertical["drops_neg" if d < 0 else "drops_pos"] or m.vertical["drops_pos"]
            lev = m._pts[0].levels if getattr(m, "_pts", None) else {}
            for i, (di, _dF, _eps) in enumerate(drops):
                if a >= di and lev.get((sgn, i), 0.0) < 1.0:
                    return "D to E" if len(typed) > 3 and di >= typed[3] * (1.0 - 1e-9) else "C to D"
            for lab, dd in zip(("A to B", "B to C", "C to D", "D to E"), typed):
                if a <= dd:
                    return lab
            return ">E"
        if d < 0 and (self.state_points_neg or self.backbone_points_neg):
            ds = self.state_points_neg or [p[0] for p in self.backbone_points_neg]
        else:
            ds = self.state_points or [p[0] for p in self.backbone_points]
        a = abs(d)
        labels = ["A to B", "B to C", "C to D", "D to E"]
        for lab, dd in zip(labels, ds):
            if a <= dd:
                return lab
        return ">E"

    @property
    def lost(self) -> bool:
        """Force controlled: its strength, or a part of it, is gone (23 Dec 2026; before: any deformation at all, the elastic
        one of a hinge at a twentieth of its strength too)."""
        return self.brittle is not None and any(
            getattr(p, "Tc", 1.0) < 1.0 or any(v > 0.0 for v in p.levels.values()) for p in self.material._pts)

    def performance_force(self, d: float, F: float) -> str:
        """Force-controlled hinge: |F| / Fmax against IO / LS / CP (lost: >CP)."""
        b = self.brittle
        if self.lost:
            return ">CP"
        acc = self.acceptance_neg if (F < 0 and self.acceptance_neg) else self.acceptance
        fmax = b["fmax_neg"] if (F < 0 and b.get("fmax_neg")) else b["fmax"]
        if not acc or not fmax:
            return ""
        r = abs(F) / fmax
        io, ls, cp = acc
        if r <= io:
            return "<IO"
        if r <= ls:
            return "IO to LS"
        if r <= cp:
            return "LS to CP"
        return ">CP"

    def share(self, F: float) -> float:
        """Force controlled: the force over the strength of its side."""
        b = self.brittle
        return abs(F) / (b["fmax_neg"] if F < 0 and b.get("fmax_neg") else b["fmax"])

    def worst(self) -> Tuple[str, str]:
        """(23 Dec 2026) The worst (state, performance) of the deformations reached: what a time history reports."""
        from .pmm_hinge import LEVELS, STATES
        ds = (self.max_def, self.min_def)
        if self.brittle is not None:
            st = max((self.state_label(d) for d in ds), key=STATES.index)
            r, acc = self.max_share, self.acceptance
            return st, ">CP" if st == ">E" else "" if not acc else next(
                (p for a, p in zip(acc, LEVELS[1:]) if r <= a * (1.0 + 1e-9)), ">CP")
        return (max((self.state_label(d) for d in ds), key=STATES.index), max((self.performance(d) for d in ds), key=LEVELS.index))

    def performance(self, d: float) -> str:
        acc, yd = self.acceptance, self.yield_deformation
        if d < 0 and self.acceptance_neg:
            acc = self.acceptance_neg
        if d < 0 and self.yield_deformation_neg is not None:
            yd = self.yield_deformation_neg
        if not acc:
            return ""
        pl = max(0.0, abs(d) - yd)
        io, ls, cp = acc
        if pl <= io:
            return "<IO"
        if pl <= ls:
            return "IO to LS"
        if pl <= cp:
            return "LS to CP"
        return ">CP"


class ElasticHingeFrame(NLFrame):
    """Elastic (Timoshenko) member with hinges in series at the ends of its flexible span."""

    kind = "ElasticHingeFrame"
    uses_flexible_length_axial = False  # axial / torsion stiffness already over the full length

    def __init__(self, fe: FrameFormulation, hinges: Sequence[FrameHinge], geom: str = "Linear",
                 max_iters: int = 50, tol: float = 1e-12, coupled: Sequence = ()):
        super().__init__(fe, geom)
        el = fe.el
        L, Lfull = self.L, fe.kin.L
        kel = np.zeros((6, 6))
        kel[0, 0] = el.E * el.A / Lfull
        kel[5, 5] = el.G * el.J / Lfull
        for (a, b), EI, As in (((1, 2), el.E * el.I33, el.As2), ((3, 4), el.E * el.I22, el.As3)):
            phi = 0.0 if As <= 0 or EI <= 0 else 12.0 * EI / (el.G * As * L * L)
            c = EI / ((1.0 + phi) * L)
            kel[a, a] = kel[b, b] = c * (4.0 + phi)
            kel[a, b] = kel[b, a] = c * (2.0 - phi)
        # end releases (and partial fixity springs) of the member: in series with the elastic
        # span at the basic DOF they act on, condensed out (q_r = k_f h_r; fully released:
        # q_r = 0) - as the linear formulation does; they were ignored here (a pinned brace or
        # beam with hinges, and every frame in a large-displacement analysis, was clamped)
        self._rel_idx, self._rel_k = self._basic_releases(el)
        self.kel_clamped = kel
        self.kel = self._condense_releases(kel)
        # one hinge per basic DOF (an axial or torsion hinge at either end acts on the
        # elongation / twist); shear hinges (20 Dec 2026) on the end shear: each hinge is a row
        # b of the basic forces (its force b.q + c, c the span loads' share; its deformation
        # adds b^T h to the basic deformations - in series)
        # (22 Dec 2026, Codex P0-01) a hinge within the element (``xi``, 0..1 of its flexible length): the row of the
        # section force there - exact, no joint needed
        seen, kept = set(), []
        for h in hinges:
            inside = getattr(h, "xi", None) is not None
            key = ("xi", h.dof, round(h.xi, 9)) if inside and h.dof not in ("P", "T") else \
                h.index if h.index is not None else ("V", h.dof, h.end)
            if key in seen:
                raise ValueError(f"frame element {self.id}: two hinges act on the same DOF ({h.dof} {h.end})")
            seen.add(key)
            kept.append(h)
        self.hinges = kept
        # (23 Dec 2026) interacting P-M hinges (pmm_hinge.CoupledHinge): one row per component after the
        # scalar hinges; an axial component may act at both ends (in series), not with a scalar P hinge
        self.chinges = list(coupled)
        self._cslices = []
        crow = []
        for ch_ in self.chinges:
            start = len(kept) + len(crow)
            xi = getattr(ch_, "xi", None)
            if xi is not None:
                for c, (idx, sg) in zip(ch_.dims, ch_.rows):
                    if ("xi", c, round(xi, 9)) in seen or (c == "P" and idx in seen and ("V", "coupledP") not in seen):
                        raise ValueError(f"frame element {self.id}: an interacting hinge and another hinge act on the "
                                         f"same DOF ({ch_.dof} {ch_.end})")
                    crow.append((idx, sg) if c == "P" else (self._row_at(c, xi), 1.0))
                    seen.update({idx, ("V", "coupledP")} if c == "P" else {("xi", c, round(xi, 9))})
                self._cslices.append(slice(start, start + len(ch_.rows)))
                continue
            for idx, _sg in ch_.rows:
                if idx in seen and not (idx == 0 and ("V", "coupledP") in seen):
                    raise ValueError(f"frame element {self.id}: an interacting hinge and another hinge act on the same "
                                     f"DOF ({ch_.dof} {ch_.end})")
                crow.append((idx, _sg))
            for idx, _sg in ch_.rows:
                if idx == 0:
                    seen.add(("V", "coupledP"))
                else:
                    seen.add(idx)
            self._cslices.append(slice(start, start + len(ch_.rows)))
        self.ms = len(kept)
        rows = np.zeros((len(kept) + len(crow), 6))
        for n, h in enumerate(kept):
            if getattr(h, "xi", None) is not None and h.dof in ("M2", "M3"):
                rows[n] = self._row_at(h.dof, h.xi)
            elif h.index is not None:
                rows[n, h.index] = 1.0
            else:
                rows[n] = self.B.T[h.local]
        for n, (idx, _sg) in enumerate(crow):
            if isinstance(idx, np.ndarray):
                rows[len(kept) + n] = idx
            else:
                rows[len(kept) + n, idx] = 1.0
        self.Bh = rows
        # (by the row: 1 for the scalar hinges before them.  23 Dec 2026, Codex's retest: without those a P-M2-M3 hinge beside a
        # shear or torsion hinge read the signs of other rows - compression taken for tension, or the analysis broke off)
        self.csgn = np.array([1.0] * len(kept) + [sg for _i, sg in crow])
        self.ch = np.zeros(len(rows))
        self.idx = np.array([h.index if h.index is not None else -1 for h in self.hinges], dtype=int)
        self.sgn = np.array([1.0 if getattr(h, "xi", None) is not None and h.dof in ("M2", "M3") else h.sign
                             for h in self.hinges])
        self.max_iters, self.tol = max_iters, tol
        m = len(rows)
        self.pm_any = any(h.pm is not None for h in self.hinges)
        self._hdr = np.zeros(m)  # d(hinge force) / d(axial force, compression +) of P-M hinges
        self.Th = np.zeros(m)  # trial hinge deformations (basic sign)
        self.Ch = np.zeros(m)
        self.Cv = np.zeros(6)
        self._hk = np.zeros(m)
        self._hf = np.zeros(m)

    @staticmethod
    def _row_at(dof: str, xi: float) -> np.ndarray:
        """The row of the basic forces giving the internal moment M3 / M2 (CSI sign) at ``xi`` of the flexible length."""
        b = _b_matrix(xi)
        return b[1] if dof == "M3" else -b[2]

    # basic DOFs: 0 N, 1 M3 at I, 2 M3 at J, 3 M2 at I, 4 M2 at J, 5 T; releases_i / _j are
    # (P, V2, V3, T, M2, M3) in member axes
    _REL_MAP = {(0, 0): 0, (1, 0): 0, (0, 3): 5, (1, 3): 5, (0, 5): 1, (1, 5): 2, (0, 4): 3, (1, 4): 4}

    def _basic_releases(self, el):
        idx, kf = [], []
        for end, rel, fix in ((0, el.releases_i, getattr(el, "fixity_i", np.zeros(6))),
                              (1, el.releases_j, getattr(el, "fixity_j", np.zeros(6)))):
            for d in range(6):
                if not rel[d]:
                    continue
                if d in (1, 2):
                    from ...model.base import ModelError
                    raise ModelError("UNSUPPORTED_RELEASE",
                                     f"Frame element {self.id}: a shear release (V{d + 1}) is not supported on a "
                                     "member with hinges or in a large-displacement analysis - remove the shear "
                                     "release (or the hinges)")
                b = self._REL_MAP[(end, d)]
                k = float(fix[d]) if fix is not None else 0.0
                if b in idx:  # (axial or torsion released at both ends: once, springs in series)
                    n = idx.index(b)
                    kf[n] = 0.0 if (k == 0.0 or kf[n] == 0.0) else 1.0 / (1.0 / k + 1.0 / kf[n])
                    continue
                idx.append(b)
                kf.append(k)
        return np.array(idx, dtype=int), np.array(kf, dtype=float)

    def _condense_releases(self, K):
        r = self._rel_idx
        if not r.size:
            return K
        J = np.diag(self._rel_k) + K[np.ix_(r, r)]
        Kc = K - K[:, r] @ np.linalg.solve(J, K[r, :])
        free = r[self._rel_k == 0.0]
        Kc[free, :] = 0.0
        Kc[:, free] = 0.0
        return Kc

    def _loads_changed(self):
        # span loads' share of a shear hinge's force (the simply supported end shear)
        if hasattr(self, "Bh"):
            self.ch = np.array([self._load_share(h) for h in self.hinges]
                               + [0.0] * (len(self.Bh) - len(self.hinges)))
            for ch_, sl in zip(self.chinges, self._cslices):
                if getattr(ch_, "xi", None) is not None and self.loads:
                    s = ss_section_forces(self.loads, self.L, self.R_ss, ch_.xi * self.L)
                    self.ch[sl] = [{"M3": s[1], "M2": -s[2]}.get(c, 0.0) for c in ch_.dims]
        q0 = self._clamped_basic_forces()
        r = self._rel_idx
        if r.size:  # the span loads with the ends released: q0 - K_r (D + K_rr)^-1 q0_r
            K = self.kel_clamped
            J = np.diag(self._rel_k) + K[np.ix_(r, r)]
            q0 = q0 - K[:, r] @ np.linalg.solve(J, q0[r])
            q0[r[self._rel_k == 0.0]] = 0.0
        self.q0 = q0

    def _load_share(self, h) -> float:
        """The span loads' share of a hinge's force (the simply supported member's force at its place)."""
        xi = getattr(h, "xi", None)
        if h.index is not None:
            if xi is None or not self.loads or h.dof not in ("M2", "M3"):
                return 0.0
            s = ss_section_forces(self.loads, self.L, self.R_ss, xi * self.L)
            return float(s[1] if h.dof == "M3" else -s[2])
        r = float(self.R_ss[h.local])
        if xi is None or not self.loads:
            return r
        # shear within the element: the end shear less the loads between that end and the hinge
        c = 1 if h.dof == "V2" else 2
        left = sum(float(_load_resultant_left(ld, xi * self.L, self.L)[0][c]) for ld in self.loads)
        if h.end == "I":
            return r + left
        return r + sum(float(_load_resultant_left(ld, self.L, None)[0][c]) for ld in self.loads) - left

    def basic_initial_stiffness(self):
        if not len(self.Bh):
            return self.kel.copy()
        kh = np.diag([float(h.material.initial_tangent[0]) for h in self.hinges] + [0.0] * (len(self.Bh) - self.ms))
        for ch_, sl in zip(self.chinges, self._cslices):
            sg = self.csgn[sl]
            kh[sl, sl] = sg[:, None] * ch_.initial_k * sg[None, :]
        return self._condensed(kh)

    @staticmethod
    def _kmat(kh):
        return np.diag(kh) if np.ndim(kh) == 1 else kh

    def _condensed(self, kh):
        K, Bh = self.kel, self.Bh
        J = self._kmat(kh) + Bh @ K @ Bh.T
        X = np.linalg.solve(J, Bh @ K)
        return K - K @ Bh.T @ X

    def axial_compression(self, v, h) -> float:
        """The element's axial force (N, compression +) at basic deformations v, hinges h."""
        vel0 = float(v[0] - (self.Bh.T @ h)[0])
        return -(float(self.kel[0, 0]) * vel0 + float(self.q0[0]))

    def _hinge_eval(self, h, v=None):
        f = np.zeros(len(h))
        k = np.zeros(len(h))
        Pc = self.axial_compression(v, h) if (self.pm_any and v is not None) else 0.0
        if self.chinges:
            k = np.zeros((len(h), len(h)))
            for ch_, sl in zip(self.chinges, self._cslices):
                sg = self.csgn[sl]
                q, Kc = ch_.set_trial(sg * h[sl])
                f[sl] = sg * q
                k[sl, sl] = sg[:, None] * Kc * sg[None, :]
            for n, (hg, s) in enumerate(zip(self.hinges, self.sgn)):
                hg.material.set_trial(np.array([s * h[n]]))
                sig = float(hg.material.stress[0])
                f[n] = s * sig
                k[n, n] = float(hg.material.tangent[0])
                if hg.pm is not None and v is not None:
                    r, dr = hg.pm_ratio(Pc, sig >= 0.0)
                    f[n] *= r
                    k[n, n] *= r
                    self._hdr[n] = s * sig * dr
                    hg.pm_state = (Pc, r)
            return f, k
        for n, (hg, s) in enumerate(zip(self.hinges, self.sgn)):
            hg.material.set_trial(np.array([s * h[n]]))
            sig = float(hg.material.stress[0])
            f[n] = s * sig
            k[n] = float(hg.material.tangent[0])
            if hg.pm is not None and v is not None:
                r, dr = hg.pm_ratio(Pc, sig >= 0.0)
                f[n] *= r
                k[n] *= r
                self._hdr[n] = s * sig * dr
                hg.pm_state = (Pc, r)
        return f, k

    def _residual(self, v, h):
        K, Bh = self.kel, self.Bh
        f, kh = self._hinge_eval(h, v)
        vel = v - Bh.T @ h
        qel = K @ vel + self.q0
        return f - (Bh @ qel + self.ch), f, kh, qel

    def _solve_hinges(self, v, h0):
        """Hinge deformations h with M_hinge(h) = q(v - h).

        1. plain Newton (fast path);
        2. if it cycles (piecewise linear laws with stiffness jumps of several
           orders of magnitude: rigid-plastic hinges, Takeda reloading), every
           hinge equation is solved exactly by a bracketed scalar root finder,
           Gauss-Seidel over the hinges of the member.  Each equation is monotone
           in its own deformation because the hinge drops are regularised to at
           most half the member stiffness, so the bracket always exists."""
        if self.chinges:
            return self._solve_coupled(v, h0)
        K, Bh = self.kel, self.Bh
        BKB = Bh @ K @ Bh.T
        h = h0.copy()
        for _ in range(15):
            g, f, kh, qel = self._residual(v, h)
            scale = np.abs(Bh @ qel).max() + np.abs(f).max() + 1.0
            if np.abs(g).max() <= 1e-11 * scale:
                return h, f, kh
            J = self._kmat(kh) + BKB
            try:
                h = h - np.linalg.solve(J, g)
            except np.linalg.LinAlgError:
                break
        h = h0.copy()
        for sweep in range(200):
            h_old = h.copy()
            for k in range(self.ms):
                h[k] = self._scalar_root(v, h, k)
            g, f, kh, qel = self._residual(v, h)
            scale = np.abs(Bh @ qel).max() + np.abs(f).max() + 1.0
            if np.abs(g).max() <= 1e-10 * scale:
                # Newton polish (quadratic once the branches are settled)
                for _ in range(3):
                    J = self._kmat(kh) + BKB
                    hn = h - np.linalg.solve(J, g)
                    gn, fn, khn, qn = self._residual(v, hn)
                    if np.abs(gn).max() < np.abs(g).max():
                        h, g, f, kh, qel = hn, gn, fn, khn, qn
                    else:
                        break
                return h, f, kh
            if np.abs(h - h_old).max() <= 1e-15 * (np.abs(h).max() + 1e-12):
                break
        g, f, kh, qel = self._residual(v, h)
        scale = np.abs(Bh @ qel).max() + np.abs(f).max() + 1.0
        # (as _solve_coupled: next to no strength left, the round-off of the elastic trial forces)
        trial = float(np.abs(Bh @ (K @ v + self.q0) + self.ch).max())
        if np.abs(g).max() <= max(1e-8 * scale, 1e-10 * trial):
            return h, f, kh
        return None

    def _solve_coupled(self, v, h0):
        """(22 Dec 2026, Codex P0-2) The hinge deformations of a member with interacting hinges.  Each interacting
        hinge is solved exactly in series with the member (CoupledHinge.solve_block: one return in the metric of
        the hinge and the member in series), the others held - Gauss-Seidel over the hinges; a member with one
        interacting hinge is done in one pass.  Between sweeps Newton on all the hinges together, kept only while
        the residual falls.  None when not converged (never an unconverged state)."""
        K, Bh = self.kel, self.Bh
        BKB = Bh @ K @ Bh.T
        if self.ms == 0 and len(self.chinges) > 1:
            h = self._solve_together(v)
            if h is not None:
                g, f, kh, qel = self._residual(v, h)
                if np.abs(g).max() <= 1e-6 * (np.abs(Bh @ qel).max() + np.abs(f).max() + 1.0):
                    return h, f, kh
        h = h0.copy()

        def size(f, qel):
            return np.abs(Bh @ qel).max() + np.abs(f).max() + 1.0
        for sweep in range(100):
            h_old = h.copy()
            for k in range(self.ms):
                h[k] = self._scalar_root(v, h, k)
            for ch_, sl in zip(self.chinges, self._cslices):
                sg = self.csgn[sl]
                hh = h.copy()
                hh[sl] = 0.0
                F0 = (Bh @ (K @ (v - Bh.T @ hh) + self.q0) + self.ch)[sl]
                h[sl] = sg * ch_.solve_block(np.diag(BKB)[sl], sg * F0)
            g, f, kh, qel = self._residual(v, h)
            e = float(np.abs(g).max())
            if e <= 1e-11 * size(f, qel):
                return h, f, kh
            best = (e, h, g, f, kh, qel)
            for _ in range(12):
                try:
                    hn = best[1] - np.linalg.solve(self._kmat(best[4]) + BKB, best[2])
                except np.linalg.LinAlgError:
                    break
                gn, fn, khn, qn = self._residual(v, hn)
                en = float(np.abs(gn).max())
                if not en < best[0]:
                    break
                best = (en, hn, gn, fn, khn, qn)
                if en <= 1e-11 * size(fn, qn):
                    break
            e, hn, g, f, kh, qel = best
            if e <= 1e-10 * size(f, qel):
                self._residual(v, hn)  # (the hinges' trial states at hn)
                return hn, f, kh
            h = hn.copy()
            if np.abs(h - h_old).max() <= 1e-15 * (np.abs(h).max() + 1e-12):
                break
        g, f, kh, qel = self._residual(v, h)
        # (24 Dec 2026: next to no strength left, the round-off of the elastic trial forces it is worked out from - 2e-5 of
        # 580 000 N - was taken for a state that does not settle)
        trial = float(np.abs(Bh @ (K @ v + self.q0) + self.ch).max())
        return (h, f, kh) if np.abs(g).max() <= max(1e-8 * size(f, qel), 1e-10 * trial) else None

    def _solve_together(self, v):
        """(22 Dec 2026) The deformations of a member's interacting hinges found at once: the end forces closest to the
        elastic ones, in the metric of the member and its hinges in series, on all their yield surfaces (one closest-point
        problem; its multipliers are the plastic deformations).  One hinge after the other needed thousands of sweeps when
        both ends flow axially: they share one axial force.  The sizes of the surfaces are followed to a state that gives
        them back; None when they do not settle, or for hinges of another kind."""
        from .pmm_hinge import CoupledHinge, closest_point
        chs = self.chinges
        if any(type(c) is not CoupledHinge or c.brittle is not None for c in chs):
            return None
        K, B = self.kel, self.Bh
        kh = np.concatenate([c.series_k() for c in chs])
        ep = np.concatenate([c.C["ep"] for c in chs])
        sg, ch = self.csgn, self.ch
        BD = B.T / kh[None, :]
        Ai = np.linalg.inv(np.eye(K.shape[0]) + K @ BD @ B)
        qtr = Ai @ (self.q0 + K @ (v - B.T @ (sg * ep) - BD @ ch))
        Kc = Ai @ K
        w, V = np.linalg.eigh(0.5 * (Kc + Kc.T))
        ok = w > 1e-14 * w.max()
        R = V[:, ok] * np.sqrt(w[ok])[None, :]
        sizes = [c.C["s"] for c in chs]
        ys = [c.C["yield"] for c in chs]
        q0s = [c._start() for c in chs]
        ptr = sg * (B @ qtr + ch)
        BR = sg[:, None] * (B @ R)
        for it in range(60):
            Ns, ds, Gs = [], [], []
            for c, sl, s in zip(chs, self._cslices, sizes):
                G, b = c._G(s)
                Ns.append(G @ BR[sl])
                ds.append(b - G @ ptr[sl])
                Gs.append(G)
            N, d = np.vstack(Ns), np.concatenate(ds)
            ln = np.sqrt((N * N).sum(axis=1))
            free = ln < 1e-12 * ln.max()
            if np.any(free & (d < -1e-9)):
                return None
            rows = np.nonzero(~free)[0]
            Nu, du = N[rows] / ln[rows, None], d[rows] / ln[rows]
            x0 = np.zeros(R.shape[1])
            try:
                last = [k for k in getattr(self, "_joint", ()) if k < len(rows)]
                got = closest_point(Nu, du, x0, last)
            except np.linalg.LinAlgError:
                try:
                    got = closest_point(Nu, du, x0)
                except np.linalg.LinAlgError:
                    return None
            if got is None:
                return None
            x, act, u = got
            self._joint = list(act)
            act = [int(rows[j]) for j in act]
            p = ptr + BR @ x
            dep, new, start = np.zeros(len(p)), [], 0
            for k, (c, sl, G) in enumerate(zip(chs, self._cslices, Gs)):
                for j, lam in zip(act, u):
                    if start <= j < start + len(G):
                        dep[sl] += lam / ln[j] * G[j - start]
                start += len(G)
                if not np.any(dep[sl]):
                    new.append(c.C["s"])
                    continue
                if ys[k] is None:
                    ys[k] = c._first_yield(p[sl])
                c._s_now = sizes[k]
                new.append(c._size(ys[k], q0s[k], p[sl], dep[sl])[0])
            if all(abs(a - b) <= 1e-12 * max(1.0, b) for a, b in zip(new, sizes)):
                return sg * (ep + dep + p / kh)
            if it > 12:  # (two hinges giving way in turn: what has gone does not come back within the step)
                new = [min(a, b) for a, b in zip(new, sizes)]
            sizes = new
        return None

    def _scalar_root(self, v, h, k):
        """Solve g_k(h_k) = 0 with the other hinge deformations fixed (Illinois method
        on an expanding bracket)."""
        def gk(x):
            hh = h.copy()
            hh[k] = x
            return self._residual(v, hh)[0][k]

        x0 = h[k]
        g0 = gk(x0)
        if g0 == 0.0:
            return x0
        bk = self.Bh[k]
        Kkk = max(float(bk @ self.kel @ bk), 1e-12 * float(np.abs(np.diag(self.kel_clamped)).max()))
        step = abs(g0) / Kkk + 1e-12
        # g is increasing in x: move against the sign of g to bracket the root
        a, ga = x0, g0
        b = x0 - np.sign(g0) * step
        gb = gk(b)
        n = 0
        while np.sign(gb) == np.sign(ga) and n < 60:
            a, ga = b, gb
            step *= 2.0
            b = a - np.sign(ga) * step
            gb = gk(b)
            n += 1
        if np.sign(gb) == np.sign(ga):
            return b
        side = 0
        for _ in range(100):
            c = b - gb * (b - a) / (gb - ga)
            gc = gk(c)
            if gc == 0.0 or abs(b - a) <= 1e-15 * (abs(c) + 1e-12):
                return c
            if np.sign(gc) == np.sign(gb):
                b, gb = c, gc
                if side == -1:
                    ga *= 0.5
                side = -1
            else:
                a, ga = b, gb
                b, gb = c, gc
                side = 1
        return c

    def basic_state(self, v):
        if not len(self.Bh):
            return self.kel @ v + self.q0, self.kel.copy()
        sol = self._solve_hinges(v, self.Th)
        if sol is None:
            # march from the committed state in sub-increments
            h = self.Ch.copy()
            for t in np.linspace(0.0, 1.0, 21)[1:]:
                sol = self._solve_hinges(self.Cv + t * (v - self.Cv), h)
                if sol is None:
                    raise ElementNonConvergence(f"hinged frame element {self.id}: hinge state did not converge")
                h = sol[0]
        h, f, kh = sol
        self.Th = h
        self._hf, self._hk = f, kh
        vel = v - self.Bh.T @ h
        q = self.kel @ vel + self.q0
        Kt = self._condensed(kh)
        if self.pm_any and np.any(self._hdr):
            # the hinges' moments depend on the axial force (P-M): d f / d v0 = hdr dP/dv0, dP/dv0 =
            # -k_axial; the tangent gets + K Bh^T J^-1 F_v
            K, Bh = self.kel, self.Bh
            Fv = np.zeros((len(h), 6))
            Fv[:, 0] = self._hdr * (-float(K[0, 0]))
            J = self._kmat(kh) + Bh @ K @ Bh.T
            Kt = Kt + K @ Bh.T @ np.linalg.solve(J, Fv)
        return q, Kt

    def hinge_loads(self) -> List[np.ndarray]:
        """(23 Dec 2026) The end forces (global) of the member held at its joints for a unit deformation of each hinge:
        what the Ritz vectors of a fast nonlinear analysis start from."""
        return [self.A.T @ (self.B.T @ (self.kel @ b)) for b in self.Bh]

    def commit(self):
        for hg, s, h in zip(self.hinges, self.sgn, self.Th):
            hg.material.commit()
            d = s * h
            hg.max_def = max(hg.max_def, d)
            hg.min_def = min(hg.min_def, d)
            if hg.brittle is not None:
                hg.max_share = max(hg.max_share, hg.share(float(hg.material.stress[0])))
        pl = getattr(self, "pl", None)
        for ch_, sl in zip(self.chinges, self._cslices):
            ch_.set_trial(self.csgn[sl] * self.Th[sl])
            ch_.commit()
            if pl is not None and len(pl) >= 12:
                # (22 Dec 2026) the member's end shear at the hinge (resultant of V2, V3) - capacities that
                # depend on V (parametric concrete hinges)
                o = 0 if ch_.end == "I" else 6
                ch_.V = float(np.hypot(pl[o + 1], pl[o + 2]))
        self.Ch = self.Th.copy()
        self.Cv = self.v.copy()
        self._commit_ext = [(hg.max_def, hg.min_def) for hg in self.hinges]

    def revert(self):
        for hg in self.hinges:
            hg.material.revert()
        for ch_ in self.chinges:
            ch_.revert()
        self.Th = self.Ch.copy()

    def reset(self):
        for hg in self.hinges:
            hg.material.reset()
            hg.max_def = hg.min_def = hg.max_share = 0.0
        for ch_ in self.chinges:
            ch_.reset()
        self.Th = np.zeros(len(self.Bh))
        self.Ch = np.zeros(len(self.Bh))
        self.Cv = np.zeros(6)

    def hinge_points(self):
        """[(deformation, force)] in the order of ``hinge_results``."""
        out = [(s * self.Th[n], (float(hg.material.stress[0]) if hg.material.n else 0.0) * (hg.pm_state[1] if hg.pm is not None else 1.0))
               for n, (hg, s) in enumerate(zip(self.hinges, self.sgn))]
        for ch_ in self.chinges:
            R, _Rp, M = ch_.rotation(ch_.C)
            out.append((R, M))
        return out

    def hinge_results(self) -> List[dict]:
        out = []
        for n, (hg, s) in enumerate(zip(self.hinges, self.sgn)):
            d = float(s * self.Th[n])
            F = float(hg.material.stress[0]) if hg.material.n else 0.0
            perf = hg.performance_force(d, F) if hg.brittle is not None else hg.performance(d)
            row = {"element": self.id, "dof": hg.dof, "end": hg.end, "name": hg.name, "deformation": d,
                   "force": F, "plastic_deformation": max(0.0, abs(d) - hg.yield_of(d)) * np.sign(d),
                   "state": hg.state_label(d), "performance": perf,
                   "max_deformation": hg.max_def, "min_deformation": hg.min_def}
            if hg.brittle is not None:  # (force controlled: the share of the strength used)
                row["share"], row["loses"] = 1.0 if row["state"] == ">E" else hg.share(F), bool(hg.brittle.get("lose"))
                row["peak_share"] = max(hg.max_share, row["share"])
            row["worst"] = hg.worst()
            if hg.pm is not None:
                Pc, r = hg.pm_state
                row.update(force=F * r, pm_axial=-Pc, pm_ratio=r, pm_beyond=bool(hg.pm_beyond(Pc)))
            out.append(row)
        for ch_ in self.chinges:
            T = ch_.C
            R, Rp, M = ch_.rotation(T)
            state, perf = ch_.state_and_performance()
            comp = dict(zip(ch_.dims, T["q"]))
            rot = dict(zip(ch_.dims, T["x"]))
            out.append({"element": self.id, "dof": ch_.dof, "end": ch_.end, "name": ch_.name, "deformation": R,
                        "force": M, "plastic_deformation": Rp, "state": state, "performance": perf,
                        "max_deformation": ch_.max_def, "min_deformation": ch_.min_def,
                        "P": float(comp.get("P", 0.0)), "M2": float(comp.get("M2", 0.0)),
                        "M3": float(comp.get("M3", 0.0)), "R2": float(rot.get("M2", 0.0)),
                        "R3": float(rot.get("M3", 0.0)), "U1": float(rot.get("P", 0.0)),
                        "U1p": float(T["ep"][ch_.dims.index("P")]) if "P" in ch_.dims else 0.0,
                        "angle": ch_._angle(T), "size": float(T["s"]), "interacting": True})
            if getattr(ch_, "brittle", None):  # (force controlled: the share of the strength used)
                out[-1]["share"] = 1.0 if ch_.gone else ch_.held_share(T["q"])
                out[-1]["loses"] = ch_.brittle["lose"]
                out[-1]["peak_share"] = max(ch_.max_share, out[-1]["share"])
            out[-1]["worst"] = ch_.worst
            if getattr(ch_, "fell_through", False):
                out[-1]["fell"] = True
            pl = getattr(self, "pl", None)
            if pl is not None and len(pl) >= 12:  # (22 Dec 2026, Codex P1-5) the member's shears at the hinge
                # (as the section forces: + at end I is the negative of the end force)
                o, sg = (0, -1.0) if ch_.end == "I" else (6, 1.0)
                out[-1].update(V2=float(sg * pl[o + 1]), V3=float(sg * pl[o + 2]))
            if hasattr(ch_, "demand"):  # (parametric: what the level is judged by)
                out[-1]["demand"] = ch_.demand()
        pcl = getattr(self, "pcl", None)
        if pcl:  # (22 Dec 2026) the member's axial force (tension +) against PCL - ASCE 41-13 9.4.2.4.3
            for row in out:
                row.update(member_axial=float(self.q[0]) if self.q is not None else 0.0, pcl=float(pcl),
                           pcl_k=float(getattr(self, "pcl_k", 1.0)))
        return out

    def response(self):
        out = super().response()
        out["hinges"] = self.hinge_results()
        return out


# ============================================================================
class SeriesHingeFrame(ElasticHingeFrame):
    """(24 Dec 2026, Codex P0-01) A member that yields by its fibers - ``core``: fiber hinges at its ends, or fibers all
    along - with concentrated hinges in series: shear and torsion, which the fibers leave elastic, and bending where the
    member has no fibers.  Equilibrium at each hinge and one deformation, the member's and the hinges' together:
    f_h(h) = b . q_core(v - b^T h) + c.  An end release (or its spring) is a row of its own, q_r = k h_r.  Before, a fiber
    hinge took the place of every other hinge of its element, and of the releases."""

    kind = "SeriesHingeFrame"

    def __init__(self, fe: FrameFormulation, core: NLFrame, hinges: Sequence[FrameHinge]):
        super().__init__(fe, hinges)
        self.core = core
        n = len(self._rel_idx)
        if n:
            rows = np.zeros((n, 6))
            rows[np.arange(n), self._rel_idx] = 1.0
            self.Bh = np.vstack([self.Bh, rows])
            m = len(self.Bh)
            self.ch, self._hdr, self.Th, self.Ch = (np.zeros(m) for _ in range(4))
        self.kel = self.kel_clamped = core.basic_initial_stiffness()

    # what the results and the fiber windows read of a fiber member
    fiber_hinges = property(lambda self: getattr(self.core, "fiber_hinges", None))
    secs = property(lambda self: self.core.secs)
    bi = property(lambda self: self.core.bi)

    def set_loads(self, loads):
        new = super().set_loads(loads)
        self.core.set_loads(loads)
        return new

    def _loads_changed(self):
        self.ch = np.array([self._load_share(h) for h in self.hinges] + [0.0] * (len(self.Bh) - len(self.hinges)))

    def basic_initial_stiffness(self):
        self.kel = self.core.basic_initial_stiffness()
        return self._condensed(np.array([float(h.material.initial_tangent[0]) for h in self.hinges] + list(self._rel_k)))

    def _hinge_eval(self, h, v=None):
        f, k = np.zeros(len(h)), np.zeros(len(h))
        for n, (hg, s) in enumerate(zip(self.hinges, self.sgn)):
            hg.material.set_trial(np.array([s * h[n]]))
            f[n], k[n] = s * float(hg.material.stress[0]), float(hg.material.tangent[0])
        f[self.ms:], k[self.ms:] = self._rel_k * h[self.ms:], self._rel_k
        return f, k

    def _residual(self, v, h):
        f, kh = self._hinge_eval(h)
        q, self.kel = self.core.basic_state(v - self.Bh.T @ h)
        return f - (self.Bh @ q + self.ch), f, kh, q

    def _scale(self, f, q):
        return max(float(np.abs(self.Bh @ q + self.ch).max()), float(np.abs(f).max()), 1e-6 * float(np.abs(q).max())) + 1e-3

    def _solve_hinges(self, v, h0):
        """Newton with a step halved while it does not bring the hinges nearer to equilibrium; where the laws' kinks defeat
        it, each hinge in turn by a bracketed root (ElasticHingeFrame._scalar_root), then Newton again."""
        h = np.array(h0, float)
        got = self._newton(v, h)
        if got is None:
            self.core.revert()
            for _ in range(60):
                old = h.copy()
                for k in range(len(h)):
                    h[k] = self._scalar_root(v, h, k)
                got = self._newton(v, h)
                if got is not None or np.abs(h - old).max() <= 1e-15 * (np.abs(h).max() + 1e-12):
                    break
        return got

    def _newton(self, v, h, tol: float = 1e-10, enough: float = 1e-7):
        g, f, kh, q = self._residual(v, h)
        e = float(np.abs(g).max())
        for _ in range(40):
            if e <= tol * self._scale(f, q):
                return h, f, kh
            try:
                dh = np.linalg.solve(np.diag(kh) + self.Bh @ self.kel @ self.Bh.T, g)
            except np.linalg.LinAlgError:
                return None
            for a in (1.0, 0.5, 0.25, 0.1, 0.02):
                hn = h - a * dh
                try:
                    gn, fn, khn, qn = self._residual(v, hn)
                except ElementNonConvergence:
                    self.core.revert()
                    continue
                if float(np.abs(gn).max()) < e:
                    break
            else:
                break
            h, g, f, kh, q, e = hn, gn, fn, khn, qn, float(np.abs(gn).max())
        g, f, kh, q = self._residual(v, h)  # (the trial states of the best one)
        return (h, f, kh) if float(np.abs(g).max()) <= enough * self._scale(f, q) else None

    def basic_state(self, v):
        try:
            sol = self._solve_hinges(v, self.Th)
        except ElementNonConvergence:
            sol = None
        if sol is None:  # (from the committed state, in steps)
            self.core.revert()
            h = self.Ch.copy()
            for t in np.linspace(0.0, 1.0, 21)[1:]:
                sol = self._solve_hinges(self.Cv + t * (v - self.Cv), h)
                if sol is None:
                    raise ElementNonConvergence(f"frame element {self.id}: its fibers and hinges did not converge")
                h = sol[0]
        self.Th, self._hf, self._hk = sol
        q, self.kel = self.core.basic_state(v - self.Bh.T @ self.Th)
        return q, self._condensed(self._hk)

    def hinge_loads(self) -> List[np.ndarray]:
        k0 = self.core.basic_initial_stiffness()
        return self.core.hinge_loads() + [self.A.T @ (self.B.T @ (k0 @ b)) for b in self.Bh[:self.ms]]

    def commit(self):
        super().commit()
        self.core.commit()

    def revert(self):
        super().revert()
        self.core.revert()

    def reset(self):
        super().reset()
        self.core.reset()

    def hinge_points(self):
        return (self.core.hinge_points() if hasattr(self.core, "hinge_points") else []) + super().hinge_points()

    def hinge_results(self) -> List[dict]:
        self.core.pcl, self.core.pcl_k = getattr(self, "pcl", None), getattr(self, "pcl_k", 1.0)
        return (self.core.hinge_results() if hasattr(self.core, "hinge_results") else []) + super().hinge_results()

    def response(self):
        return dict(self.core.response(), **super().response())


def _limit_share(N: float, tl, cl) -> float:
    """The axial force the member would take without its limit, of that limit (1: at it)."""
    lim = tl if N >= 0.0 else cl
    return 0.0 if lim is None else abs(N) / lim if lim > 0.0 else float("inf") if N else 0.0


class LimitedHingeFrame(ElasticHingeFrame):
    """(24 Dec 2026, Codex P0-02) An elastic member with bending, shear or torsion hinges and a tension / compression limit: its
    axial force, apart from the hinges, is held at the limit with no axial stiffness while it is there - as AxialLimitFrame.
    Before, the limit was left out with a warning."""

    kind = "LimitedHingeFrame"
    capped = False

    def basic_state(self, v):
        q, k = super().basic_state(v)
        share = 0.5 * float(self.R_ss[6] - self.R_ss[0])  # (the span loads' part: the limit is of the mean axial force)
        N, tl, cl = float(q[0]) + share, self.el.tension_limit, self.el.compression_limit
        cap = tl if (tl is not None and N > tl) else (-cl if (cl is not None and N < -cl) else None)
        self.capped = cap is not None
        self.limit_share = _limit_share(N, tl, cl)
        if self.capped:
            q, k = q.copy(), k.copy()
            q[0] = cap - share
            k[0, :] = k[:, 0] = 0.0
        return q, k


class AxialLimitFrame(NLFrame):
    """Elastic member with tension / compression limits (CSI frame T/C limits): the
    linear member of the static analysis (end releases, joint offsets, rigid zones,
    elastic foundation) whose axial force is capped at the limit, with no axial
    stiffness while capped.  P-Delta: the consistent geometric stiffness of the
    (capped) axial force; large displacements are not supported."""

    kind = "AxialLimitFrame"

    def __init__(self, fe: FrameFormulation, geom: str = "Linear"):
        super().__init__(fe, geom)
        k = fe.kin
        self.Ae = k.R12 @ k.T_off  # node DOFs (global) -> element end DOFs (local)
        Kc, _, _ = fe.condense(fe.local_stiffness_unreleased())
        self.Kc = Kc
        self.fc = np.zeros(12)
        self.N = 0.0
        self.capped = False

    def set_geometry(self, geom: str):
        g = geom.lower().replace("-", "").replace("_", "").replace(" ", "")
        if g in ("corotational", "corot", "largedisplacement", "largedisplacements", "pdeltalargedisplacements"):
            from ...model.base import ModelError
            raise ModelError("UNSUPPORTED_TC_LIMITS",
                             f"Frame element {self.el.id}: tension / compression limits are not supported with "
                             "large displacements - use P-Delta or no geometric nonlinearity, or remove the limits")
        self.geom = "pdelta" if g == "pdelta" else "linear"

    def set_loads(self, loads):
        self.loads = list(loads)
        f_local = self.fe.fixed_end_load_vector(self.loads) if self.loads else np.zeros(12)
        _, self.fc, _ = self.fe.condense(self.fe.local_stiffness_unreleased(), f_local)
        return True

    def basic_initial_stiffness(self):
        raise NotImplementedError

    def initial_stiffness_global(self) -> np.ndarray:
        return self.Ae.T @ self.Kc @ self.Ae

    def set_trial(self, ug: np.ndarray, vg: Optional[np.ndarray] = None):
        ue = self.Ae @ ug
        f = self.Kc @ ue - self.fc
        K = self.Kc.copy()
        N = 0.5 * (f[6] - f[0])  # tension positive
        tl, cl = self.el.tension_limit, self.el.compression_limit
        cap = tl if (tl is not None and N > tl) else (-cl if (cl is not None and N < -cl) else None)
        self.capped = cap is not None
        self.limit_share = _limit_share(N, tl, cl)
        if cap is not None:
            d = cap - N
            f[6] += d
            f[0] -= d
            K[[0, 6], :] = 0.0
            K[:, [0, 6]] = 0.0
            N = cap
        self.N = N
        self.pl = f
        p = self.Ae.T @ f
        k = self.Ae.T @ K @ self.Ae
        if self.geom == "pdelta":
            Kg = self.fe.geometric_stiffness_global(N)
            p = p + Kg @ ug
            k = k + Kg
        self.p, self.k = p, k

    def end_forces_local(self) -> np.ndarray:
        return self.pl.copy()

    def commit(self):
        pass

    def revert(self):
        pass

    def reset(self):
        self.capped = False

    def response(self) -> dict:
        return {"axial_force": self.N, "capped": self.capped}


# ============================================================================
class Link:
    """Zero-length link (CSI link with zero length / OpenSees zeroLength).

    ``axes``: rows = link local 1, 2, 3 in global.  ``materials``: dict DOF
    index (0..5 = U1 U2 U3 R1 R2 R3) -> uniaxial material.  Deformation =
    local motion of joint J relative to joint I (or of the single joint of a
    grounded link)."""

    kind = "Link"

    def __init__(self, link_id: int, node_i: int, node_j: Optional[int], axes: np.ndarray,
                 materials: Dict[int, UniaxialMaterial], name: str = ""):
        self.id = link_id
        self.name = name
        self.nodes = (node_i,) if node_j is None else (node_i, node_j)
        R = np.asarray(axes, float)
        T = np.zeros((6, 6))
        T[:3, :3] = R
        T[3:, 3:] = R
        if node_j is None:
            self.Tg = T  # d = T u_i
        else:
            self.Tg = np.hstack([-T, T])  # d = T (u_j - u_i)
        self.mats = dict(materials)
        self.dofs_used = np.array(sorted(self.mats), dtype=int)
        self.rate_dependent = any(m.rate_dependent for m in self.mats.values())
        self.p = np.zeros(self.Tg.shape[1])
        self.k = np.zeros((self.Tg.shape[1],) * 2)
        self.c = None
        self.d = np.zeros(6)
        self.f = np.zeros(6)

    def set_loads(self, loads):
        return False

    def set_trial(self, ug, vg=None):
        d = self.Tg @ ug
        r = self.Tg @ vg if vg is not None else np.zeros(6)
        f = np.zeros(6)
        kd = np.zeros(6)
        cd = np.zeros(6)
        for i, m in self.mats.items():
            m.set_trial(np.array([d[i]]), np.array([r[i]]))
            f[i] = float(m.stress[0])
            kd[i] = float(m.tangent[0])
            cd[i] = float(m.damping_tangent[0])
        self.d, self.f = d, f
        self.p = self.Tg.T @ f
        self.k = self.Tg.T @ np.diag(kd) @ self.Tg
        self.c = self.Tg.T @ np.diag(cd) @ self.Tg if self.rate_dependent else None

    def initial_stiffness_global(self):
        kd = np.zeros(6)
        for i, m in self.mats.items():
            kd[i] = float(m.initial_tangent[0])
        return self.Tg.T @ np.diag(kd) @ self.Tg

    def commit(self):
        for m in self.mats.values():
            m.commit()

    def revert(self):
        for m in self.mats.values():
            m.revert()

    def reset(self):
        for m in self.mats.values():
            m.reset()

    def response(self):
        return {"deformation": self.d.copy(), "force": self.f.copy()}
