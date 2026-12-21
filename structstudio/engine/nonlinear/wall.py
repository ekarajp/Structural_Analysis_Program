"""Nonlinear wall (shell) element: a layered membrane with directional behaviour.

(22 Dec 2026, wall hinges - plan step 2.)  The element is the program's four-node shell
(``elements.shell.ShellFormulation``) with its membrane part made nonlinear in the way a
layered shell with *directional* material components works: each membrane stress
component is linear, nonlinear or inactive on its own and the components are uncoupled
(Poisson's ratio zero).  The "vertical wall" use (the wall's local 2 axis vertical):

* s22 (vertical): concrete by its uniaxial curve over the thickness t, plus the vertical
  bars smeared as a layer of area As/s per unit length, by the bars' uniaxial curve;
* s11 (horizontal) = Ec e11 and s12 = Ec/2 g12 (linear, uncoupled, nu = 0);
* bending (out of plane), transverse shear and the drilling tie stay linear, as in the
  linear shell (its plate formulation, bending thickness and modifiers).

Nonlinear behaviour is sampled at the 2 x 2 Gauss points of the element - "two fibers"
in each in-plane direction per element.  The membrane displacements are the bilinear
field plus the two incompatible bending modes (QM6) of the linear shell; with nonlinear
stresses their amplitudes are found element by element (local Newton) and condensed.

Source of the modelling approach: the layered-shell "practical shear-wall model"
(directional components, only the vertical membrane stress nonlinear, vertical rebar as
uniaxial layers, linear plate) of the analysis reference of the program the user compares
with (kept on G:, not in this repository).  In the linear limit (both curves linear,
nu = 0) the element is the linear shell exactly - tested."""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..elements.shell import _G2, DRILLING_FACTOR, ShellFormulation, _shape


def _shape_N(xi, eta):
    return _shape(xi, eta)[0]
from .elements import ElementNonConvergence
from .materials import UniaxialMaterial


class NLWallShell:
    """``shell``: the element's ShellFormulation (geometry, axes, plate part).
    ``concrete``: uniaxial material (stress in Pa, compression negative) for s22 of the
    concrete; ``rebar``: uniaxial material of the vertical bars, ``rho_t``: their area per
    unit length of wall (m2/m: both curtains together); ``Ec``: the concrete's modulus for
    the linear components.  Units SI."""

    kind = "Wall"

    def __init__(self, shell: ShellFormulation, concrete: UniaxialMaterial, rebar: Optional[UniaxialMaterial],
                 rho_t: float, Ec: float, name: str = ""):
        el = shell.el
        if len(set(el.nodes)) != 4:
            raise ValueError(f"wall element {el.id}: a nonlinear wall needs four-node elements")
        self.shell = shell
        self.id = el.id
        self.replaces_shell = el.id
        self.name = name or getattr(el, "object", "")
        self.nodes = tuple(el.nodes)
        self.t = float(el.thickness)
        self.Ec = float(Ec)
        self.rho_t = float(rho_t)
        self.conc = concrete.clone(4)
        self.bars = rebar.clone(4) if (rebar is not None and rho_t > 0) else None
        self.rate_dependent = False
        self._prepare()
        self.alpha = np.zeros(4)
        self.alpha_c = np.zeros(4)
        self.p = np.zeros(24)
        self.k = np.zeros((24, 24))
        self.c = None
        self.eps = np.zeros((4, 3))
        self.N = np.zeros((4, 3))
        # the largest vertical tension / compression strain reached (committed states)
        self.peak = np.zeros(2)
        self.peak_c = np.zeros(2)
        p = rebar.params() if (rebar is not None and rho_t > 0) else {}
        fy, Es = p.get("Fy") or p.get("fy"), p.get("E0") or p.get("E")
        self.eps_y = abs(fy / Es) if fy and Es else None
        cp = concrete.params()
        e0 = cp.get("epsc0")
        self.eps_c0 = abs(e0) if e0 else None

    # ------------------------------------------------------------ set up
    def _prepare(self):
        s = self.shell
        Dm, Db, Ds = s.constitutive()
        drill = DRILLING_FACTOR * s.el.G * s.el.thickness
        self.Bm, self.Ba, self.det = [], [], []
        Kl = np.zeros((24, 24))
        Kda = np.zeros((24, 4))
        Kaa_d = np.zeros((4, 4))
        for xi in _G2:
            for eta in _G2:
                N, Bm, Bb, Bs, Bd, det = s._matrices(xi, eta)
                Kl += (Bb.T @ Db @ Bb + Bs.T @ Ds @ Bs + Bd.T @ Bd * drill) * det
                Bda = s._incompatible_Bd(xi, eta)
                Kaa_d += Bda.T @ Bda * drill * det
                Kda += Bd.T @ Bda * drill * det
                self.Bm.append(Bm)
                self.Ba.append(s._incompatible_B(xi, eta))
                self.det.append(det)
        self.Bm = np.array(self.Bm)   # (4, 3, 24)
        self.Ba = np.array(self.Ba)   # (4, 3, 4)
        self.det = np.array(self.det)
        self.K_lin = Kl               # plate + transverse shear + drilling (local)
        self.K_da = Kda
        self.K_aa_d = Kaa_d
        self.R = s.R                  # 24 x 24 global -> local
        # a stabilising fraction of the elastic incompatible-mode stiffness: with every
        # Gauss point at a zero tangent (concrete crushed / bars yielded across the
        # element) the mode amplitudes are otherwise undetermined (no physical effect)
        De = np.array([self.t * self.Ec, self.t * self.Ec, self.t * 0.5 * self.Ec])
        self.K_aa_stab = 1e-8 * np.einsum("gji,j,gjk,g->ik", self.Ba, De, self.Ba, self.det)

    # ------------------------------------------------------------ material
    def _membrane(self, eps: np.ndarray, trial: bool = True):
        """Membrane forces N (4, 3) per length and their tangent D (4, 3) at the Gauss points."""
        t, Ec = self.t, self.Ec
        e11, e22, g12 = eps[:, 0], eps[:, 1], eps[:, 2]
        self.conc.set_trial(e22)
        N22 = t * self.conc.stress
        D22 = t * self.conc.tangent
        if self.bars is not None:
            self.bars.set_trial(e22)
            N22 = N22 + self.rho_t * self.bars.stress
            D22 = D22 + self.rho_t * self.bars.tangent
        N = np.column_stack([t * Ec * e11, N22, t * 0.5 * Ec * g12])
        D = np.column_stack([np.full(4, t * Ec), D22, np.full(4, t * 0.5 * Ec)])
        return N, D

    # ------------------------------------------------------------ element API
    def set_loads(self, loads):
        return False

    def _state(self, ul: np.ndarray, alpha: np.ndarray):
        eps = np.einsum("gij,j->gi", self.Bm, ul) + np.einsum("gij,j->gi", self.Ba, alpha)
        N, D = self._membrane(eps)
        w = self.det
        fu = np.einsum("gji,gj,g->i", self.Bm, N, w) + self.K_lin @ ul + self.K_da @ alpha
        ra = np.einsum("gji,gj,g->i", self.Ba, N, w) + self.K_da.T @ ul + self.K_aa_d @ alpha
        Kuu = np.einsum("gji,gj,gjk,g->ik", self.Bm, D, self.Bm, w) + self.K_lin
        Kua = np.einsum("gji,gj,gjk,g->ik", self.Bm, D, self.Ba, w) + self.K_da
        Kaa = np.einsum("gji,gj,gjk,g->ik", self.Ba, D, self.Ba, w) + self.K_aa_d + self.K_aa_stab
        return eps, N, fu, ra, Kuu, Kua, Kaa

    def set_trial(self, ug: np.ndarray, vg=None):
        ul = self.R @ np.asarray(ug, float)
        a = self.alpha_c.copy()
        scale = None
        for _ in range(25):
            eps, N, fu, ra, Kuu, Kua, Kaa = self._state(ul, a)
            if scale is None:
                scale = max(np.abs(fu).max(), np.abs(np.diag(Kaa)).max() * 1e-12, 1e-12)
            if np.abs(ra).max() <= 1e-10 * scale:
                break
            a = a - np.linalg.solve(Kaa, ra)
        else:
            raise ElementNonConvergence(f"wall element {self.id}: incompatible modes did not converge")
        self.alpha = a
        self.eps, self.N = eps, N
        X = np.linalg.solve(Kaa, Kua.T)
        kl = Kuu - Kua @ X
        pl = fu - Kua @ np.linalg.solve(Kaa, ra)
        self.k = self.R.T @ (0.5 * (kl + kl.T)) @ self.R
        self.p = self.R.T @ pl

    def initial_stiffness_global(self):
        w = self.det
        D = np.column_stack([np.full(4, self.t * self.Ec),
                             self.t * self.conc.initial_tangent
                             + (self.rho_t * self.bars.initial_tangent if self.bars is not None else 0.0),
                             np.full(4, self.t * 0.5 * self.Ec)])
        Kuu = np.einsum("gji,gj,gjk,g->ik", self.Bm, D, self.Bm, w) + self.K_lin
        Kua = np.einsum("gji,gj,gjk,g->ik", self.Bm, D, self.Ba, w) + self.K_da
        Kaa = np.einsum("gji,gj,gjk,g->ik", self.Ba, D, self.Ba, w) + self.K_aa_d
        kl = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)
        return self.R.T @ (0.5 * (kl + kl.T)) @ self.R

    def commit(self):
        self.conc.commit()
        if self.bars is not None:
            self.bars.commit()
        self.alpha_c = self.alpha.copy()
        e = self.eps[:, 1]
        self.peak = np.array([max(self.peak[0], float(e.max())), min(self.peak[1], float(e.min()))])
        self.peak_c = self.peak.copy()

    def revert(self):
        self.conc.revert()
        if self.bars is not None:
            self.bars.revert()
        self.alpha = self.alpha_c.copy()
        self.peak = self.peak_c.copy()

    def reset(self):
        self.conc.reset()
        if self.bars is not None:
            self.bars.reset()
        self.alpha = np.zeros(4)
        self.alpha_c = np.zeros(4)
        self.peak = np.zeros(2)
        self.peak_c = np.zeros(2)

    def result(self) -> dict:
        """The element's state for the wall hinge results: vertical strains now and the largest
        reached, and what they mean against the curves (bars past yield, concrete past the
        strain of its peak stress)."""
        e = self.eps[:, 1]
        return {"wall": self.name, "element": self.id, "e_max": float(e.max()), "e_min": float(e.min()),
                "peak_max": self.peak[0], "peak_min": self.peak[1], "eps_y": self.eps_y, "eps_c0": self.eps_c0,
                "N22": self.N[:, 1].copy()}

    def response(self):
        """Strains (e11, e22, g12) and membrane forces per length (N11, N22, N12) at the
        Gauss points; the vertical strain is the concrete's and the bars'."""
        return {"strain": self.eps.copy(), "force": self.N.copy(),
                "concrete_stress": self.conc.stress.copy(),
                "bar_stress": None if self.bars is None else self.bars.stress.copy()}


# ============================================================================
# Fiber wall hinge: an equivalent frame on the wall's centre line (22 Dec 2026)
# ============================================================================
class WallFrame:
    """A wall object (one four-node shell element, nodes 1-2 bottom, 3-4 top as the shell's
    local axes run: local 1 along the wall, local 2 up) whose in-plane vertical and shear
    behaviour is an equivalent frame from the middle of the bottom edge to the middle of the top
    edge; the edges stay straight - the frame's end node follows its edge (translations: the
    edge's mean; in-plane rotation: the edge's tilt, (w2 - w1) / L).  The frame is ``frame``
    (an NLFrame - a force-based fiber member); the shell keeps its horizontal membrane stress
    (s11), plate bending and transverse shear (linear), and a small drilling tie.

    Units SI.  Out of the wall's plane the frame takes nothing (its out-of-plane end motions are
    held at zero inside this element: the shell carries those)."""

    kind = "WallFrame"

    def __init__(self, shell: ShellFormulation, frame, name: str = "", info: Optional[dict] = None):
        el = shell.el
        if len(set(el.nodes)) != 4:
            raise ValueError(f"wall element {el.id}: a fiber wall hinge needs a four-node element")
        self.shell = shell
        self.frame = frame
        self.id = el.id
        self.replaces_shell = el.id
        self.name = name or getattr(el, "object", "")
        self.info = dict(info or {})
        self.rate_dependent = False
        self.c = None
        xy = shell.xy  # (4, 2) local coordinates (1 along, 2 up)
        bottom = np.argsort(xy[:, 1])[:2]
        top = np.argsort(xy[:, 1])[2:]
        self.bottom = bottom[np.argsort(xy[bottom, 0])]  # (left, right)
        self.top = top[np.argsort(xy[top, 0])]
        self.nodes = tuple(el.nodes)
        ax = shell.axes  # rows: local 1 (along), 2 (up), 3 (normal) in global
        self.Lb = float(xy[self.bottom[1], 0] - xy[self.bottom[0], 0])
        self.Lt = float(xy[self.top[1], 0] - xy[self.top[0], 0])
        # C (12 x 24): the frame's two end nodes (global 6 DOFs each) from the four corners (global)
        # frame local axes: 1 = wall up, 2 = along the wall, 3 = normal (M3 in the wall's plane)
        C = np.zeros((12, 24))
        for end, (a, b), Le in ((0, self.bottom, self.Lb), (1, self.top, self.Lt)):
            r = 6 * end
            for n in (a, b):
                # in-plane translations (along, up) of the edge's mean, in global components
                P = np.outer(ax[0], ax[0]) + np.outer(ax[1], ax[1])
                C[r:r + 3, 6 * n:6 * n + 3] += 0.5 * P
            # in-plane rotation (about the normal) = (w_b - w_a) / L, w = displacement along local 2
            C[r + 3:r + 6, 6 * b:6 * b + 3] += np.outer(ax[2], ax[1]) / Le
            C[r + 3:r + 6, 6 * a:6 * a + 3] -= np.outer(ax[2], ax[1]) / Le
        self.C = C
        # the shell's part: s11 membrane, plate, transverse shear (linear) and a drilling tie of
        # 1e-4 of the shell's (keeps the corner rotations about the normal determined without
        # stiffening the wall in shear, which the frame carries)
        Dm, Db, Ds = shell.constitutive()
        Dm11 = np.zeros((3, 3))
        Dm11[0, 0] = Dm[0, 0]
        drill = 1e-4 * DRILLING_FACTOR * el.G * el.thickness
        K = np.zeros((24, 24))
        for xi in _G2:
            for eta in _G2:
                N, Bm, Bb, Bs, Bd, det = shell._matrices(xi, eta)
                K += (Bm.T @ Dm11 @ Bm + Bb.T @ Db @ Bb + Bs.T @ Ds @ Bs + Bd.T @ Bd * drill) * det
        self.K_shell = shell.R.T @ (0.5 * (K + K.T)) @ shell.R
        self.p = np.zeros(24)
        self.k = self.K_shell.copy()
        self.peak = {}
        self.peak_c = {}
        # the hinge regions' rotation at the first yield of their end section (bars past fy/Es or
        # concrete past its peak strain): the plastic rotation is the rotation beyond it
        self.theta_y = {}
        self.theta_y_c = {}

    # ------------------------------------------------------------ element API
    def set_geometry(self, geom: str):
        g = "linear" if geom == "corotational" else geom
        self.frame.set_geometry(g)

    def commit_geometry(self):
        pass

    def set_loads(self, loads):
        return False

    def set_trial(self, ug: np.ndarray, vg=None):
        ug = np.asarray(ug, float)
        self.frame.set_trial(self.C @ ug)
        self.p = self.C.T @ self.frame.p + self.K_shell @ ug
        self.k = self.C.T @ self.frame.k @ self.C + self.K_shell

    def initial_stiffness_global(self):
        return self.C.T @ self.frame.initial_stiffness_global() @ self.C + self.K_shell

    def commit(self):
        self.frame.commit()
        r = self.result()
        ey, ec = self.info.get("eps_y"), self.info.get("eps_c0")
        for end in ("i", "j"):
            if end in self.theta_y or f"theta_{end}" not in r:
                continue
            hi, lo = r.get(f"emax_{end}", 0.0), r.get(f"emin_{end}", 0.0)
            if (ey is not None and hi > ey) or (ec is not None and -lo > ec):
                self.theta_y[end] = abs(r[f"theta_{end}"])
        self.theta_y_c = dict(self.theta_y)
        r = self.result()
        for k in ("theta_p_i", "theta_p_j"):
            self.peak[k] = max(self.peak.get(k, 0.0), abs(r.get(k, 0.0)))
        self.peak["e_max"] = max(self.peak.get("e_max", 0.0), r["e_max"])
        self.peak["e_min"] = min(self.peak.get("e_min", 0.0), r["e_min"])
        self.peak_c = dict(self.peak)

    def revert(self):
        self.frame.revert()
        self.peak = dict(self.peak_c)
        self.theta_y = dict(self.theta_y_c)

    def reset(self):
        self.frame.reset()
        self.peak, self.peak_c = {}, {}
        self.theta_y, self.theta_y_c = {}, {}

    def membrane(self, F_lin: np.ndarray) -> np.ndarray:
        """Membrane forces per length at the Gauss points (as the shell results): F11 the shell's
        own (``F_lin`` - the linear shell's, whose s11 part this element keeps); F22 and F12 from
        the equivalent frame (P / lw and M across the wall: F22 = N/lw - 12 M y / lw^3; F12 =
        V / lw, in the shell's sign), the frame's section moment at each Gauss point's height."""
        f = self.frame
        q = np.asarray(f.q, float)
        N, Mi, Mj = float(q[0]), float(q[1]), float(q[2])
        lw = self.info.get("lw") or self.Lb
        xy = self.shell.xy
        xc = 0.5 * (xy[self.bottom[0], 0] + xy[self.bottom[1], 0])
        zb = float(np.mean(xy[self.bottom, 1]))
        H = float(np.mean(xy[self.top, 1])) - zb
        out = np.array(F_lin, float).copy()
        g = 0
        for xi in _G2:
            for eta in _G2:
                Nn = _shape_N(xi, eta)
                p = Nn @ xy
                s = (p[1] - zb) / H
                M = (s - 1.0) * Mi + s * Mj
                y = p[0] - xc
                out[g, 1] = N / lw - 12.0 * M * y / lw ** 3
                out[g, 2] = -(Mi + Mj) / f.L / lw  # (the shell's F12 sign: checked against the linear shell)
                g += 1
        return out

    # ------------------------------------------------------------ results
    def result(self) -> dict:
        """The hinge regions' state: axial force (tension +), in-plane moments at the bottom and top
        (the frame's basic end moments: the section moment is -Mi at the bottom, Mj at the top),
        shear, and for each end the rotation of its hinge region (the curvatures of that end's fiber
        sections - the lower / upper half - times their lengths) and the plastic rotation, the
        rotation beyond that at the first yield of the end section (bars past fy/Es or concrete
        past the strain of its peak stress; 0 before), and the extreme fiber strains
        (compression -, tension +), the bars' area in tension and in compression there."""
        f = self.frame
        q = np.asarray(f.q, float)
        L = f.L
        N = float(q[0])
        Mi, Mj = float(q[1]), float(q[2])
        V = (Mi + Mj) / L
        info = self.info
        EI = info.get("EI", 1.0)
        out = {"wall": self.name, "element": self.id, "kind": "Fiber", "N": N, "Mi": Mi, "Mj": Mj, "V": V,
               "e_max": 0.0, "e_min": 0.0, "eps_y": info.get("eps_y"), "eps_c0": info.get("eps_c0"),
               "lw": info.get("lw"), "t": info.get("t"), "fc": info.get("fc"), "fy": info.get("fy"),
               "boundary": info.get("boundary"), "lp": info.get("lp_i")}
        e = f.T["e"] if getattr(f, "T", None) is not None else None
        if e is None:
            return out
        xi = np.asarray(f.bi.xi, float)
        kinds = list(f.bi.kinds)
        wL = np.asarray(f.wL, float)
        fib = np.array([k not in ("interior",) and f.secs.sections[k_] is not None
                        for k_, k in enumerate(kinds)]) if hasattr(f.secs, "sections") else np.array(
            [k != "interior" for k in kinds])
        yb = np.asarray(info.get("y_bars", []), float)
        Ab = np.asarray(info.get("A_bars", []), float)
        for end, sel in (("i", (xi <= 0.5) & fib), ("j", (xi > 0.5) & fib)):
            idx = np.flatnonzero(sel)
            if not len(idx):
                continue
            kz = e[idx, 1]
            th = float(np.sum(wL[idx] * kz))
            out[f"theta_{end}"] = th
            ty = self.theta_y.get(end)
            out[f"theta_p_{end}"] = max(abs(th) - ty, 0.0) if ty is not None else 0.0
            k0 = idx[0] if end == "i" else idx[-1]  # the end section
            e0, k = float(e[k0, 0]), float(e[k0, 1])
            ev = [e0 - k * yy for yy in (info.get("y_extreme") or ())]
            if ev:
                out[f"emax_{end}"], out[f"emin_{end}"] = max(ev), min(ev)
                out["e_max"] = max(out["e_max"], max(ev))
                out["e_min"] = min(out["e_min"], min(ev))
            if len(yb):
                eb = e0 - k * yb
                out[f"As_t_{end}"] = float(Ab[eb > 0].sum())
                out[f"As_c_{end}"] = float(Ab[eb <= 0].sum())
        out["peak"] = dict(self.peak)
        return out


class WallPMFrame(WallFrame):
    """(22 Dec 2026) A P-M3 wall hinge: a :class:`WallFrame` whose frame is an elastic member with a
    rigid-plastic M3 hinge at each end (elements.ElasticHingeFrame), ASCE 41-17 Table 10-19 (i).
    ``make(P)`` gives the hinges and what they were made with for an axial force P (N, compression
    +); the hinges are made again at the start of a case that continues from another
    (:meth:`start_case`, the ratios of the table at the axial force then) unless they have yielded."""

    kind = "WallPMFrame"

    def __init__(self, shell, frame, name: str = "", info: Optional[dict] = None, make=None):
        super().__init__(shell, frame, name, info)
        self.make = make
        self._ug = np.zeros(24)
        self._ug_c = np.zeros(24)
        self.calibrated = False

    def set_trial(self, ug, vg=None):
        self._ug = np.asarray(ug, float).copy()
        super().set_trial(ug, vg)

    def drift(self) -> float:
        """The wall object's story drift (ASCE 41-17 Fig. 10-5): the top edge's mean displacement along
        the wall less the bottom edge's, over the height (the trial state)."""
        u = self.C @ self._ug
        H = self.info.get("H") or 1.0
        return float(self.shell.axes[0] @ (u[6:9] - u[0:3])) / H

    def commit(self):
        self.frame.commit()
        self._ug_c = self._ug.copy()
        self.peak_drift = max(getattr(self, "peak_drift", 0.0), abs(self.drift()))

    def revert(self):
        self.frame.revert()
        self._ug = self._ug_c.copy()

    def reset(self):
        self.frame.reset()
        self._ug = np.zeros(24)
        self._ug_c = np.zeros(24)
        self.peak_drift = 0.0

    def yielded(self) -> bool:
        for h in self.frame.hinges:
            if h.max_def > h.yield_of(1.0) * (1 + 1e-6) or -h.min_def > h.yield_of(-1.0) * (1 + 1e-6):
                return True
        return False

    def start_case(self) -> bool:
        """The hinges made again for the axial force of the state the case starts from (the gravity
        case before a push) - not once they have yielded.  True when made again."""
        if self.make is None or self.yielded():
            return False
        f = self.frame
        Pc = -float(np.asarray(f.q, float)[0])
        hinges, used = self.make(Pc)
        f.hinges = hinges
        f.pm_any = any(h.pm is not None for h in hinges)
        f.Th = np.zeros(len(hinges))
        f.Ch = np.zeros(len(hinges))
        self.info["used"] = used
        self.calibrated = True
        self.set_trial(self._ug_c)
        self.commit()
        return True

    def result(self) -> dict:
        f = self.frame
        q = np.asarray(f.q, float)
        L = f.L
        N, Mi, Mj = float(q[0]), float(q[1]), float(q[2])
        info = self.info
        out = {"wall": self.name, "element": self.id, "kind": "PM3", "N": N, "Mi": Mi, "Mj": Mj, "V": (Mi + Mj) / L,
               "lw": info.get("lw"), "t": info.get("t"), "fc": info.get("fc"), "fy": info.get("fy"),
               "boundary": info.get("boundary"), "used": dict(info.get("used") or {}), "calibrated": self.calibrated}
        for row, end in zip(f.hinge_results(), ("i", "j")):
            d = row["deformation"]
            out[f"theta_p_{end}"] = row["plastic_deformation"]
            out[f"state_{end}"] = row["state"]
            out[f"perf_{end}"] = row["performance"]
            hg = f.hinges[0 if end == "i" else 1]
            pp, pn = max(hg.max_def - hg.yield_of(1.0), 0.0), max(-hg.min_def - hg.yield_of(-1.0), 0.0)
            out[f"peak_theta_p_{end}"] = max(pp, pn)
            out[f"peak_perf_{end}"] = hg.performance(hg.max_def if pp >= pn else hg.min_def)
            out[f"ratio_{end}"] = row.get("pm_ratio", 1.0)
            out[f"deformation_{end}"] = d
        out["drift"] = self.drift()
        out["peak_drift"] = max(getattr(self, "peak_drift", 0.0), abs(out["drift"]))
        if len(f.hinges) > 2:  # (the shear hinge, 22 Dec 2026)
            hv = f.hinges[2]
            rows = f.hinge_results()
            out["shear_state"] = rows[2]["state"]
            out["shear_slip"] = rows[2]["deformation"]
            out["shear_peak_slip"] = max(hv.max_def, -hv.min_def)
        return out
