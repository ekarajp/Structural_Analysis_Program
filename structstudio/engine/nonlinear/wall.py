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

from ..elements.shell import _G2, DRILLING_FACTOR, ShellFormulation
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
