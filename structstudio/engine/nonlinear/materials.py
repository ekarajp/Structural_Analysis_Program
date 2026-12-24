"""Uniaxial materials for nonlinear analysis.

Every material is a *group*: it holds the state of ``n`` identical material
points (the fibers of a section that share one material, or a single hinge).
Strains, stresses and tangents are numpy arrays of length ``n``, so a fiber
section with hundreds of fibers is evaluated with a handful of vector
operations instead of a Python loop per fiber.

State handling follows OpenSees: ``set_trial`` computes a trial state from
the last *committed* state; ``commit`` accepts it, ``revert`` discards it.

The algorithms of ``Steel01``, ``Steel02``, ``Concrete01``, ``Concrete02``,
``ElasticPP``, ``Hysteretic`` and ``BoucWen`` are re-implemented from the
published material models and checked strain-history by strain-history
against OpenSees 3.8 (``tests/xcheck/test_nonlinear_xcheck.py``):

* Steel01  - bilinear kinematic hardening with optional isotropic hardening
  (Filippou et al.).
* Steel02  - Giuffre-Menegotto-Pinto with isotropic hardening (Filippou,
  Popov & Bertero 1983, EERC 83/19).
* Concrete01 - Kent-Scott-Park envelope, Karsan-Jirsa degraded linear
  unloading/reloading, no tension.
* Concrete02 - Kent-Park envelope with linear tension softening (Mohd Yassin
  1994).
* Hysteretic - tri-linear pinching material with damage (OpenSees).
* BoucWen  - smooth hysteresis with degradation (Haukaas & Der Kiureghian).

Hinge laws used by the frame hinges (``HingeMaterial``) are the CSI-style
backbone A-B-C-D-E with kinematic or Takeda (peak-oriented) hysteresis.
Strain and stress are generic: for a hinge they are rotation and moment.
"""
from __future__ import annotations

import copy as _copy
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


class ElementNonConvergence(RuntimeError):
    """Raised when an element state determination fails (the global solver subdivides the step)."""


class MaterialNonConvergence(ElementNonConvergence):
    """The local (constitutive) iteration of a material point did not converge, so its
    trial state is not a valid solution of the material law.  Raised instead of
    returning that state: the analysis reverts to the committed state and retries with
    another algorithm or a smaller step.  The law, its tolerance and its iteration
    budget are not changed."""

    def __init__(self, material: str, strain: float, committed_strain: float, residual: float,
                 iterations: int, tol: float):
        self.material, self.strain, self.committed_strain = material, strain, committed_strain
        self.residual, self.iterations, self.tol = residual, iterations, tol
        super().__init__(f"{material}: local iteration did not converge (strain {strain:.6g} from committed "
                         f"{committed_strain:.6g}, residual {residual:.3g} > tol {tol:.3g} after {iterations} "
                         "iterations)")

EPS = np.finfo(float).eps


def _arr(x, n):
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        return np.full(n, float(a))
    return a.astype(float).copy()


class UniaxialMaterial:
    """Base class: a group of ``n`` identical material points."""

    type_name = "Uniaxial"
    rate_dependent = False

    def __init__(self, n: int = 1):
        self.n = int(n)
        self.strain = np.zeros(self.n)
        self.stress = np.zeros(self.n)
        self.tangent = np.zeros(self.n)
        self.damping_tangent = np.zeros(self.n)  # d stress / d strain-rate (rate dependent materials)

    # --- parameters -------------------------------------------------------
    def params(self) -> dict:
        raise NotImplementedError

    def clone(self, n: Optional[int] = None) -> "UniaxialMaterial":
        """Fresh (virgin) group with the same parameters."""
        return type(self)(**self.params(), n=self.n if n is None else n)

    @property
    def initial_tangent(self) -> np.ndarray:
        raise NotImplementedError

    # --- state --------------------------------------------------------------
    def set_trial(self, strain, rate=None) -> None:
        raise NotImplementedError

    def commit(self) -> None:
        raise NotImplementedError

    def revert(self) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        fresh = self.clone()
        self.__dict__.update(fresh.__dict__)

    def copy(self) -> "UniaxialMaterial":
        return _copy.deepcopy(self)

    # convenience for scalar use
    def response(self, strain: float, rate: float = 0.0) -> Tuple[float, float]:
        self.set_trial(np.full(self.n, strain), np.full(self.n, rate))
        return float(self.stress[0]), float(self.tangent[0])


# ============================================================================
class Elastic(UniaxialMaterial):
    type_name = "Elastic"

    def __init__(self, E: float, eta: float = 0.0, Eneg: Optional[float] = None, n: int = 1):
        super().__init__(n)
        self.E = float(E)
        self.eta = float(eta)
        self.Eneg = float(E if Eneg is None else Eneg)
        self.rate_dependent = eta != 0.0
        self.tangent[:] = self.E
        self._c = (self.strain.copy(), np.zeros(self.n))

    def params(self):
        return {"E": self.E, "eta": self.eta, "Eneg": self.Eneg}

    @property
    def initial_tangent(self):
        return np.full(self.n, self.E)

    def set_trial(self, strain, rate=None):
        e = _arr(strain, self.n)
        r = np.zeros(self.n) if rate is None else _arr(rate, self.n)
        self.strain = e
        k = np.where(e >= 0.0, self.E, self.Eneg)
        self.stress = k * e + self.eta * r
        self.tangent = k
        self.damping_tangent = np.full(self.n, self.eta)

    def commit(self):
        self._c = (self.strain.copy(), self.stress.copy())

    def revert(self):
        self.strain = self._c[0].copy()
        self.set_trial(self.strain)


# ============================================================================
class ElasticPP(UniaxialMaterial):
    """Elastic-perfectly plastic (OpenSees ElasticPP): E, eps_yp, eps_yn, eps0."""

    type_name = "ElasticPP"

    def __init__(self, E: float, epsyP: float, epsyN: Optional[float] = None, eps0: float = 0.0, n: int = 1):
        super().__init__(n)
        self.E = float(E)
        self.epsyP = float(epsyP)
        self.epsyN = float(-epsyP if epsyN is None else epsyN)
        self.eps0 = float(eps0)
        self.fyp = self.E * self.epsyP
        self.fyn = self.E * self.epsyN
        self.ep = np.zeros(n)  # committed plastic strain
        self.tangent[:] = self.E
        self._cs = np.zeros(n)

    def params(self):
        return {"E": self.E, "epsyP": self.epsyP, "epsyN": self.epsyN, "eps0": self.eps0}

    @property
    def initial_tangent(self):
        return np.full(self.n, self.E)

    def set_trial(self, strain, rate=None):
        e = _arr(strain, self.n)
        self.strain = e
        sig = self.E * (e - self.eps0 - self.ep)
        f = np.where(sig >= 0.0, sig - self.fyp, -sig + self.fyn)
        elastic = f <= -self.E * EPS
        self.stress = np.where(elastic, sig, np.where(sig > 0.0, self.fyp, self.fyn))
        self.tangent = np.where(elastic, self.E, 0.0)

    def commit(self):
        sig = self.E * (self.strain - self.eps0 - self.ep)
        self.ep = np.where(sig > self.fyp, self.ep + (sig - self.fyp) / self.E,
                           np.where(sig < self.fyn, self.ep + (sig - self.fyn) / self.E, self.ep))
        self._cs = self.strain.copy()

    def revert(self):
        self.set_trial(self._cs)


# ============================================================================
class Steel01(UniaxialMaterial):
    """Bilinear steel with kinematic (and optional isotropic) hardening."""

    type_name = "Steel01"

    def __init__(self, Fy: float, E0: float, b: float, a1: float = 0.0, a2: float = 1.0, a3: float = 0.0,
                 a4: float = 1.0, n: int = 1):
        super().__init__(n)
        self.Fy, self.E0, self.b = float(Fy), float(E0), float(b)
        self.a1, self.a2, self.a3, self.a4 = float(a1), float(a2), float(a3), float(a4)
        z = np.zeros(n)
        # committed
        self.CminStrain, self.CmaxStrain = z.copy(), z.copy()
        self.CshiftP, self.CshiftN = np.ones(n), np.ones(n)
        self.Cloading = np.zeros(n, dtype=int)
        self.Cstrain, self.Cstress, self.Ctangent = z.copy(), z.copy(), np.full(n, self.E0)
        self._trial_from_commit()

    def params(self):
        return {"Fy": self.Fy, "E0": self.E0, "b": self.b, "a1": self.a1, "a2": self.a2, "a3": self.a3, "a4": self.a4}

    @property
    def initial_tangent(self):
        return np.full(self.n, self.E0)

    def _trial_from_commit(self):
        self.TminStrain, self.TmaxStrain = self.CminStrain.copy(), self.CmaxStrain.copy()
        self.TshiftP, self.TshiftN = self.CshiftP.copy(), self.CshiftN.copy()
        self.Tloading = self.Cloading.copy()
        self.strain, self.stress, self.tangent = self.Cstrain.copy(), self.Cstress.copy(), self.Ctangent.copy()

    def set_trial(self, strain, rate=None):
        self._trial_from_commit()
        e = _arr(strain, self.n)
        d = e - self.Cstrain
        self.strain = e
        act = np.abs(d) > EPS
        if not act.any():
            return
        fy1b = self.Fy * (1.0 - self.b)
        Esh = self.b * self.E0
        c1 = Esh * e
        c2 = self.TshiftN * fy1b
        c3 = self.TshiftP * fy1b
        c = self.Cstress + self.E0 * d
        s = np.minimum(c1 + c3, c)
        s = np.maximum(c1 - c2, s)
        k = np.where(np.abs(s - c) < EPS, self.E0, Esh)
        self.stress = np.where(act, s, self.stress)
        self.tangent = np.where(act, k, self.tangent)
        # load reversal
        epsy = self.Fy / self.E0
        L = self.Tloading
        init = act & (L == 0)
        L = np.where(init & (d > 0), 1, np.where(init & (d < 0), -1, L))
        to_unload = act & (L == 1) & (d < 0.0)
        tmax = np.where(to_unload & (self.Cstrain > self.TmaxStrain), self.Cstrain, self.TmaxStrain)
        shN = np.where(to_unload, 1.0 + self.a1 * np.power(np.abs(tmax - self.TminStrain) / (2.0 * self.a2 * epsy), 0.8),
                       self.TshiftN)
        L = np.where(to_unload, -1, L)
        to_load = act & (L == -1) & (d > 0.0)
        tmin = np.where(to_load & (self.Cstrain < self.TminStrain), self.Cstrain, self.TminStrain)
        shP = np.where(to_load, 1.0 + self.a3 * np.power(np.abs(tmax - tmin) / (2.0 * self.a4 * epsy), 0.8), self.TshiftP)
        L = np.where(to_load, 1, L)
        self.TmaxStrain, self.TminStrain, self.TshiftN, self.TshiftP, self.Tloading = tmax, tmin, shN, shP, L

    def commit(self):
        self.CminStrain, self.CmaxStrain = self.TminStrain.copy(), self.TmaxStrain.copy()
        self.CshiftP, self.CshiftN = self.TshiftP.copy(), self.TshiftN.copy()
        self.Cloading = self.Tloading.copy()
        self.Cstrain, self.Cstress, self.Ctangent = self.strain.copy(), self.stress.copy(), self.tangent.copy()

    def revert(self):
        self._trial_from_commit()


# ============================================================================
class Steel02(UniaxialMaterial):
    """Giuffre-Menegotto-Pinto steel with isotropic strain hardening."""

    type_name = "Steel02"

    def __init__(self, Fy: float, E0: float, b: float, R0: float = 15.0, cR1: float = 0.925, cR2: float = 0.15,
                 a1: float = 0.0, a2: float = 1.0, a3: float = 0.0, a4: float = 1.0, sigini: float = 0.0, n: int = 1):
        super().__init__(n)
        self.Fy, self.E0, self.b = float(Fy), float(E0), float(b)
        self.R0, self.cR1, self.cR2 = float(R0), float(cR1), float(cR2)
        self.a1, self.a2, self.a3, self.a4 = float(a1), float(a2), float(a3), float(a4)
        self.sigini = float(sigini)
        z = np.zeros(n)
        self.P = dict(epsmin=z.copy(), epsmax=z.copy(), epspl=z.copy(), epss0=z.copy(), sigs0=z.copy(),
                      epsr=z.copy(), sigr=z.copy(), kon=np.zeros(n, dtype=int), eps=z.copy(),
                      sig=z.copy(), e=np.full(n, self.E0))
        if self.sigini:
            self.P["eps"] = np.full(n, self.sigini / self.E0)
            self.P["sig"] = np.full(n, self.sigini)
        self._load_trial()

    def params(self):
        return {"Fy": self.Fy, "E0": self.E0, "b": self.b, "R0": self.R0, "cR1": self.cR1, "cR2": self.cR2,
                "a1": self.a1, "a2": self.a2, "a3": self.a3, "a4": self.a4, "sigini": self.sigini}

    @property
    def initial_tangent(self):
        return np.full(self.n, self.E0)

    def _load_trial(self):
        self.T = {k: v.copy() for k, v in self.P.items()}
        self.strain = self.T["eps"] - self.sigini / self.E0
        self.stress = self.T["sig"].copy()
        self.tangent = self.T["e"].copy()

    def set_trial(self, strain, rate=None):
        P = self.P
        T = {k: v.copy() for k, v in P.items()}
        Esh = self.b * self.E0
        epsy = self.Fy / self.E0
        eps = _arr(strain, self.n) + self.sigini / self.E0
        deps = eps - P["eps"]
        kon = T["kon"]
        first = (kon == 0) | (kon == 3)
        small = first & (np.abs(deps) < 10.0 * EPS)
        start = first & ~small
        neg = start & (deps < 0.0)
        pos = start & (deps >= 0.0)
        T["epsmax"] = np.where(start, epsy, T["epsmax"])
        T["epsmin"] = np.where(start, -epsy, T["epsmin"])
        kon = np.where(neg, 2, np.where(pos, 1, kon))
        T["epss0"] = np.where(neg, -epsy, np.where(pos, epsy, T["epss0"]))
        T["sigs0"] = np.where(neg, -self.Fy, np.where(pos, self.Fy, T["sigs0"]))
        T["epspl"] = np.where(neg, -epsy, np.where(pos, epsy, T["epspl"]))
        # reversal negative -> positive
        r1 = ~small & (kon == 2) & (deps > 0.0)
        if r1.any():
            T["epsr"] = np.where(r1, P["eps"], T["epsr"])
            T["sigr"] = np.where(r1, P["sig"], T["sigr"])
            T["epsmin"] = np.where(r1 & (P["eps"] < T["epsmin"]), P["eps"], T["epsmin"])
            d1 = (T["epsmax"] - T["epsmin"]) / (2.0 * (self.a4 * epsy))
            shft = 1.0 + self.a3 * np.power(np.abs(d1), 0.8)
            e0 = (self.Fy * shft - Esh * epsy * shft - T["sigr"] + self.E0 * T["epsr"]) / (self.E0 - Esh)
            T["epss0"] = np.where(r1, e0, T["epss0"])
            T["sigs0"] = np.where(r1, self.Fy * shft + Esh * (e0 - epsy * shft), T["sigs0"])
            T["epspl"] = np.where(r1, T["epsmax"], T["epspl"])
            kon = np.where(r1, 1, kon)
        r2 = ~small & ~r1 & (kon == 1) & (deps < 0.0)
        if r2.any():
            T["epsr"] = np.where(r2, P["eps"], T["epsr"])
            T["sigr"] = np.where(r2, P["sig"], T["sigr"])
            T["epsmax"] = np.where(r2 & (P["eps"] > T["epsmax"]), P["eps"], T["epsmax"])
            d1 = (T["epsmax"] - T["epsmin"]) / (2.0 * (self.a2 * epsy))
            shft = 1.0 + self.a1 * np.power(np.abs(d1), 0.8)
            e0 = (-self.Fy * shft + Esh * epsy * shft - T["sigr"] + self.E0 * T["epsr"]) / (self.E0 - Esh)
            T["epss0"] = np.where(r2, e0, T["epss0"])
            T["sigs0"] = np.where(r2, -self.Fy * shft + Esh * (e0 + epsy * shft), T["sigs0"])
            T["epspl"] = np.where(r2, T["epsmin"], T["epspl"])
            kon = np.where(r2, 2, kon)
        kon = np.where(small, 3, kon)
        T["kon"] = kon
        xi = np.abs((T["epspl"] - T["epss0"]) / epsy)
        R = self.R0 * (1.0 - (self.cR1 * xi) / (self.cR2 + xi))
        den = T["epss0"] - T["epsr"]
        den = np.where(den == 0.0, EPS, den)
        epsrat = (eps - T["epsr"]) / den
        dum1 = 1.0 + np.power(np.abs(epsrat), R)
        dum2 = np.power(dum1, 1.0 / R)
        sig = self.b * epsrat + (1.0 - self.b) * epsrat / dum2
        sig = sig * (T["sigs0"] - T["sigr"]) + T["sigr"]
        e = self.b + (1.0 - self.b) / (dum1 * dum2)
        e = e * (T["sigs0"] - T["sigr"]) / den
        T["sig"] = np.where(small, P["sig"] if self.sigini == 0 else self.sigini, sig)
        T["sig"] = np.where(small & (P["kon"] == 0), self.sigini, T["sig"])
        T["e"] = np.where(small, self.E0, e)
        T["eps"] = eps
        self.T = T
        self.strain = eps - self.sigini / self.E0
        self.stress = T["sig"]
        self.tangent = T["e"]

    def commit(self):
        self.P = {k: v.copy() for k, v in self.T.items()}

    def revert(self):
        self._load_trial()


class SteelPlateau(UniaxialMaterial):
    """Reinforcing / mild steel with a yield plateau and strain hardening.

    Skeleton (the same in tension and compression): E up to fy; flat at fy up to ``epssh``;
    the power curve of Mander (1984)

        sigma = fu - (fu - fy) ((epssu - eps) / (epssu - epssh))^p

    up to fu at ``epssu`` (p = 2 as in Priestley, Calvi & Kowalsky 2007), then flat at fu.
    The skeleton is followed until the first reversal after yielding.  From that reversal on
    the bar is a Giuffre-Menegotto-Pinto steel (Steel02: Bauschinger effect, no plateau any
    more - as observed in tests) with the secant hardening from (fy, eps_y) to (fu, epssu),
    started from the reversal point.  (A simplification of the cyclic rules of Chang & Mander
    1994 / Dodd & Restrepo 1995: partial unloading on the plateau also ends the plateau.)"""

    type_name = "SteelPlateau"

    def __init__(self, Fy: float, E0: float, fu: float, epssh: float, epssu: float, p: float = 2.0,
                 R0: float = 18.0, cR1: float = 0.925, cR2: float = 0.15, n: int = 1):
        super().__init__(n)
        self.Fy, self.E0, self.fu = abs(float(Fy)), abs(float(E0)), abs(float(fu))
        self.epssh, self.epssu, self.p = abs(float(epssh)), abs(float(epssu)), float(p)
        self.R0, self.cR1, self.cR2 = float(R0), float(cR1), float(cR2)
        ey = self.Fy / self.E0
        if not (ey < self.epssh < self.epssu):
            raise ValueError(f"SteelPlateau: need eps_y ({ey:.4g}) < epssh ({self.epssh:.4g}) < epssu "
                             f"({self.epssu:.4g})")
        if self.fu < self.Fy:
            raise ValueError(f"SteelPlateau: fu ({self.fu:.4g}) below fy ({self.Fy:.4g})")
        if self.p < 1.0:
            raise ValueError(f"SteelPlateau: the exponent p ({self.p:g}) must be at least 1")
        b = (self.fu - self.Fy) / (self.E0 * (self.epssu - ey))
        self.inner = Steel02(self.Fy, self.E0, b, self.R0, self.cR1, self.cR2, n=n)
        z = np.zeros(n)
        self.P = dict(eps=z.copy(), sig=z.copy(), e=np.full(n, self.E0), virgin=np.ones(n, dtype=bool),
                      yielded=np.zeros(n, dtype=bool))
        self._inner_backup = None
        self._load_trial()

    def params(self):
        return {"Fy": self.Fy, "E0": self.E0, "fu": self.fu, "epssh": self.epssh, "epssu": self.epssu,
                "p": self.p, "R0": self.R0, "cR1": self.cR1, "cR2": self.cR2}

    @property
    def initial_tangent(self):
        return np.full(self.n, self.E0)

    def skeleton(self, eps):
        """Stress and tangent on the monotonic curve (tension +, compression mirrored)."""
        e = np.asarray(eps, float)
        x, sg = np.abs(e), np.sign(e)
        ey = self.Fy / self.E0
        L = self.epssu - self.epssh
        r = np.clip((self.epssu - x) / L, 0.0, 1.0)
        hard_s = self.fu - (self.fu - self.Fy) * r ** self.p
        hard_k = self.p * (self.fu - self.Fy) / L * r ** (self.p - 1.0)
        flat = 1.0e-10 * self.E0
        s = np.where(x <= ey, self.E0 * x, np.where(x <= self.epssh, self.Fy,
                                                     np.where(x <= self.epssu, hard_s, self.fu)))
        k = np.where(x <= ey, self.E0, np.where(x <= self.epssh, flat,
                                                np.where(x <= self.epssu, np.maximum(hard_k, flat), flat)))
        return sg * s, k

    def _load_trial(self):
        self.T = {k: v.copy() for k, v in self.P.items()}
        self.strain = self.T["eps"].copy()
        self.stress = self.T["sig"].copy()
        self.tangent = self.T["e"].copy()

    def set_trial(self, strain, rate=None):
        P = self.P
        eps = _arr(strain, self.n)
        deps = eps - P["eps"]
        # the first reversal after yielding: the skeleton ends there, Steel02 takes over
        hand = P["virgin"] & P["yielded"] & (deps * P["eps"] < 0.0) & (np.abs(deps) > 10.0 * EPS)
        if self._inner_backup is not None:  # (a previous trial: start again from the committed state)
            self.inner.P = self._inner_backup
        self._inner_backup = {k: v.copy() for k, v in self.inner.P.items()}
        if hand.any():
            ip = {k: v.copy() for k, v in self.inner.P.items()}
            ey = self.Fy / self.E0
            ten = P["eps"] > 0.0
            ip["eps"] = np.where(hand, P["eps"], ip["eps"])
            ip["sig"] = np.where(hand, P["sig"], ip["sig"])
            ip["kon"] = np.where(hand, np.where(ten, 1, 2), ip["kon"])
            ip["epsmax"] = np.where(hand, np.where(ten, P["eps"], ey), ip["epsmax"])
            ip["epsmin"] = np.where(hand, np.where(ten, -ey, P["eps"]), ip["epsmin"])
            ip["epspl"] = np.where(hand, np.where(ten, P["eps"], P["eps"]), ip["epspl"])
            ip["e"] = np.where(hand, self.E0, ip["e"])
            self.inner.P = ip
        self.inner.set_trial(eps)
        sk, kk = self.skeleton(eps)
        on_sk = P["virgin"] & ~hand
        T = {k: v.copy() for k, v in P.items()}
        T["eps"] = eps
        T["sig"] = np.where(on_sk, sk, self.inner.stress)
        T["e"] = np.where(on_sk, kk, self.inner.tangent)
        T["virgin"] = on_sk
        T["yielded"] = P["yielded"] | (np.abs(eps) > self.Fy / self.E0)
        self.T = T
        self.strain, self.stress, self.tangent = eps.copy(), T["sig"].copy(), T["e"].copy()

    def commit(self):
        self.inner.commit()
        self._inner_backup = None
        self.P = {k: v.copy() for k, v in self.T.items()}

    def revert(self):
        if self._inner_backup is not None:
            self.inner.P = self._inner_backup
            self._inner_backup = None
        self.inner.revert()
        self._load_trial()


# ============================================================================
class Concrete01(UniaxialMaterial):
    """Kent-Scott-Park concrete, degraded linear unloading, no tensile strength.
    fpc, epsc0, fpcu, epscu are compressive (negative) values."""

    type_name = "Concrete01"

    def __init__(self, fpc: float, epsc0: float, fpcu: float, epscu: float, n: int = 1):
        super().__init__(n)
        self.fpc, self.epsc0 = -abs(float(fpc)), -abs(float(epsc0))
        self.fpcu, self.epscu = -abs(float(fpcu)), -abs(float(epscu))
        self.Ec0 = 2.0 * self.fpc / self.epsc0
        z = np.zeros(n)
        self.CminStrain, self.CendStrain = z.copy(), z.copy()
        self.CunloadSlope = np.full(n, self.Ec0)
        self.Cstrain, self.Cstress, self.Ctangent = z.copy(), z.copy(), np.full(n, self.Ec0)
        self._from_commit()

    def params(self):
        return {"fpc": self.fpc, "epsc0": self.epsc0, "fpcu": self.fpcu, "epscu": self.epscu}

    @property
    def initial_tangent(self):
        return np.full(self.n, self.Ec0)

    def _from_commit(self):
        self.TminStrain, self.TendStrain = self.CminStrain.copy(), self.CendStrain.copy()
        self.TunloadSlope = self.CunloadSlope.copy()
        self.strain, self.stress, self.tangent = self.Cstrain.copy(), self.Cstress.copy(), self.Ctangent.copy()

    def _envelope(self, e):
        eta = e / self.epsc0
        s1 = self.fpc * (2 * eta - eta * eta)
        k1 = self.Ec0 * (1.0 - eta)
        kd = (self.fpc - self.fpcu) / (self.epsc0 - self.epscu)
        s2 = self.fpc + kd * (e - self.epsc0)
        s = np.where(e > self.epsc0, s1, np.where(e > self.epscu, s2, self.fpcu))
        k = np.where(e > self.epsc0, k1, np.where(e > self.epscu, kd, 0.0))
        return s, k

    def _unload(self, minS, s):
        t = np.where(minS < self.epscu, self.epscu, minS)
        eta = t / self.epsc0
        ratio = np.where(eta < 2.0, 0.145 * eta * eta + 0.13 * eta, 0.707 * (eta - 2.0) + 0.834)
        endS = ratio * self.epsc0
        temp1 = minS - endS
        temp2 = s / self.Ec0
        c1 = temp1 > -EPS
        c2 = ~c1 & (temp1 <= temp2)
        safe1 = np.where(temp1 == 0.0, -1.0, temp1)
        slope = np.where(c1, self.Ec0, np.where(c2, s / safe1, self.Ec0))
        endS = np.where(c1, endS, np.where(c2, minS - temp1, minS - temp2))
        return endS, slope

    def set_trial(self, strain, rate=None):
        self._from_commit()
        e = _arr(strain, self.n)
        d = e - self.Cstrain
        act = np.abs(d) >= EPS
        if not act.any():
            return
        self.strain = np.where(act, e, self.strain)
        tens = act & (e > 0.0)
        comp = act & ~tens
        temp = self.Cstress + self.CunloadSlope * (e - self.Cstrain)
        A = comp & (e <= self.Cstrain)
        R1 = A & (e <= self.CminStrain)
        R2 = A & ~R1 & (e <= self.CendStrain)
        s_env, k_env = self._envelope(e)
        endN, slopeN = self._unload(e, s_env)
        s = np.where(R1, s_env, np.where(R2, self.CunloadSlope * (e - self.CendStrain), 0.0))
        k = np.where(R1, k_env, np.where(R2, self.CunloadSlope, 0.0))
        self.TminStrain = np.where(R1, e, self.TminStrain)
        self.TendStrain = np.where(R1, endN, self.TendStrain)
        self.TunloadSlope = np.where(R1, slopeN, self.TunloadSlope)
        up = A & (temp > s)
        s = np.where(up, temp, s)
        k = np.where(up, self.TunloadSlope, k)
        B = comp & ~A & (temp <= 0.0)
        s = np.where(B, temp, s)
        k = np.where(B, self.CunloadSlope, k)
        self.stress = np.where(tens, 0.0, np.where(comp, s, self.stress))
        self.tangent = np.where(tens, 0.0, np.where(comp, k, self.tangent))

    def commit(self):
        self.CminStrain, self.CendStrain = self.TminStrain.copy(), self.TendStrain.copy()
        self.CunloadSlope = self.TunloadSlope.copy()
        self.Cstrain, self.Cstress, self.Ctangent = self.strain.copy(), self.stress.copy(), self.tangent.copy()

    def revert(self):
        self._from_commit()


# ============================================================================
class Concrete02(UniaxialMaterial):
    """Concrete with linear tension softening (OpenSees Concrete02).
    fpc, epsc0, fpcu, epscu negative; ft >= 0, Ets > 0; lam = unloading ratio."""

    type_name = "Concrete02"

    def __init__(self, fpc: float, epsc0: float, fpcu: float, epscu: float, lam: float = 0.1, ft: float = 0.0,
                 Ets: float = 0.0, n: int = 1):
        super().__init__(n)
        self.fc, self.epsc0 = -abs(float(fpc)), -abs(float(epsc0))
        self.fcu, self.epscu = -abs(float(fpcu)), -abs(float(epscu))
        self.rat, self.ft = float(lam), float(ft)
        self.Ec0 = 2.0 * self.fc / self.epsc0
        self.Ets = float(Ets) if Ets else 0.1 * self.Ec0
        z = np.zeros(n)
        self.P = dict(ecmin=z.copy(), dept=z.copy(), eps=z.copy(), sig=z.copy(), e=np.full(n, self.Ec0))
        self._load()
        # Mohd Yassin reloading focus point R; inside the compression range the unloading
        # rule becomes discontinuous (stress jumps to zero for small unloading strains)
        self.epsr = (self.fcu - self.rat * self.Ec0 * self.epscu) / (self.Ec0 * (1.0 - self.rat))
        self.warning = None
        if self.epsr < 0.0:
            lam_min = self.fcu / (self.Ec0 * self.epscu)
            self.warning = (f"Concrete02: the unloading focus point lies in compression (eps_r = {self.epsr:.3g}); "
                            f"use lambda >= {lam_min:.3g} for a continuous unloading branch")

    def params(self):
        return {"fpc": self.fc, "epsc0": self.epsc0, "fpcu": self.fcu, "epscu": self.epscu, "lam": self.rat,
                "ft": self.ft, "Ets": self.Ets}

    @property
    def initial_tangent(self):
        return np.full(self.n, self.Ec0)

    def _use_elastic_stiffness(self, ec: float, Ets: float, note: Optional[str] = None):
        """For an envelope that starts with ``ec`` (not 2 fpc / epsc0 as the parabola):
        the elastic stiffness of unloading / reloading and the start of tension."""
        self.Ec0 = ec
        self.Ets = float(Ets) if Ets else 0.1 * ec
        self.P["e"] = np.full(self.n, ec)
        self._load()
        self.epsr = (self.fcu - self.rat * ec * self.epscu) / (ec * (1.0 - self.rat))
        self.warning = note
        if self.epsr < 0.0:
            lam_min = self.fcu / (ec * self.epscu)
            w = (f"{self.type_name}: the unloading focus point lies in compression (eps_r = {self.epsr:.3g}); "
                 f"use lambda >= {lam_min:.3g} for a continuous unloading branch")
            self.warning = w if note is None else note + "; " + w

    def _load(self):
        self.T = {k: v.copy() for k, v in self.P.items()}
        self.strain, self.stress, self.tangent = self.T["eps"].copy(), self.T["sig"].copy(), self.T["e"].copy()

    def _compr(self, e):
        r = e / self.epsc0
        s1 = self.fc * r * (2.0 - r)
        k1 = self.Ec0 * (1.0 - r)
        kd = (self.fcu - self.fc) / (self.epscu - self.epsc0)
        s2 = (self.fcu - self.fc) * (e - self.epsc0) / (self.epscu - self.epsc0) + self.fc
        s = np.where(e >= self.epsc0, s1, np.where(e > self.epscu, s2, self.fcu))
        k = np.where(e >= self.epsc0, k1, np.where(e > self.epscu, kd, 1.0e-10))
        return s, k

    def _tens(self, e):
        Ec0 = self.Ec0
        eps0 = self.ft / Ec0
        epsu = self.ft * (1.0 / self.Ets + 1.0 / Ec0)
        s = np.where(e <= eps0, e * Ec0, np.where(e <= epsu, self.ft - self.Ets * (e - eps0), 0.0))
        k = np.where(e <= eps0, Ec0, np.where(e <= epsu, -self.Ets, 1.0e-10))
        return s, k

    def set_trial(self, strain, rate=None):
        P = self.P
        ec0 = self.Ec0
        eps = _arr(strain, self.n)
        deps = eps - P["eps"]
        same = np.abs(deps) < EPS  # OpenSees: no strain change -> committed state
        ecmin = P["ecmin"].copy()
        dept = P["dept"].copy()
        sig = np.zeros(self.n)
        e = np.zeros(self.n)
        env = eps < ecmin
        s_env, k_env = self._compr(eps)
        sig = np.where(env, s_env, sig)
        e = np.where(env, k_env, e)
        epsr = (self.fcu - self.rat * ec0 * self.epscu) / (ec0 * (1.0 - self.rat))
        sigmr = ec0 * epsr
        sigmm, _ = self._compr(ecmin)
        den = ecmin - epsr
        den = np.where(den == 0.0, -EPS, den)
        er = (sigmm - sigmr) / den
        ept = ecmin - sigmm / er
        ur = ~env & (eps <= ept)
        sigmin = sigmm + er * (eps - ecmin)
        sigmax = er * 0.5 * (eps - ept)
        s = P["sig"] + ec0 * deps
        k = np.full(self.n, ec0)
        lo = s <= sigmin
        s = np.where(lo, sigmin, s)
        k = np.where(lo, er, k)
        hi = s >= sigmax
        s = np.where(hi, sigmax, s)
        k = np.where(hi, 0.5 * er, k)
        sig = np.where(ur, s, sig)
        e = np.where(ur, k, e)
        tz = ~env & ~ur
        epn = ept + dept
        rel = tz & (eps <= epn)
        sicn, _ = self._tens(dept)
        kk = np.where(dept != 0.0, sicn / np.where(dept == 0.0, 1.0, dept), ec0)
        sig = np.where(rel, kk * (eps - ept), sig)
        e = np.where(rel, kk, e)
        te = tz & ~rel
        st, kt = self._tens(eps - ept)
        sig = np.where(te, st, sig)
        e = np.where(te, kt, e)
        dept = np.where(te, eps - ept, dept)
        ecmin = np.where(env, eps, ecmin)
        if same.any():
            sig = np.where(same, P["sig"], sig)
            e = np.where(same, P["e"], e)
            ecmin = np.where(same, P["ecmin"], ecmin)
            dept = np.where(same, P["dept"], dept)
        self.T = dict(ecmin=ecmin, dept=dept, eps=eps, sig=sig, e=e)
        self.strain, self.stress, self.tangent = eps, sig, e

    def commit(self):
        self.P = {k: v.copy() for k, v in self.T.items()}

    def revert(self):
        self._load()


# ============================================================================
class ConcreteMander(Concrete02):
    """Concrete with the Popovics envelope of Mander, Priestley & Park (1988):

        sigma = fpc x r / (r - 1 + x^r),  x = eps / epsc0,  r = Ec / (Ec - fpc / epsc0)

    so the initial stiffness is the modulus of elasticity ``Ec`` (not 2 fpc / epsc0 as the
    parabola of Concrete01 / 02 - half of Ec for a well confined core).  Up to ``epscu``
    (the first hoop fractures); beyond it the stress stays at the envelope value there.
    Unloading / reloading and tension follow Concrete02 (linear tension softening ``Ets``,
    unloading ratio ``lam``) with ``Ec`` as the elastic stiffness.  fpc, epsc0, epscu are
    compressive (negative) values; ``Ec`` is raised to 1.02 fpc / epsc0 when it is not
    above the secant stiffness at the peak (a warning)."""

    type_name = "ConcreteMander"

    def __init__(self, fpc: float, epsc0: float, epscu: float, Ec: float, lam: float = 0.1, ft: float = 0.0,
                 Ets: float = 0.0, n: int = 1):
        fpc_, e0, ecu = -abs(float(fpc)), -abs(float(epsc0)), -abs(float(epscu))
        esec = fpc_ / e0
        ec = abs(float(Ec))
        note = None
        if ec <= 1.02 * esec:
            note = (f"ConcreteMander: Ec = {ec:.4g} is not above the secant stiffness at the peak "
                    f"({esec:.4g}); {1.02 * esec:.4g} is used")
            ec = 1.02 * esec
        self._r = ec / (ec - esec)
        self._esec = esec
        x = ecu / e0
        fcu = fpc_ * x * self._r / (self._r - 1.0 + x ** self._r)
        super().__init__(fpc_, e0, fcu, ecu, lam, ft, Ets if Ets else 0.1 * ec, n)
        # (Concrete02 took 2 fpc / epsc0 as the elastic stiffness: Ec here)
        self._use_elastic_stiffness(ec, Ets, note)

    def params(self):
        return {"fpc": self.fc, "epsc0": self.epsc0, "epscu": self.epscu, "Ec": self.Ec0, "lam": self.rat,
                "ft": self.ft, "Ets": self.Ets}

    def _compr(self, e):
        r = self._r
        x = np.maximum(e / self.epsc0, 0.0)
        xr = x ** r
        den = r - 1.0 + xr
        s1 = self.fc * x * r / den
        k1 = self._esec * r * (r - 1.0) * (1.0 - xr) / (den * den)
        s = np.where(e > self.epscu, s1, self.fcu)
        k = np.where(e > self.epscu, k1, 1.0e-10)
        return s, k


class ConcreteThorenfeldt(Concrete02):
    """Unconfined concrete, Popovics curve with the Thorenfeldt factor (Thorenfeldt, Tomaszewicz
    & Jensen 1987; Collins & Mitchell 1991):

        sigma = fpc x n / (n - 1 + x^(n k)),  x = eps / epsc0,  n = Ec / (Ec - fpc / epsc0)

    k = 1 up to the peak and ``k`` (>= 1, steeper descent of stronger concrete) beyond it, so
    the curve starts with ``Ec``.  Beyond ``epscu`` the stress stays at the envelope value
    there.  Unloading / reloading and tension as Concrete02 (elastic stiffness ``Ec``)."""

    type_name = "ConcreteThorenfeldt"

    def __init__(self, fpc: float, epsc0: float, epscu: float, Ec: float, k: float = 1.0, lam: float = 0.1,
                 ft: float = 0.0, Ets: float = 0.0, n: int = 1):
        fpc_, e0, ecu = -abs(float(fpc)), -abs(float(epsc0)), -abs(float(epscu))
        esec = fpc_ / e0
        ec = abs(float(Ec))
        if ec <= 1.02 * esec:
            raise ValueError(f"ConcreteThorenfeldt: Ec = {ec:.4g} must be above the secant stiffness at the "
                             f"peak, fpc / epsc0 = {esec:.4g}")
        self._r, self._esec, self._k = ec / (ec - esec), esec, max(1.0, float(k))
        x = ecu / e0
        fcu = fpc_ * x * self._r / (self._r - 1.0 + x ** (self._r * (self._k if x > 1.0 else 1.0)))
        super().__init__(fpc_, e0, fcu, ecu, lam, ft, Ets if Ets else 0.1 * ec, n)
        self._use_elastic_stiffness(ec, Ets)

    def params(self):
        return {"fpc": self.fc, "epsc0": self.epsc0, "epscu": self.epscu, "Ec": self.Ec0, "k": self._k,
                "lam": self.rat, "ft": self.ft, "Ets": self.Ets}

    def _compr(self, e):
        r = self._r
        x = np.maximum(e / self.epsc0, 0.0)
        q = np.where(x > 1.0, r * self._k, r)
        xq = x ** q
        den = r - 1.0 + xq
        s1 = self.fc * x * r / den
        k1 = self._esec * r * ((r - 1.0) + xq * (1.0 - q)) / (den * den)
        s = np.where(e > self.epscu, s1, self.fcu)
        k = np.where(e > self.epscu, k1, 1.0e-10)
        return s, k


class ConcreteEPP(Concrete02):
    """Concrete, elastic-perfectly plastic in compression: stiffness fpc / epsc0 up to fpc at
    epsc0, then constant fpc (the hand-calculation block; ``epscu`` is the strain limit kept
    for the section checks - the stress stays fpc beyond it).  Unloading / reloading and
    tension as Concrete02."""

    type_name = "ConcreteEPP"

    def __init__(self, fpc: float, epsc0: float, epscu: float, lam: float = 0.1, ft: float = 0.0,
                 Ets: float = 0.0, n: int = 1):
        fpc_, e0, ecu = -abs(float(fpc)), -abs(float(epsc0)), -abs(float(epscu))
        ec = fpc_ / e0
        super().__init__(fpc_, e0, fpc_, ecu, lam, ft, Ets if Ets else 0.1 * ec, n)
        self._use_elastic_stiffness(ec, Ets)

    def params(self):
        return {"fpc": self.fc, "epsc0": self.epsc0, "epscu": self.epscu, "lam": self.rat, "ft": self.ft,
                "Ets": self.Ets}

    def _compr(self, e):
        el = e > self.epsc0
        return np.where(el, self.Ec0 * e, self.fc), np.where(el, self.Ec0, 1.0e-10)


# ============================================================================
class _ScalarGroup(UniaxialMaterial):
    """Vector wrapper around a scalar state machine (few material points)."""

    def __init__(self, n: int = 1):
        super().__init__(n)
        self._pts = [self._new_point() for _ in range(self.n)]
        self._sync()

    def _new_point(self):
        raise NotImplementedError

    def _sync(self):
        self.strain = np.array([p.Tstrain for p in self._pts])
        self.stress = np.array([p.Tstress for p in self._pts])
        self.tangent = np.array([p.Ttangent for p in self._pts])
        self.damping_tangent = np.array([getattr(p, "Tdamp", 0.0) for p in self._pts])

    def set_trial(self, strain, rate=None):
        e = _arr(strain, self.n)
        r = np.zeros(self.n) if rate is None else _arr(rate, self.n)
        for p, ei, ri in zip(self._pts, e, r):
            p.set_trial(float(ei), float(ri))
        self._sync()

    def commit(self):
        for p in self._pts:
            p.commit()

    def revert(self):
        for p in self._pts:
            p.revert()
        self._sync()


class _HystereticPoint:
    POS_INF, NEG_INF = 1.0e16, -1.0e16

    def __init__(self, m):
        self.m = m
        self.CrotMax = self.CrotMin = 0.0
        self.CrotPu = self.CrotNu = 0.0
        self.CenergyD = 0.0
        self.CloadIndicator = 0
        self.Cstrain = self.Cstress = 0.0
        self.Ctangent = m.E1p
        self.revert()

    def revert(self):
        self.TrotMax, self.TrotMin = self.CrotMax, self.CrotMin
        self.TrotPu, self.TrotNu = self.CrotPu, self.CrotNu
        self.TenergyD, self.TloadIndicator = self.CenergyD, self.CloadIndicator
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent

    def commit(self):
        self.CrotMax, self.CrotMin = self.TrotMax, self.TrotMin
        self.CrotPu, self.CrotNu = self.TrotPu, self.TrotNu
        self.CenergyD, self.CloadIndicator = self.TenergyD, self.TloadIndicator
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent

    def set_trial(self, strain, rate=0.0):
        m = self.m
        self.TrotMax, self.TrotMin = self.CrotMax, self.CrotMin
        self.TenergyD = self.CenergyD
        self.TrotPu, self.TrotNu = self.CrotPu, self.CrotNu
        self.Tstrain = strain
        d = strain - self.Cstrain
        self.TloadIndicator = self.CloadIndicator
        if self.TloadIndicator == 0:
            self.TloadIndicator = 2 if d < 0.0 else 1
        if strain >= self.CrotMax:
            self.TrotMax = strain
            self.Ttangent = m.pos_tangent(strain)
            self.Tstress = m.pos_stress(strain)
            self.TloadIndicator = 1
        elif strain <= self.CrotMin:
            self.TrotMin = strain
            self.Ttangent = m.neg_tangent(strain)
            self.Tstress = m.neg_stress(strain)
            self.TloadIndicator = 2
        else:
            if d < 0.0:
                self._neg_inc(d)
            elif d > 0.0:
                self._pos_inc(d)
            else:
                self.Tstress, self.Ttangent = self.Cstress, self.Ctangent
        self.TenergyD = self.CenergyD + 0.5 * (self.Cstress + self.Tstress) * d

    def _pos_inc(self, d):
        m = self.m
        kn = (self.CrotMin / m.rot1n) ** m.beta
        kn = 1.0 if kn < 1.0 else 1.0 / kn
        kp = (self.CrotMax / m.rot1p) ** m.beta
        kp = 1.0 if kp < 1.0 else 1.0 / kp
        if self.TloadIndicator == 2:
            self.TloadIndicator = 1
            if self.Cstress <= 0.0:
                self.TrotNu = self.Cstrain - self.Cstress / (m.E1n * kn)
                energy = self.CenergyD - 0.5 * self.Cstress / (m.E1n * kn) * self.Cstress
                damfc = 0.0
                if self.CrotMin < m.rot1n:
                    damfc = m.damfc2 * energy / m.energyA
                    damfc += m.damfc1 * (self.CrotMin - m.rot1n) / m.rot1n
                self.TrotMax = self.CrotMax * (1.0 + damfc)
        self.TloadIndicator = 1
        self.TrotMax = max(self.TrotMax, m.rot1p)
        maxmom = m.pos_stress(self.TrotMax)
        rotlim = m.neg_rotlim(self.CrotMin)
        rotrel = max(rotlim, self.TrotNu)
        rotmp2 = self.TrotMax - (1.0 - m.pinchY) * maxmom / (m.E1p * kp)
        rotch = rotrel + (rotmp2 - rotrel) * m.pinchX
        s = self.Tstrain
        if s < self.TrotNu:
            self.Ttangent = m.E1n * kn
            self.Tstress = self.Cstress + self.Ttangent * d
            if self.Tstress >= 0.0:
                self.Tstress = 0.0
                self.Ttangent = m.E1n * 1.0e-9
        elif s < rotch:
            if s <= rotrel:
                self.Tstress = 0.0
                self.Ttangent = m.E1p * 1.0e-9
            else:
                self.Ttangent = maxmom * m.pinchY / (rotch - rotrel)
                t1 = self.Cstress + m.E1p * kp * d
                t2 = (s - rotrel) * self.Ttangent
                if t1 < t2:
                    self.Tstress, self.Ttangent = t1, m.E1p * kp
                else:
                    self.Tstress = t2
        else:
            self.Ttangent = (1.0 - m.pinchY) * maxmom / (self.TrotMax - rotch)
            t1 = self.Cstress + m.E1p * kp * d
            t2 = m.pinchY * maxmom + (s - rotch) * self.Ttangent
            if t1 < t2:
                self.Tstress, self.Ttangent = t1, m.E1p * kp
            else:
                self.Tstress = t2

    def _neg_inc(self, d):
        m = self.m
        kn = (self.CrotMin / m.rot1n) ** m.beta
        kn = 1.0 if kn < 1.0 else 1.0 / kn
        kp = (self.CrotMax / m.rot1p) ** m.beta
        kp = 1.0 if kp < 1.0 else 1.0 / kp
        if self.TloadIndicator == 1:
            self.TloadIndicator = 2
            if self.Cstress >= 0.0:
                self.TrotPu = self.Cstrain - self.Cstress / (m.E1p * kp)
                energy = self.CenergyD - 0.5 * self.Cstress / (m.E1p * kp) * self.Cstress
                damfc = 0.0
                if self.CrotMax > m.rot1p:
                    damfc = m.damfc2 * energy / m.energyA
                    damfc += m.damfc1 * (self.CrotMax - m.rot1p) / m.rot1p
                self.TrotMin = self.CrotMin * (1.0 + damfc)
        self.TloadIndicator = 2
        self.TrotMin = min(self.TrotMin, m.rot1n)
        minmom = m.neg_stress(self.TrotMin)
        rotlim = m.pos_rotlim(self.CrotMax)
        rotrel = min(rotlim, self.TrotPu)
        rotmp2 = self.TrotMin - (1.0 - m.pinchY) * minmom / (m.E1n * kn)
        rotch = rotrel + (rotmp2 - rotrel) * m.pinchX
        s = self.Tstrain
        if s > self.TrotPu:
            self.Ttangent = m.E1p * kp
            self.Tstress = self.Cstress + self.Ttangent * d
            if self.Tstress <= 0.0:
                self.Tstress = 0.0
                self.Ttangent = m.E1p * 1.0e-9
        elif s > rotch:
            if s >= rotrel:
                self.Tstress = 0.0
                self.Ttangent = m.E1n * 1.0e-9
            else:
                self.Ttangent = minmom * m.pinchY / (rotch - rotrel)
                t1 = self.Cstress + m.E1n * kn * d
                t2 = (s - rotrel) * self.Ttangent
                if t1 > t2:
                    self.Tstress, self.Ttangent = t1, m.E1n * kn
                else:
                    self.Tstress = t2
        else:
            self.Ttangent = (1.0 - m.pinchY) * minmom / (self.TrotMin - rotch)
            t1 = self.Cstress + m.E1n * kn * d
            t2 = m.pinchY * minmom + (s - rotch) * self.Ttangent
            if t1 > t2:
                self.Tstress, self.Ttangent = t1, m.E1n * kn
            else:
                self.Tstress = t2


class Hysteretic(_ScalarGroup):
    """OpenSees Hysteretic material: tri-linear envelope (s1p e1p s2p e2p s3p e3p,
    negative values for the negative side), pinching pinchX/pinchY, damage
    damage1 (ductility) / damage2 (energy), unloading degradation beta."""

    type_name = "Hysteretic"

    def __init__(self, s1p, e1p, s2p, e2p, s3p=None, e3p=None, s1n=None, e1n=None, s2n=None, e2n=None, s3n=None,
                 e3n=None, pinchX=1.0, pinchY=1.0, damage1=0.0, damage2=0.0, beta=0.0, n: int = 1):
        if s3p is None:  # two-point envelope -> third point on the extension of segment 2
            s3p, e3p = s2p + (s2p - s1p) / (e2p - e1p) * e2p, 2.0 * e2p
        if s1n is None:
            s1n, e1n, s2n, e2n, s3n, e3n = -s1p, -e1p, -s2p, -e2p, -s3p, -e3p
        elif s3n is None:
            s3n, e3n = s2n + (s2n - s1n) / (e2n - e1n) * e2n, 2.0 * e2n
        self.mom1p, self.rot1p, self.mom2p, self.rot2p, self.mom3p, self.rot3p = map(float, (s1p, e1p, s2p, e2p, s3p, e3p))
        self.mom1n, self.rot1n, self.mom2n, self.rot2n, self.mom3n, self.rot3n = map(float, (s1n, e1n, s2n, e2n, s3n, e3n))
        self.pinchX, self.pinchY = float(pinchX), float(pinchY)
        self.damfc1, self.damfc2, self.beta = float(damage1), float(damage2), float(beta)
        self.E1p = self.mom1p / self.rot1p
        self.E2p = (self.mom2p - self.mom1p) / (self.rot2p - self.rot1p)
        self.E3p = (self.mom3p - self.mom2p) / (self.rot3p - self.rot2p)
        self.E1n = self.mom1n / self.rot1n
        self.E2n = (self.mom2n - self.mom1n) / (self.rot2n - self.rot1n)
        self.E3n = (self.mom3n - self.mom2n) / (self.rot3n - self.rot2n)
        self.energyA = 0.5 * (self.rot1p * self.mom1p + (self.rot2p - self.rot1p) * (self.mom2p + self.mom1p)
                              + (self.rot3p - self.rot2p) * (self.mom3p + self.mom2p) + self.rot1n * self.mom1n
                              + (self.rot2n - self.rot1n) * (self.mom2n + self.mom1n)
                              + (self.rot3n - self.rot2n) * (self.mom3n + self.mom2n))
        super().__init__(n)

    def params(self):
        return dict(s1p=self.mom1p, e1p=self.rot1p, s2p=self.mom2p, e2p=self.rot2p, s3p=self.mom3p, e3p=self.rot3p,
                    s1n=self.mom1n, e1n=self.rot1n, s2n=self.mom2n, e2n=self.rot2n, s3n=self.mom3n, e3n=self.rot3n,
                    pinchX=self.pinchX, pinchY=self.pinchY, damage1=self.damfc1, damage2=self.damfc2, beta=self.beta)

    def _new_point(self):
        return _HystereticPoint(self)

    @property
    def initial_tangent(self):
        return np.full(self.n, self.E1p)

    def pos_stress(self, s):
        if s <= 0.0:
            return 0.0
        if s <= self.rot1p:
            return self.E1p * s
        if s <= self.rot2p:
            return self.mom1p + self.E2p * (s - self.rot1p)
        if s <= self.rot3p or self.E3p > 0.0:
            return self.mom2p + self.E3p * (s - self.rot2p)
        return self.mom3p

    def neg_stress(self, s):
        if s >= 0.0:
            return 0.0
        if s >= self.rot1n:
            return self.E1n * s
        if s >= self.rot2n:
            return self.mom1n + self.E2n * (s - self.rot1n)
        if s >= self.rot3n or self.E3n > 0.0:
            return self.mom2n + self.E3n * (s - self.rot2n)
        return self.mom3n

    def pos_tangent(self, s):
        if s <= 0.0:
            return self.E1p * 1.0e-9
        if s <= self.rot1p:
            return self.E1p
        if s <= self.rot2p:
            return self.E2p
        if s <= self.rot3p or self.E3p > 0.0:
            return self.E3p
        return self.E1p * 1.0e-9

    def neg_tangent(self, s):
        if s >= 0.0:
            return self.E1n * 1.0e-9
        if s >= self.rot1n:
            return self.E1n
        if s >= self.rot2n:
            return self.E2n
        if s >= self.rot3n or self.E3n > 0.0:
            return self.E3n
        return self.E1n * 1.0e-9

    def pos_rotlim(self, s):
        if s < self.rot1p:
            return _HystereticPoint.POS_INF
        if s < self.rot2p and self.E2p < 0.0:
            return self.rot1p - self.mom1p / self.E2p
        if s < self.rot3p and self.E3p < 0.0:
            return self.rot2p - self.mom2p / self.E3p
        return _HystereticPoint.POS_INF

    def neg_rotlim(self, s):
        if s > self.rot1n:
            return _HystereticPoint.NEG_INF
        if s > self.rot2n and self.E2n < 0.0:
            return self.rot1n - self.mom1n / self.E2n
        if s > self.rot3n and self.E3n < 0.0:
            return self.rot2n - self.mom2n / self.E3n
        return _HystereticPoint.NEG_INF


# ============================================================================
class _BoucWenPoint:
    def __init__(self, m):
        self.m = m
        self.Cstrain = self.Cz = self.Ce = 0.0
        self.Cstress = 0.0
        self.Ctangent = m.ko * (m.alpha + (1 - m.alpha) * m.Ao)
        self.revert()

    def revert(self):
        self.Tstrain, self.Tz, self.Te = self.Cstrain, self.Cz, self.Ce
        self.Tstress, self.Ttangent = self.Cstress, self.Ctangent

    def commit(self):
        self.Cstrain, self.Cz, self.Ce = self.Tstrain, self.Tz, self.Te
        self.Cstress, self.Ctangent = self.Tstress, self.Ttangent

    def _terms(self, d, z):
        """Implicit equation f(z) = z - Cz - Phi(z, Te) / eta(Te) * d of the backward Euler
        update, Te = Ce + (1 - alpha) ko d z, and the pieces of its derivatives."""
        m = self.m
        c = (1.0 - m.alpha) * m.ko
        Te = self.Ce + c * d * z
        TA = m.Ao - m.deltaA * Te
        Tnu = 1.0 + m.deltaNu * Te
        Teta = 1.0 + m.deltaEta * Te
        sign = math.copysign(1.0, d * z) if d * z != 0 else 0.0
        Psi = m.gamma + m.beta * sign
        az = abs(z)
        azn = az ** m.nexp
        Phi = TA - azn * Psi * Tnu
        f = z - self.Cz - Phi / Teta * d
        return c, Te, TA, Tnu, Teta, Psi, az, azn, Phi, f

    def set_trial(self, strain, rate=0.0):
        m = self.m
        self.Tstrain = strain
        d = strain - self.Cstrain
        if abs(d) < 1e-300:
            self.Tz, self.Te, self.Tstress, self.Ttangent = self.Cz, self.Ce, self.Cstress, self.Ctangent
            return
        z = 0.01
        z_old, z_new = 0.01, 1.0
        it = 0
        while abs(z_old - z_new) > m.tol and it < m.maxIter:
            c, Te, TA, Tnu, Teta, Psi, az, azn, Phi, f = self._terms(d, z)
            Te_ = c * d
            TA_ = -m.deltaA * Te_
            Tnu_ = m.deltaNu * Te_
            Teta_ = m.deltaEta * Te_
            sz = math.copysign(1.0, z) if z != 0 else 0.0
            pw = az ** (m.nexp - 1.0) if az > 0 else 0.0
            Phi_ = TA_ - m.nexp * pw * sz * Psi * Tnu - azn * Psi * Tnu_
            f_ = 1.0 - (Phi_ * Teta - Phi * Teta_) / (Teta * Teta) * d
            if f_ == 0.0:
                break
            z_new = z - f / f_
            z_old = z
            z = z_new
            it += 1
        c, Te, TA, Tnu, Teta, Psi, az, azn, Phi, f = self._terms(d, z)
        # converged: the Newton correction is below tol (the OpenSees test), or the
        # implicit equation itself is satisfied to tol; anything else is not a valid state
        step_ok = abs(z_old - z_new) <= m.tol
        if not (math.isfinite(z) and math.isfinite(f) and (step_ok or abs(f) <= m.tol)):
            raise MaterialNonConvergence("BoucWen", strain, self.Cstrain, abs(f) if math.isfinite(f) else float("inf"),
                                         it, m.tol)
        self.Tz = z
        self.Tstress = m.alpha * m.ko * strain + c * z
        self.Te = Te
        # consistent tangent: dz/deps of the implicit equation, the energy Te depending on
        # eps (through d) and on z (OpenSees BoucWenMaterial::setTrialStrain, b4 / b5)
        sz = math.copysign(1.0, z) if z != 0 else 0.0
        pw = az ** (m.nexp - 1.0) if az > 0 else 0.0
        b1 = c * z  # dTe/dd
        b2 = c * d  # dTe/dz
        b3 = d / Teta
        b4 = (-b3 * m.deltaA * b1 - b3 * azn * Psi * m.deltaNu * b1
              - Phi / (Teta * Teta) * d * m.deltaEta * b1 + Phi / Teta)
        b5 = (1.0 + b3 * m.deltaA * b2 + b3 * m.nexp * pw * sz * Psi * Tnu + b3 * azn * Psi * m.deltaNu * b2
              + Phi / (Teta * Teta) * d * m.deltaEta * b2)
        dzde = b4 / b5 if b5 != 0 else 0.0
        self.Ttangent = m.alpha * m.ko + c * dzde


class BoucWen(_ScalarGroup):
    """Bouc-Wen smooth hysteresis (OpenSees BoucWen): stress = alpha*ko*eps + (1-alpha)*ko*z,
    dz = (A - |z|^n (gamma + beta sgn(de z)) nu) / eta * de with energy degradation."""

    type_name = "BoucWen"

    def __init__(self, alpha, ko, nexp, gamma, beta, Ao=1.0, deltaA=0.0, deltaNu=0.0, deltaEta=0.0, tol=1e-8,
                 maxIter=20, n: int = 1):
        self.alpha, self.ko, self.nexp = float(alpha), float(ko), float(nexp)
        self.gamma, self.beta, self.Ao = float(gamma), float(beta), float(Ao)
        self.deltaA, self.deltaNu, self.deltaEta = float(deltaA), float(deltaNu), float(deltaEta)
        self.tol, self.maxIter = float(tol), int(maxIter)
        super().__init__(n)

    @classmethod
    def csi_wen(cls, k: float, yield_force: float, ratio: float, exp: float = 2.0, n: int = 1) -> "BoucWen":
        """CSI "Plastic (Wen)" link property (k, yield, post-yield ratio, yield exponent)."""
        g = 0.5 * (k / yield_force) ** exp
        return cls(ratio, k, exp, g, g, 1.0, n=n)

    def params(self):
        return dict(alpha=self.alpha, ko=self.ko, nexp=self.nexp, gamma=self.gamma, beta=self.beta, Ao=self.Ao,
                    deltaA=self.deltaA, deltaNu=self.deltaNu, deltaEta=self.deltaEta, tol=self.tol, maxIter=self.maxIter)

    def _new_point(self):
        return _BoucWenPoint(self)

    @property
    def initial_tangent(self):
        return np.full(self.n, self.ko * (self.alpha + (1 - self.alpha) * self.Ao))


# ============================================================================
class Viscous(UniaxialMaterial):
    """Rate dependent damper: stress = C |rate|^alpha sgn(rate) (OpenSees Viscous)."""

    type_name = "Viscous"
    rate_dependent = True

    def __init__(self, C: float, alpha: float = 1.0, min_rate: float = 1e-11, n: int = 1):
        super().__init__(n)
        self.C, self.alpha, self.min_rate = float(C), float(alpha), float(min_rate)
        self._c = np.zeros(n)

    def params(self):
        return {"C": self.C, "alpha": self.alpha, "min_rate": self.min_rate}

    @property
    def initial_tangent(self):
        return np.zeros(self.n)

    def set_trial(self, strain, rate=None):
        self.strain = _arr(strain, self.n)
        r = np.zeros(self.n) if rate is None else _arr(rate, self.n)
        ar = np.maximum(np.abs(r), self.min_rate)
        self.stress = self.C * np.power(np.abs(r), self.alpha) * np.sign(r)
        self.tangent = np.zeros(self.n)
        self.damping_tangent = self.C * self.alpha * np.power(ar, self.alpha - 1.0)

    def commit(self):
        self._c = self.strain.copy()

    def revert(self):
        self.set_trial(self._c)


# ============================================================================
# CSI-style hinge law: backbone A-B-C-D-E with kinematic or Takeda hysteresis
# ============================================================================
class Backbone:
    """Piecewise linear skeleton through (0,0) on each side.  ``pos``/``neg``:
    lists of (deformation, force) points after A (B, C, D, E ...), deformations
    increasing in magnitude.  ``drop``: after the last point the force drops to
    ``residual`` (CSI "drops load after point E"); otherwise the last segment is
    extrapolated."""

    def __init__(self, pos: Sequence[Tuple[float, float]], neg: Optional[Sequence[Tuple[float, float]]] = None,
                 drop: bool = True, residual: float = 0.0):
        pos = [(float(d), float(f)) for d, f in pos]
        if neg is None:
            neg = [(-d, -f) for d, f in pos]
        neg = [(-abs(float(d)), -abs(float(f))) for d, f in neg]
        self.pd = np.array([0.0] + [p[0] for p in pos])
        self.pf = np.array([0.0] + [p[1] for p in pos])
        self.nd = np.array([0.0] + [p[0] for p in neg])
        self.nf = np.array([0.0] + [p[1] for p in neg])
        if np.any(np.diff(self.pd) <= 0) or np.any(np.diff(self.nd) >= 0):
            raise ValueError("Backbone deformations must increase in magnitude")
        self.drop = drop
        self.residual = residual
        self.k0p = self.pf[1] / self.pd[1]
        self.k0n = self.nf[1] / self.nd[1]

    def _eval(self, d, D, F, sign):
        a = abs(d)
        Da = np.abs(D)
        if a <= Da[-1]:
            i = int(np.searchsorted(Da, a, side="right")) - 1
            i = min(max(i, 0), len(D) - 2)
            k = (F[i + 1] - F[i]) / (D[i + 1] - D[i])
            return F[i] + k * (d - D[i]), k
        if self.drop:
            # CSI: beyond the last point the force drops to the residual
            return sign * self.residual * abs(F[-1]), 1e-9 * abs(F[1] / D[1])
        k = (F[-1] - F[-2]) / (D[-1] - D[-2])
        return F[-1] + k * (d - D[-1]), k

    def force(self, d: float) -> Tuple[float, float]:
        if d >= 0.0:
            return self._eval(d, self.pd, self.pf, 1.0)
        return self._eval(d, self.nd, self.nf, -1.0)

    def pos_points(self):
        return list(zip(self.pd[1:], self.pf[1:]))

    def neg_points(self):
        return list(zip(self.nd[1:], self.nf[1:]))


class _PointEnvelope:
    """Backbone seen by one hinge point.

    ``regularise`` mode (time history, or hinges without vertical drops): the
    regularised backbone.  ``redistribute`` mode (static cases): the backbone
    with *vertical* drops (CSI); a drop whose start has been passed is held at
    the strength before the drop (level 0) until the static solver releases
    it (level 0 -> 1) at a fixed control displacement, as CSI's unloading of
    the structure after a strength loss.  Released drops stay released in
    either mode."""

    def __init__(self, m, pt):
        self.m = m
        self.pt = pt

    # elastic data of the (regularised) backbone; explicit so that copy/deepcopy work
    pd = property(lambda self: self.m.backbone.pd)
    nd = property(lambda self: self.m.backbone.nd)
    pf = property(lambda self: self.m.backbone.pf)
    nf = property(lambda self: self.m.backbone.nf)
    k0p = property(lambda self: self.m.backbone.k0p)
    k0n = property(lambda self: self.m.backbone.k0n)

    def force(self, d):
        m, pt = self.m, self.pt
        if m.vertical is None:
            return m.backbone.force(d)
        released = any(v > 0.0 for v in pt.levels.values())
        if m.drop_mode != "redistribute" and not released:
            return m.backbone.force(d)
        sgn = 1.0 if d >= 0.0 else -1.0
        drops = m.vertical["drops_pos"] if d >= 0.0 else m.vertical["drops_neg"]
        a = abs(d)
        for di, dF, eps in drops:  # inside a vertical sliver: use the branch just after it
            if di <= a < di + eps:
                a = di + eps
        f, k = m.vbackbone.force(sgn * a)
        for i, (di, dF, eps) in enumerate(drops):
            if abs(d) >= di:
                f += sgn * (1.0 - pt.levels.get((sgn, i), 0.0)) * dF
        return f, k


def _frozen_softening(pt, bb, d) -> bool:
    """Event-to-event style "loading" assumption: a hinge that is on a descending
    branch of its backbone at the start of the increment keeps following that
    branch (in either direction) while ``freeze_loading`` is set on its material.
    Used by the static solver to pass the softening bifurcation (continued
    softening vs. elastic unloading) after a strength drop."""
    if not getattr(pt.m, "freeze_loading", False):
        return False
    c = pt.Cstrain
    on_env = (c > 0 and c >= pt.CdMax - 1e-15) or (c < 0 and c <= pt.CdMin + 1e-15)
    if not on_env:
        return False
    f0, k0 = bb.force(c)
    if k0 >= 0.0:
        return False
    pt.Tstress, pt.Ttangent = bb.force(d) if abs(d) > abs(c) and d * c > 0 else (f0 + k0 * (d - c), k0)
    if d > pt.CdMax:
        pt.TdMax = d
    if d < pt.CdMin:
        pt.TdMin = d
    return True


class _TakedaPoint:
    """Peak-oriented (Takeda / Clough) rule on a softening backbone.

    Unloading follows the initial stiffness; once the force changes sign the
    path aims at the maximum previous excursion on the opposite backbone; a
    reversal on the way unloads again with the initial stiffness.  This is
    the "Takeda" hysteresis of the CSI hinge definition in its simplified
    form (Takeda, Sozen & Nielsen 1970; CSI Analysis Reference, hinge
    hysteresis types)."""

    def __init__(self, m):
        self.m = m
        self.levels = {}
        self.bb = _PointEnvelope(m, self)
        bb = m.backbone
        self.CdMax, self.CdMin = bb.pd[1], bb.nd[1]
        self.Cstrain = self.Cstress = 0.0
        self.Ctangent = bb.k0p
        self.revert()

    def revert(self):
        self.TdMax, self.TdMin = self.CdMax, self.CdMin
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent

    def commit(self):
        self.CdMax, self.CdMin = self.TdMax, self.TdMin
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent
        self._dirty = False

    def set_trial(self, d, rate=0.0):
        bb = self.bb
        self.TdMax, self.TdMin = self.CdMax, self.CdMin
        self.Tstrain = d
        dd = d - self.Cstrain
        if dd == 0.0 and not getattr(self, "_dirty", False):
            self.Tstress, self.Ttangent = self.Cstress, self.Ctangent
            return
        if _frozen_softening(self, bb, d):
            return
        if d >= self.CdMax:
            self.TdMax = d
            self.Tstress, self.Ttangent = bb.force(d)
            return
        if d <= self.CdMin:
            self.TdMin = d
            self.Tstress, self.Ttangent = bb.force(d)
            return
        k0 = bb.k0p if self.Cstress > 0.0 or (self.Cstress == 0.0 and dd > 0.0) else bb.k0n  # (of the side the force is on)
        s_el = self.Cstress + k0 * dd
        if dd > 0.0:
            tgt_d = self.CdMax
            tgt_f, _ = bb.force(tgt_d)
            # zero crossing of the elastic path from the committed point
            d0 = self.Cstrain - self.Cstress / k0 if self.Cstress < 0.0 else None
            if self.Cstress < 0.0 and s_el <= 0.0:
                self.Tstress, self.Ttangent = s_el, k0
                return
            if d0 is None:  # already positive: reloading line through the last zero point
                d0 = self.Cstrain - self.Cstress / self._line_slope(self.Cstrain, self.Cstress, tgt_d, tgt_f)
            ks = tgt_f / (tgt_d - d0) if tgt_d > d0 else k0
            s_line = ks * (d - d0)
            if s_el < s_line and self.Cstress >= 0.0:
                self.Tstress, self.Ttangent = s_el, k0
            else:
                self.Tstress, self.Ttangent = s_line, ks
        else:
            tgt_d = self.CdMin
            tgt_f, _ = bb.force(tgt_d)
            if self.Cstress > 0.0 and s_el >= 0.0:
                self.Tstress, self.Ttangent = s_el, k0
                return
            if self.Cstress > 0.0:
                d0 = self.Cstrain - self.Cstress / k0
            else:
                d0 = self.Cstrain - self.Cstress / self._line_slope(self.Cstrain, self.Cstress, tgt_d, tgt_f)
            ks = tgt_f / (tgt_d - d0) if tgt_d < d0 else k0
            s_line = ks * (d - d0)
            if s_el > s_line and self.Cstress <= 0.0:
                self.Tstress, self.Ttangent = s_el, k0
            else:
                self.Tstress, self.Ttangent = s_line, ks

    @staticmethod
    def _line_slope(dc, fc, dt, ft):
        if dt == dc:
            return 1.0e30
        k = (ft - fc) / (dt - dc)
        return k if k != 0.0 else 1.0e30


class _KinematicPoint:
    """CSI "Kinematic" hysteresis on the hardening part of the backbone as an
    Iwan (parallel elasto-plastic springs, Masing) model: unloading and
    reloading segments are the backbone segments with doubled length.  Beyond
    the peak (negative slope) the force is limited by the backbone at the
    largest excursion in that direction (strength memory)."""

    def __init__(self, m):
        self.m = m
        self.levels = {}
        self.bb = _PointEnvelope(m, self)
        self.Cep = np.zeros(len(m.iwan_k))  # plastic deformation of each Iwan spring
        self.Cstrain = self.Cstress = 0.0
        self.Ctangent = float(np.sum(m.iwan_k))
        self.CdMax, self.CdMin = 0.0, 0.0
        self.revert()

    def revert(self):
        self.Tep = self.Cep.copy()
        self.TdMax, self.TdMin = self.CdMax, self.CdMin
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent

    def commit(self):
        self.Cep = self.Tep.copy()
        self.CdMax, self.CdMin = self.TdMax, self.TdMin
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent

    def set_trial(self, d, rate=0.0):
        m = self.m
        self.Tstrain = d
        if _frozen_softening(self, self.bb, d):
            self.Tep = self.Cep.copy()
            return
        k, fy = m.iwan_k, m.iwan_fy
        if getattr(m, "iwan_kn", None) is not None:
            # (23 Dec 2026) paired springs of an unsymmetric curve: k+ / k- by the sign of the elastic part
            kn, dyp, dyn = m.iwan_kn, m.iwan_dp, m.iwan_dn
            u = d - self.Cep
            ke = np.where(u >= 0.0, k, kn)
            up, dn_ = u > dyp, u < -dyn
            fs = np.where(up, fy, np.where(dn_, -kn * dyn, ke * u))
            self.Tep = np.where(up, d - dyp, np.where(dn_, d + dyn, self.Cep))
            s = float(fs.sum())
            kl = m.k_last if d >= 0.0 else m.k_last_n
            kt = float(np.sum(np.where(up | dn_, 0.0, ke))) + kl
            s += kl * d
        else:
            f = k * (d - self.Cep)
            over = np.abs(f) > fy
            fs = np.where(over, np.sign(f) * fy, f)
            self.Tep = np.where(over, d - fs / k, self.Cep)
            s = float(fs.sum())
            kt = float(np.sum(np.where(over, 0.0, k))) + m.k_last
            s += m.k_last * d
        self.TdMax, self.TdMin = max(self.CdMax, d), min(self.CdMin, d)
        bb = self.bb
        # strength limit once the peak has been passed
        if self.TdMax > m.d_peak_p and s > 0:
            cap, kc = bb.force(self.TdMax)
            if s > cap:
                s, kt = cap, (kc if d >= self.CdMax else 1e-9 * bb.k0p)
        if self.TdMin < m.d_peak_n and s < 0:
            cap, kc = bb.force(self.TdMin)
            if s < cap:
                s, kt = cap, (kc if d <= self.CdMin else 1e-9 * bb.k0n)
        self.Tstress, self.Ttangent = s, kt


class HingeMaterial(_ScalarGroup):
    """Deformation (rotation or displacement) - force law of a CSI-style
    plastic hinge: backbone A-B-C-D-E with ``hysteresis`` in {"Kinematic",
    "Takeda", "Elastic"}.  The tangent never drops below ``1e-6`` times the
    elastic stiffness, so a perfectly plastic mechanism keeps a (tiny) stiffness
    for the solvers; the stress is not affected."""

    type_name = "Hinge"
    TANGENT_FLOOR = 1e-6

    def _sync(self):
        super()._sync()
        floor = self.TANGENT_FLOOR * self.backbone.k0p
        small = np.abs(self.tangent) < floor
        if small.any():
            self.tangent = np.where(small, floor, self.tangent)

    def __init__(self, pos, neg=None, hysteresis: str = "Kinematic", drop: bool = True, residual: float = 0.0,
                 vertical: Optional[dict] = None, n: int = 1, hparams: Optional[dict] = None):
        self.pos, self.neg = [tuple(p) for p in pos], (None if neg is None else [tuple(p) for p in neg])
        self.hysteresis = hysteresis
        # (23 Dec 2026) the hysteresis's parameters (CSI): BRB Hardening {h_pos, x2_pos, x4_pos, a_pos, h_neg, ...,
        # d_sf_pos, d_sf_neg - the deformation scale factors in SI}; Concrete {f}
        self.hparams = dict(hparams or {})
        self.drop, self.residual = drop, residual
        self.backbone = Backbone(self.pos, self.neg, drop, residual)
        # vertical drops (CSI): {"pos", "neg": backbone points with vertical slivers,
        # "drops_pos", "drops_neg": [(deformation at the drop, force loss, sliver width)]}
        self.vertical = vertical
        self.vbackbone = Backbone(vertical["pos"], vertical.get("neg"), False, 0.0) if vertical else None
        self.drop_mode = "regularise"
        if hysteresis.lower() in ("kinematic", "brb hardening", "degrading"):
            self._build_iwan()
        super().__init__(n)

    @staticmethod
    def _iwan_side(points):
        """The hardening (non-decreasing force) part of one side's backbone, magnitudes: its points' deformations from 0 to the
        peak, {point: loss of slope there}, the last slope, whether no slope is steeper than the one before.  An Iwan spring of
        stiffness k_i = s_(i-1) - s_i yields at point i; the last slope is a linear spring."""
        d, f = [0.0], [0.0]
        for dd, ff in points:
            if abs(ff) < f[-1]:
                break
            d.append(abs(dd))
            f.append(abs(ff))
        d, f = np.array(d), np.array(f)
        slopes = np.diff(f) / np.diff(d)
        if len(slopes) == 1:  # elastic - perfectly plastic beyond B handled by the cap
            return d, {1: float(slopes[0])}, 0.0, True
        lost = {i: float(slopes[i - 1] - slopes[i]) for i in range(1, len(slopes))}
        tiny = 1e-12 * float(np.max(np.abs(slopes)))
        return d, {i: max(k, 0.0) for i, k in lost.items()}, float(slopes[-1]), all(k >= -tiny for k in lost.values())

    def _build_iwan(self):
        bb = self.backbone
        dp, kp, klp, okp = self._iwan_side(bb.pos_points())
        dn, kn, kln, okn = self._iwan_side(bb.neg_points())
        self.d_peak_p, self.d_peak_n = float(dp[-1]), -float(dn[-1])
        tiny = 1e-12 * max(bb.k0p, bb.k0n)
        self.k_last = self.k_last_n = klp
        # (23 Dec 2026) both sides (CSI: "symmetrical pairs of points will be linked, even if the curve is not
        # symmetrical"): the spring of point i of the positive side is that of point i of the negative one - elastic with
        # k_i+ / k_i- by the sign of its elastic deformation, yielding at d_i+ / -d_i-; reloading the other way, it yields
        # again after d_i+ + d_i- (the loaded segment and its counterpart).  Equal sides: the classic (Masing) model.
        # (24 Dec 2026) sides that harden over different numbers of points too: a point one side does not have is linked to
        # its peak, with no stiffness of its own (before, the positive side served both: the weaker one was too strong)
        self.iwan_kn = None
        self.iwan_paired = True
        one = [i for i in sorted(kp) if kp[i] > tiny]
        k1, d1 = np.array([kp[i] for i in one]), np.array([dp[i] for i in one])
        other = [i for i in sorted(kn) if kn[i] > tiny]
        same = one == other and np.allclose(k1, [kn[i] for i in one], rtol=1e-12, atol=0.0) \
            and np.allclose(d1, [dn[i] for i in one], rtol=1e-12) and abs(klp - kln) <= 1e-12 * max(abs(klp), 1.0)
        if not same and okp and okn:
            both = sorted(set(one) | set(other))
            k1, d1 = np.array([kp.get(i, 0.0) for i in both]), np.array([dp[min(i, len(dp) - 1)] for i in both])
            self.iwan_kn = np.array([kn.get(i, 0.0) for i in both])
            self.iwan_dn = np.array([dn[min(i, len(dn) - 1)] for i in both])
            self.k_last_n = kln
        elif not same:  # (a side that stiffens: no such springs - the positive side's serve both, the builder warns)
            self.iwan_paired = False
        self.iwan_k, self.iwan_dp, self.iwan_fy = k1, d1, k1 * d1

    def params(self):
        return dict(pos=self.pos, neg=self.neg, hysteresis=self.hysteresis, drop=self.drop, residual=self.residual,
                    vertical=self.vertical, hparams=self.hparams)

    # ---- vertical drops (static cases) ------------------------------------
    # (24 Dec 2026) how far a point has been is kept here, not taken from the hysteresis rules: some start their largest
    # deformation at the yield point (a drop at yield was let go before the hinge had come to it), some keep none (a drop within
    # a step was not found)
    @staticmethod
    def _been(pt, sgn, trial=False):
        far = getattr(pt, "far", (0.0, 0.0))[0 if sgn > 0 else 1]
        return max(far, sgn * pt.Tstrain) if trial else far

    def commit(self):
        super().commit()
        for pt in self._pts:
            pt.far = (max(self._been(pt, 1.0), pt.Cstrain), max(self._been(pt, -1.0), -pt.Cstrain))

    def _drops(self):
        """(point, side, key, deformation) of every drop not released in full (static cases)."""
        if self.vertical is not None and self.drop_mode == "redistribute":
            for pt in self._pts:
                for sgn, side in ((1.0, "drops_pos"), (-1.0, "drops_neg")):
                    for i, d in enumerate(self.vertical[side]):
                        if pt.levels.get((sgn, i), 0.0) < 1.0:
                            yield pt, sgn, (sgn, i), d[0]

    def pending_drops(self):
        """Drops passed by the committed state and not fully released: [(point, key, level)]."""
        return [(pt, key, pt.levels.get(key, 0.0)) for pt, sgn, key, di in self._drops() if self._been(pt, sgn) >= di]

    def set_level(self, pt, key, level):
        pt.levels[key] = float(level)
        pt._dirty = True

    def drop_shares(self):
        """[(committed, trial, passed)] of the drops not passed yet: the deformation as a share of the drop's."""
        return [(sgn * pt.Cstrain / di, sgn * pt.Tstrain / di, self._been(pt, sgn, True) >= di)
                for pt, sgn, _key, di in self._drops() if self._been(pt, sgn) < di]

    @property
    def dropping(self) -> bool:
        """(23 Dec 2026) The trial state passes a drop the committed one had not come to (static cases, vertical drops)."""
        return any(self._been(pt, sgn) < di <= self._been(pt, sgn, True) for pt, sgn, _key, di in self._drops())

    # ---- first yield --------------------------------------------------------
    def yield_shares(self):
        """[(committed, trial, passed)] of each point and side that has not yielded: the deformation as a share of the yield
        point's."""
        out = []
        for pt in self._pts:
            for sgn, dy in ((1.0, self.backbone.pd[1]), (-1.0, -self.backbone.nd[1])):
                if dy > 0.0 and self._been(pt, sgn) <= dy:
                    out.append((sgn * pt.Cstrain / dy, sgn * pt.Tstrain / dy, sgn * pt.Tstrain > dy))
        return out

    @property
    def yielded(self) -> bool:
        """The committed state is past the yield point, or was."""
        return any(self._been(pt, 1.0) > self.backbone.pd[1] or self._been(pt, -1.0) > -self.backbone.nd[1] for pt in self._pts)

    @property
    def breaking(self) -> bool:
        """The trial state loses its strength for good at this step's end (force controlled, time histories)."""
        return any(getattr(p, "Tbreak", False) and p.Cc > 0.0 for p in getattr(self, "_pts", ()))

    def _new_point(self):
        h = self.hysteresis.lower()
        if h == "kinematic":
            return _KinematicPoint(self)
        if h == "takeda":
            return _TakedaPoint(self)
        if h == "elastic":
            return _ElasticNLPoint(self)
        if h == "fuse":
            return _FusePoint(self)
        if h == "isotropic":
            return _IsotropicPoint(self)
        if h == "brb hardening":
            return _BRBHardeningPoint(self)
        if h == "concrete":
            return _ConcretePoint(self)
        if h == "pivot":
            return _PivotPoint(self)
        if h == "degrading":
            return _DegradingPoint(self)
        raise ValueError(f"Unknown hinge hysteresis {self.hysteresis!r}")

    @property
    def initial_tangent(self):
        return np.full(self.n, self.backbone.k0p)


class _FusePoint:
    """(23 Dec 2026) A force-controlled hinge that loses its force: elastic up to the strength of the side loaded; what
    is lost is lost both ways (a broken member does not hold again on reversal).  Static cases (vertical drops): held at
    the strength until the solver releases it in stages; time histories: at the strength to the end of the step that reaches
    it, then nothing (a loss within the step has no state of balance when the structure unloads the hinge by it); with a
    limiting negative stiffness (no vertical drops) down that slope - the share of the strength left is of both sides."""

    def __init__(self, m):
        self.m = m
        self.levels = {}
        bb = m.backbone
        self.sides = {1.0: (bb.k0p, abs(bb.pf[1]), abs(bb.pd[2] - bb.pd[1])),
                      -1.0: (bb.k0n, abs(bb.nf[1]), abs(bb.nd[2] - bb.nd[1]))}  # (stiffness, strength, width of the fall)
        self.Cc, self.Cp = 1.0, 0.0  # (share of the strength left, deformation at no force)
        self.CdMax = self.CdMin = self.Cstrain = self.Cstress = 0.0
        self.Ctangent = bb.k0p
        self.revert()

    def revert(self):
        self.Tc, self.Tp, self.Tbreak = self.Cc, self.Cp, False
        self.TdMax, self.TdMin = self.CdMax, self.CdMin
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent

    def commit(self):
        if self.Tbreak:
            self.Tc = 0.0
        self.Cc, self.Cp = self.Tc, self.Tp
        self.CdMax, self.CdMin = self.TdMax, self.TdMin
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent
        if self.Cc <= 0.0 and self.m.vertical is not None:  # (nothing left for a static case to release)
            for sgn, key in ((1.0, "drops_pos"), (-1.0, "drops_neg")):
                self.levels.update({(sgn, i): 1.0 for i in range(len(self.m.vertical[key]))})

    def set_trial(self, d, rate=0.0):
        m = self.m
        self.Tstrain, self.Tc, self.Tp, self.Tbreak = d, self.Cc, self.Cp, False
        self.TdMax, self.TdMin = max(self.CdMax, d), min(self.CdMin, d)
        sgn = 1.0 if d >= self.Cp else -1.0
        k, top, width = self.sides[sgn]
        hold = m.vertical is not None and m.drop_mode == "redistribute"
        left = min(self.Cc, 1.0 - max(self.levels.values(), default=0.0))
        a, cap = abs(d - self.Cp), left * top
        F, kt = k * a, k
        if left <= 0.0 or F > cap:
            kt = 1e-6 * k
            if m.vertical is not None or left <= 0.0:
                F = cap
                self.Tc, self.Tbreak = left, not hold
            else:
                F = max(cap - top / width * (a - cap / k), 0.0)
                kt = -top / width if F > 0.0 else kt
                self.Tc = F / top
            self.Tp = d - sgn * F / k
        self.Tstress, self.Ttangent = sgn * F, kt


class _ElasticNLPoint:
    """Nonlinear elastic: loads and unloads along the backbone (no energy dissipation)."""

    def __init__(self, m):
        self.m = m
        self.levels = {}
        self.bb = _PointEnvelope(m, self)
        self.Cstrain = self.Cstress = 0.0
        self.Ctangent = m.backbone.k0p
        self.revert()

    def revert(self):
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent

    def commit(self):
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent

    def set_trial(self, d, rate=0.0):
        self.Tstrain = d
        self.Tstress, self.Ttangent = self.bb.force(d)

    @property
    def CdMax(self):
        return max(self.Cstrain, 0.0)

    @property
    def CdMin(self):
        return min(self.Cstrain, 0.0)


def _elastic_step(x, f, d, bb):
    """(force, slope) at ``d`` along the elastic lines from (x, f): the positive side's slope while the force is positive, the
    negative one's while it is negative."""
    k = bb.k0p if f > 0.0 or (f == 0.0 and d > x) else bb.k0n
    s = f + k * (d - x)
    if f * s < 0.0:
        k2 = bb.k0n if f > 0.0 else bb.k0p
        return k2 * (d - (x - f / k)), k2
    return s, k


class _IsotropicPoint:
    """CSI "Isotropic" (CSI Analysis Reference Manual, Hysteresis Models): plastic deformation in one direction
    pushes the other direction's curve away so both strengths grow together; the backbone itself does not
    grow.  Unloading and reverse loading are parallel to the elastic line until the force reaches the
    backbone's force at the same amount of deformation in the reverse direction (matching pairs of points
    linked), then horizontal to the backbone.  Read here: with D the largest deformation reached in either
    direction, the force stays between bb(-D) and bb(+D), and beyond +/-D it is the backbone."""

    def __init__(self, m):
        self.m = m
        self.levels = {}
        self.bb = _PointEnvelope(m, self)
        bb = m.backbone
        self.CdMax, self.CdMin = bb.pd[1], bb.nd[1]
        self.Cstrain = self.Cstress = 0.0
        self.Ctangent = bb.k0p
        self.revert()

    def revert(self):
        self.TdMax, self.TdMin = self.CdMax, self.CdMin
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent

    def commit(self):
        self.CdMax, self.CdMin = self.TdMax, self.TdMin
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent

    def set_trial(self, d, rate=0.0):
        bb = self.bb
        self.Tstrain = d
        self.TdMax, self.TdMin = self.CdMax, self.CdMin
        if _frozen_softening(self, bb, d):
            return
        D = max(self.CdMax, -self.CdMin)
        # (24 Dec 2026: of the side the force is on, and on through no force at the other side's - with unlike elastic slopes a
        # cycle below yield did not come back to no force)
        s, kt = _elastic_step(self.Cstrain, self.Cstress, d, bb)
        if d >= D:
            up, kup = bb.force(d)
            self.TdMax = d
        else:
            up, kup = bb.force(D)[0], 0.0
        if d <= -D:
            lo, klo = bb.force(d)
            self.TdMin = d
        else:
            lo, klo = bb.force(-D)[0], 0.0
        if s >= up:
            s, kt = up, kup
        elif s <= lo:
            s, kt = lo, klo
        self.Tstress, self.Ttangent = s, kt


class _BRBHardeningPoint(_KinematicPoint):
    """CSI "BRB Hardening": the kinematic model whose action values in one direction are scaled by a hardening
    factor from the plastic deformation in the other direction (positive deformation hardens the negative
    strength and vice versa).  The factor of a side is set when the force changes to it and holds until it leaves it (CSI: on
    load reversal; none during monotonic loading - 24 Dec 2026, it grew with the accumulated deformation, a > 0, while the
    force stayed on one side).  For each side: h_max by linear interpolation from 1 (no plastic deformation)
    to h at x2 times the deformation scale factor (then h), h_acc likewise against the accumulated plastic
    deformation with x4, and h_side = a h_acc + (1 - a) h_max.  Read here: the plastic deformation is the
    deformation less force / elastic stiffness; the interpolation from 1 at zero is linear."""

    def __init__(self, m):
        hp = m.hparams
        for side in ("pos", "neg"):
            if hp.get(f"h_{side}", 1.0) < 1.0 or hp.get(f"x2_{side}", 1.0) <= 0 or hp.get(f"x4_{side}", 1.0) <= 0 \
                    or not 0.0 <= hp.get(f"a_{side}", 0.0) <= 1.0:
                raise ValueError("BRB Hardening: h >= 1, x2 > 0, x4 > 0, 0 <= a <= 1")
        self.CpMax = self.CpMin = self.Cacc = 0.0
        self.Cplast, self.Cfac = 0.0, 1.0
        super().__init__(m)

    def revert(self):
        super().revert()
        self.TpMax, self.TpMin, self.Tacc, self.Tplast, self.Tfac = self.CpMax, self.CpMin, self.Cacc, self.Cplast, self.Cfac

    def commit(self):
        super().commit()
        self.CpMax, self.CpMin, self.Cacc, self.Cplast, self.Cfac = self.TpMax, self.TpMin, self.Tacc, self.Tplast, self.Tfac

    def _h(self, side, pmax, acc):
        hp = self.m.hparams
        h = float(hp.get(f"h_{side}", 1.0))
        sf = float(hp.get(f"d_sf_{side}", 1.0)) or 1.0
        d2, d4 = float(hp.get(f"x2_{side}", 1.0)) * sf, float(hp.get(f"x4_{side}", 1.0)) * sf
        a = float(hp.get(f"a_{side}", 0.0))
        hmax = 1.0 + (h - 1.0) * min(pmax / d2, 1.0)
        hacc = 1.0 + (h - 1.0) * min(acc / d4, 1.0)
        return a * hacc + (1.0 - a) * hmax

    def set_trial(self, d, rate=0.0):
        super().set_trial(d, rate)
        s, kt = self.Tstress, self.Ttangent
        k0 = self.m.backbone.k0p if s >= 0.0 else self.m.backbone.k0n
        # the plastic deformation of the unscaled kinematic state
        pl = d - s / k0
        self.Tplast = pl
        self.Tacc = self.Cacc + abs(pl - self.Cplast)
        self.TpMax, self.TpMin = max(self.CpMax, pl), min(self.CpMin, pl)
        c = self.Cstress  # (scaled; its sign is that of the unscaled one)
        if s * c > 0.0:
            f = self.Cfac
        elif s == 0.0:
            f = 1.0
        else:  # the force changes side: the plastic deformations at no force on the way (there the whole deformation)
            x = self._no_force(d, s) if c != 0.0 else self.Cplast
            acc = self.Cacc + abs(x - self.Cplast)
            f = self._h("neg", -min(self.CpMin, x), acc) if s > 0.0 else self._h("pos", max(self.CpMax, x), acc)
        self.Tfac = f
        self.Tstress, self.Ttangent = s * f, kt * f

    def _no_force(self, d, s):
        """The deformation between the committed one and ``d`` (unscaled force ``s``) at which the kinematic force is zero."""
        keep = self.Tep, self.Tstrain, self.Tstress, self.Ttangent, self.TdMax, self.TdMin
        a, b = self.Cstrain, d
        for _ in range(100):
            x = 0.5 * (a + b)
            if x == a or x == b:
                break
            _KinematicPoint.set_trial(self, x)
            if self.Tstress * s > 0.0:
                b = x
            else:
                a = x
        self.Tep, self.Tstrain, self.Tstress, self.Ttangent, self.TdMax, self.TdMin = keep
        return b


class _PivotPoint:
    """Pivot hysteresis (Dowell, Seible & Wilson 1998, ACI Structural Journal 95(5) 607-617, read from the
    paper; CSI Analysis Reference Manual: parameters a1, a2, b1, b2, eta).

    Quadrants (paper Fig. 3) by the horizontal axis and the elastic loading lines K1 (positive) / K2
    (negative): Q1 F >= 0 right of K1, Q4 F >= 0 left of it, Q3 F < 0 left of K2, Q2 F < 0 right of it.
    Pivot points (Fig. 4): P1 on the extension of K1 at -a1 Fy1, P2 on K2 at -a1 Fy1, P3 on the extension of
    K2 at +a2 Fy2, P4 on K1 at +a2 Fy2; pinching points PP4 on K1 at b1* Fy1, PP2 on K2 at -b2* Fy2 with
    b_i* = b_i (d_imax <= d_ti) or F_imax / F_ti b_i (beyond the strength degradation deformation d_ti, here
    the peak of the backbone, its force F_ti; 24 Dec 2026: F_yi was read for F_ti, p. 610).  Rules (condensed): in Q1 and Q3 loading and unloading along the line through
    P1 / P3; in Q2 and Q4 loading toward PP2 / PP4, unloading along the line through P2 / P4.  The modified
    strength envelope (upper bound in Q1, lower bound in Q3) is the line PP4-S1 (PP2-S2) up to the largest
    previous excursion S1 (S2), then the backbone.  Modified model (Fig. 6): after a new largest excursion
    the unloading line S1-P1 continues to P1* at (1 + eta) times P1's force; the line from the origin
    through P1* is the new elastic line K1*, with P4* on it at P4's force and PP4* where it meets PP4-S1
    (likewise P3*, K2*, P2*, PP2*); eta = 0 is the original model."""

    def __init__(self, m):
        hp = m.hparams
        self.a1, self.a2 = float(hp.get("a1", 10.0)), float(hp.get("a2", 10.0))
        self.b1, self.b2 = float(hp.get("b1", 0.5)), float(hp.get("b2", 0.5))
        self.eta = float(hp.get("eta", 0.0))
        if self.a1 <= 0 or self.a2 <= 0 or not 0.0 < self.b1 <= 1.0 or not 0.0 < self.b2 <= 1.0 or self.eta < 0:
            raise ValueError("Pivot: a1, a2 > 0; 0 < b1, b2 <= 1; eta >= 0")
        self.m = m
        self.levels = {}
        self.bb = _PointEnvelope(m, self)
        bb = m.backbone
        self.K1, self.K2 = float(bb.k0p), float(bb.k0n)
        self.Fy1, self.Fy2 = float(bb.pf[1]), float(-bb.nf[1])
        ip, inn = int(np.argmax(bb.pf)), int(np.argmax(-bb.nf))
        self.df1, self.df2 = float(bb.pd[ip]), float(-bb.nd[inn])
        self.Ft1, self.Ft2 = float(bb.pf[ip]), float(-bb.nf[inn])
        self.CdMax, self.CdMin = float(bb.pd[1]), float(bb.nd[1])
        self.Cstrain = self.Cstress = 0.0
        self.Ctangent = self.K1
        self.revert()

    def revert(self):
        self.TdMax, self.TdMin = self.CdMax, self.CdMin
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent

    def commit(self):
        self.CdMax, self.CdMin = self.TdMax, self.TdMin
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent
        self._dirty = False

    # ---- geometry from the committed extremes
    def _geom(self):
        bb = self.bb
        K1, K2, Fy1, Fy2 = self.K1, self.K2, self.Fy1, self.Fy2
        x1, x2 = self.CdMax, self.CdMin
        f1 = bb.force(x1)[0]
        f2 = bb.force(x2)[0]
        S1, S2 = (x1, f1), (x2, f2)
        P1 = (-self.a1 * Fy1 / K1, -self.a1 * Fy1)
        P3 = (self.a2 * Fy2 / K2, self.a2 * Fy2)
        k1s, k2s = K1, K2
        yielded1, yielded2 = x1 > float(bb.pd[1]) * (1 + 1e-12), x2 < float(bb.nd[1]) * (1 + 1e-12)
        if yielded1 and self.eta > 0:
            t = (f1 + (1 + self.eta) * self.a1 * Fy1) / (f1 + self.a1 * Fy1)
            xs = x1 + t * (P1[0] - x1)
            if xs < 0:
                k1s = -(1 + self.eta) * self.a1 * Fy1 / xs
                P1 = (xs, -(1 + self.eta) * self.a1 * Fy1)
        if yielded2 and self.eta > 0:
            t = (-f2 + (1 + self.eta) * self.a2 * Fy2) / (-f2 + self.a2 * Fy2)
            xs = x2 + t * (P3[0] - x2)
            if xs > 0:
                k2s = (1 + self.eta) * self.a2 * Fy2 / xs
                P3 = (xs, (1 + self.eta) * self.a2 * Fy2)
        b1 = self.b1 if x1 <= self.df1 else self.b1 * abs(f1) / self.Ft1
        b2 = self.b2 if -x2 <= self.df2 else self.b2 * abs(f2) / self.Ft2
        PP4 = (b1 * Fy1 / K1, b1 * Fy1)
        PP2 = (-b2 * Fy2 / K2, -b2 * Fy2)
        PP4 = self._meet(PP4, S1, k1s) if yielded1 else PP4
        PP2 = self._meet(PP2, S2, k2s) if yielded2 else PP2
        P2 = (-self.a1 * Fy1 / k2s, -self.a1 * Fy1)
        P4 = (self.a2 * Fy2 / k1s, self.a2 * Fy2)
        return dict(K1=k1s, K2=k2s, P1=P1, P2=P2, P3=P3, P4=P4, PP2=PP2, PP4=PP4, S1=S1, S2=S2)

    @staticmethod
    def _meet(a, b, k):
        """Where the line a-b meets F = k d (a when parallel)."""
        dx, df = b[0] - a[0], b[1] - a[1]
        den = df - k * dx
        if abs(den) < 1e-300:
            return a
        t = (k * a[0] - a[1]) / den
        return (a[0] + t * dx, a[1] + t * df)

    @staticmethod
    def _go(x, f, d, K1, K2, P1, P2, P3, PP4, bound):
        """(force, slope) at ``d`` > ``x`` from the state (x, f): the paper's rules for +dd one after the other - in Q3 unloading
        toward P3 (5) or in Q2 away from P2 (3) to no force, in Q4 loading toward PP4 (8), in Q1 away from P1 (2) up to the modified
        strength envelope."""
        if f < 0.0:
            q = P3 if x <= f / K2 else P2
            k = (q[1] - f) / (q[0] - x) if q[0] != x else K2
            x0 = x - f / k
            if d <= x0:
                return f + k * (d - x), k
            x, f = x0, 0.0
        if f < PP4[1] and x < f / K1 - 1e-14 * abs(PP4[0]):  # (Q4, short of the pinching point)
            k = (PP4[1] - f) / (PP4[0] - x)
            if d <= PP4[0]:
                return f + k * (d - x), k
            x, f = PP4
        k = (f - P1[1]) / (x - P1[0]) if x != P1[0] else K1
        line, (top, kt) = f + k * (d - x), bound(d)
        return (line, k) if line < top else (top, kt)

    def _bound(self, x, g, side):
        """Modified strength envelope: side 1 upper bound (Q1), side 3 lower bound (Q3)."""
        bb = self.bb
        if side == 1:
            if x >= g["S1"][0]:
                return bb.force(x)
            a, b = g["PP4"], g["S1"]
        else:
            if x <= g["S2"][0]:
                return bb.force(x)
            a, b = g["PP2"], g["S2"]
        if b[0] == a[0]:
            return bb.force(x)
        k = (b[1] - a[1]) / (b[0] - a[0])
        return a[1] + k * (x - a[0]), k

    def set_trial(self, d, rate=0.0):
        bb = self.bb
        self.TdMax, self.TdMin = self.CdMax, self.CdMin
        self.Tstrain = d
        if d == self.Cstrain and not getattr(self, "_dirty", False):
            self.Tstress, self.Ttangent = self.Cstress, self.Ctangent
            return
        if _frozen_softening(self, bb, d):
            return
        g = self._geom()
        if d > self.Cstrain:
            f, kt = self._go(self.Cstrain, self.Cstress, d, g["K1"], g["K2"], g["P1"], g["P2"], g["P3"], g["PP4"],
                             lambda x: self._bound(x, g, 1))
        else:  # (the other way: the same rules of the picture turned about the origin)
            def m(p):
                return -p[0], -p[1]

            def low(x):
                fb, kb = self._bound(-x, g, 3)
                return -fb, kb
            f, kt = self._go(-self.Cstrain, -self.Cstress, -d, g["K2"], g["K1"], m(g["P3"]), m(g["P4"]), m(g["P1"]), m(g["PP2"]), low)
            f = -f
        if d > self.CdMax:
            self.TdMax = d
        if d < self.CdMin:
            self.TdMin = d
        self.Tstress, self.Ttangent = f, kt


class _DegradingPoint:
    """CSI "Degrading" (CSI Analysis Reference Manual, Hysteresis Models): the kinematic loop squeezed toward the
    diagonal joining the points of largest positive and negative deformation, so that a cycle dissipates f
    times the kinematic loop's energy; the squeeze parallel to the elastic unloading line (elastic
    degradation) and parallel to the deformation axis (stiffness degradation) apportioned by s.

    Read here (CSI gives no formulas): the squeezes are affine maps fixing the diagonal - factor f^s
    parallel to the deformation axis, then f^(1-s) parallel to the elastic line - so the loop's area is
    exactly f times the kinematic one for any s; the kinematic (paired Iwan) state runs underneath and the
    deformation the hinge sees is the mapped one.  f per side by linear interpolation of (0, f0), (d1, f1),
    (d2, f2) against d_side = a d_acc + (1 - a) d_max (plastic deformations: deformation less force / elastic
    slope; d1, d2 = x1, x2 times the side's deformation scale factor), then f = w f_max + (1 - w) f_min.
    The diagonal's ends: the largest deformation of each side or, if larger, the counterpart of the other side's, where the
    kinematic curve is back on the backbone (CSI: the curve joins the backbone of the opposite side usually at the largest
    previous deformation in that direction or the opposite one).  24 Dec 2026: a side not loaded yet ended at the origin,
    where the force jumped from the squeezed curve to the kinematic one.
    The loop is re-evaluated whenever the point is at its largest positive or negative deformation (on the
    diagonal, where any squeeze leaves it in place): never during monotonic loading, and at every peak of a
    cycle of constant amplitude (so a > 0 acts)."""

    def __init__(self, m):
        hp = m.hparams
        self.p = {}
        for side in ("pos", "neg"):
            v = {k: float(hp.get(f"{k}_{side}", dflt)) for k, dflt in
                 (("f0", 1.0), ("f1", 1.0), ("f2", 1.0), ("x1", 1.0), ("x2", 2.0), ("a", 0.0))}
            if not (1.0 >= v["f0"] >= v["f1"] >= v["f2"] > 0.0) or not (0.0 < v["x1"] < v["x2"]) \
                    or not 0.0 <= v["a"] <= 1.0:
                raise ValueError("Degrading: 1 >= f0 >= f1 >= f2 > 0, 0 < x1 < x2, 0 <= a <= 1")
            sf = float(hp.get(f"d_sf_{side}", 1.0)) or 1.0
            v["d1"], v["d2"] = v["x1"] * sf, v["x2"] * sf
            self.p[side] = v
        self.s, self.w = float(hp.get("s", 0.0)), float(hp.get("w", 0.0))
        if not 0.0 <= self.s <= 1.0 or not 0.0 <= self.w <= 1.0:
            raise ValueError("Degrading: 0 <= s <= 1, 0 <= w <= 1")
        self.m = m
        self.kin = _KinematicPoint(m)
        self.levels = self.kin.levels
        self.bb = self.kin.bb
        self.Cmap, self.Cacc, self.Cpl = None, 0.0, 0.0
        self.CpMax = self.CpMin = 0.0  # largest plastic deformations
        self.CdMax = self.CdMin = 0.0  # largest deformations
        self.x1 = self.x2 = 0.0  # the diagonal's ends
        self.Cstrain = self.Cstress = 0.0
        self.Ctangent = self.kin.Ctangent
        self.revert()

    TdMax = property(lambda self: max(self.CdMax, self.Tstrain))
    TdMin = property(lambda self: min(self.CdMin, self.Tstrain))

    def _mate(self, x):
        """The counterpart (magnitude and sign) of a deformation on the other side's backbone: the points linked (the springs'
        yield deformations and the peaks) and in proportion between them - no further than that side's largest force (a side
        that has not lost strength yet follows its backbone past it)."""
        m = self.m
        if m.iwan_kn is None:
            y = abs(x)
        else:
            a, b = np.r_[0.0, m.iwan_dp, m.d_peak_p], np.r_[0.0, m.iwan_dn, -m.d_peak_n]
            y = float(np.interp(abs(x), a, b) if x >= 0.0 else np.interp(abs(x), b, a))
        return max(-y, self.m.d_peak_n) if x >= 0.0 else min(y, self.m.d_peak_p)

    def revert(self):
        self.kin.revert()
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent
        self.Tacc, self.Tpl = self.Cacc, self.Cpl

    def _plastic(self, d, f):
        bb = self.m.backbone
        return d - f / (bb.k0p if f >= 0.0 else bb.k0n)

    def commit(self):
        self.kin.commit()
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent
        self.Cacc, self.Cpl = self.Tacc, self.Tpl
        self.CpMax, self.CpMin = max(self.CpMax, self.Cpl), min(self.CpMin, self.Cpl)
        d = self.Cstrain
        self.CdMax, self.CdMin = max(self.CdMax, d), min(self.CdMin, d)
        if d >= self.x1 * (1 - 1e-12) or d <= self.x2 * (1 - 1e-12):
            self.x1 = max(self.x1, self.CdMax, self._mate(self.CdMin))
            self.x2 = min(self.x2, self.CdMin, self._mate(self.CdMax))
            self.Cmap = self._new_map()
        self._dirty = False

    def _f_side(self, side, pmax):
        v = self.p[side]
        dlev = v["a"] * self.Cacc + (1.0 - v["a"]) * pmax
        return float(np.interp(dlev, [0.0, v["d1"], v["d2"]], [v["f0"], v["f1"], v["f2"]]))

    def _new_map(self):
        x1, x2, kin, f12 = self.x1, self.x2, self.kin, []
        for x in (x1, x2):  # (the kinematic curve's force there: on the backbone)
            kin.set_trial(x)
            f12.append(kin.Tstress)
        kin.revert()
        f1, f2 = f12
        fp, fn = self._f_side("pos", self.CpMax), self._f_side("neg", -self.CpMin)
        f = self.w * max(fp, fn) + (1.0 - self.w) * min(fp, fn)
        if f >= 1.0 or x1 <= x2:
            return None
        B, k0 = (f1 - f2) / (x1 - x2), float(self.m.backbone.k0p)
        if B <= 0.0 or abs(B - k0) <= 1e-9 * k0:  # (still elastic: no loop to squeeze)
            return None
        return f1 - B * x1, B, f ** self.s, f ** (1.0 - self.s), k0

    @staticmethod
    def _map(mp, x, F):
        A, B, ch, ce, k0 = mp
        xq = (F - A) / B
        x1 = xq + ch * (x - xq)
        w = F - k0 * x1
        xq2 = (w - A) / (B - k0)
        fq2 = A + B * xq2
        return xq2 + ce * (x1 - xq2), fq2 + ce * (F - fq2)

    def set_trial(self, d, rate=0.0):
        kin = self.kin
        self.Tstrain = d
        mp = self.Cmap
        if getattr(self, "_dirty", False):
            kin._dirty = True
        c = self.Cstrain
        on_env = getattr(self.m, "freeze_loading", False) and (c >= self.CdMax or c <= self.CdMin)
        if mp is None or d >= self.x1 or d <= self.x2 or on_env:
            kin.set_trial(d, rate)
            self.Tstress, self.Ttangent = kin.Tstress, kin.Ttangent
        else:
            lo, hi = self.x2, self.x1
            for _ in range(200):
                x = 0.5 * (lo + hi)
                kin.set_trial(x, rate)
                xm, _fm = self._map(mp, x, kin.Tstress)
                if xm < d:
                    lo = x
                else:
                    hi = x
                if hi - lo <= 1e-15 * max(abs(hi), abs(lo), 1e-300):
                    break
            x = 0.5 * (lo + hi)
            kin.set_trial(x, rate)
            F, kt = kin.Tstress, kin.Ttangent
            xm, fm = self._map(mp, x, F)
            h = 1e-7 * max(self.x1 - self.x2, 1e-30)
            xh, fh = self._map(mp, x + h, F + kt * h)
            self.Tstress = fm
            self.Ttangent = (fh - fm) / (xh - xm) if xh != xm else kt
        pl = self._plastic(d, self.Tstress)
        self.Tacc = self.Cacc + abs(pl - self.Cpl)
        self.Tpl = pl


class _ConcretePoint:
    """CSI "Concrete" (CSI Analysis Reference Manual, Hysteresis Models): compression and tension independent;
    the side with the largest force on the backbone is compression.  Compression: loading on the backbone;
    unloading to zero along a line aimed at a pivot on the extension of the compressive elastic line, placed
    so that the unloading slope at the maximum compressive force is half the elastic slope; then zero force
    toward tension; reloading in compression along the previous unloading line (f = 0), along the secant from
    the origin to the largest previous compressive deformation (f = 1), or for 0 < f < 1 along the secant from
    the horizontal axis at (1 - f) times the unloading line's zero (a reading).  A reversal on the way, or at zero force
    past the secant's start, goes back up along a line from the same pivot to that secant (24 Dec 2026: at zero force it
    jumped up to the secant at once).  Tension: loading on the backbone, unloading and reloading along the secant to the
    origin."""

    def __init__(self, m):
        self.m = m
        f = float(m.hparams.get("f", 0.0))
        if not 0.0 <= f <= 1.0:
            raise ValueError("Concrete hysteresis: 0 <= f <= 1")
        self.f = f
        self.levels = {}
        self.bb = _PointEnvelope(m, self)
        bb = m.backbone
        cp = float(np.max(np.abs(bb.pf)))
        cn = float(np.max(np.abs(bb.nf)))
        self.cs = 1.0 if cp >= cn else -1.0  # the sign of compression
        # in the compression-positive frame u = cs d: elastic slope, peak (pivot)
        k0 = bb.k0p if self.cs > 0 else bb.k0n
        self.k0 = abs(k0)
        D = bb.pd if self.cs > 0 else -bb.nd
        F = bb.pf if self.cs > 0 else -bb.nf
        i = int(np.flatnonzero(F >= F.max() * (1 - 1e-12))[-1])  # (a flat top: its far end)
        self.dpk, self.fpk = float(D[i]), float(F[i])
        if self.fpk >= self.k0 * self.dpk * (1 - 1e-9):
            raise ValueError("Concrete hysteresis: the largest compressive force must come after the elastic segment "
                             "(the unloading pivot is placed from it)")
        self.dpiv = 2.0 * self.fpk / self.k0 - self.dpk  # the pivot (dpiv, k0 dpiv)
        if self.dpiv > 1e-12 * self.dpk:
            raise ValueError("Concrete hysteresis: the unloading pivot would fall inside the compression range (the "
                             "deformation at the largest force is under twice force / elastic stiffness) - not done")
        self.Cstrain = self.Cstress = 0.0
        self.Ctangent = k0
        self.Cum = self.Cfm = 0.0  # largest compression reached (u, force)
        self.Ctm = self.Ctf = 0.0  # largest tension reached (u < 0, force < 0)
        self.revert()

    def revert(self):
        self.Tum, self.Tfm, self.Ttm, self.Ttf = self.Cum, self.Cfm, self.Ctm, self.Ctf
        self.Tstrain, self.Tstress, self.Ttangent = self.Cstrain, self.Cstress, self.Ctangent

    def commit(self):
        self.Cum, self.Cfm, self.Ctm, self.Ctf = self.Tum, self.Tfm, self.Ttm, self.Ttf
        self.Cstrain, self.Cstress, self.Ctangent = self.Tstrain, self.Tstress, self.Ttangent

    @property
    def CdMax(self):
        return max(self.cs * self.Cum, self.cs * self.Ctm, 0.0)

    @property
    def CdMin(self):
        return min(self.cs * self.Cum, self.cs * self.Ctm, 0.0)

    def _bbu(self, u):
        f, k = self.bb.force(self.cs * u)
        return self.cs * f, k

    def _u0(self, um, fm):
        """Where the unloading line from (um, fm) (aimed at the pivot) reaches zero force."""
        fp = self.k0 * self.dpiv
        if fm <= 0.0 or abs(um - self.dpiv) < 1e-300:
            return um
        k = (fm - fp) / (um - self.dpiv)
        return um - fm / k if k > 0 else um

    def set_trial(self, d, rate=0.0):
        cs = self.cs
        u, uc, fc = cs * d, cs * self.Cstrain, cs * self.Cstress
        self.Tstrain = d
        self.Tum, self.Tfm, self.Ttm, self.Ttf = self.Cum, self.Cfm, self.Ctm, self.Ctf
        if u >= 0.0:
            if u >= self.Cum:  # compression beyond the largest reached: backbone (the reloading line ends on it)
                f, k = self._bbu(u)
                self.Tum, self.Tfm = u, f
                self.Tstress, self.Ttangent = cs * f, k
                return
            # inside: unloading line from the committed point (aimed at the pivot) or reloading secant
            fp = self.k0 * self.dpiv
            if uc < 0.0:  # (from tension: through the origin)
                uc, fc = 0.0, 0.0
            ku = (fc - fp) / (uc - self.dpiv) if uc != self.dpiv else self.k0
            line = fc + ku * (u - uc)
            rel = self._reload(u)
            relf, relk = rel if rel is not None else (0.0, 0.0)
            if u <= uc:  # unloading
                if line > 0.0:
                    self.Tstress, self.Ttangent = cs * min(line, max(fc, 0.0)), cs * ku
                else:
                    self.Tstress, self.Ttangent = 0.0, 1e-9 * self.k0
            else:  # reloading: the lower of the line back up and the reloading secant
                if line <= relf:
                    self.Tstress, self.Ttangent = cs * max(line, 0.0), cs * ku if line > 0 else 1e-9 * self.k0
                else:
                    self.Tstress, self.Ttangent = cs * relf, (cs * relk if relf > 0 else 1e-9 * self.k0)
            return
        # tension side (u < 0): backbone beyond the largest reached, else the secant to the origin
        if u <= self.Ctm:
            f, k = self._bbu(u)
            self.Ttm, self.Ttf = u, f
            self.Tstress, self.Ttangent = cs * f, k
            return
        if self.Ctm < 0.0 and self.Ctf < 0.0:
            ks = self.Ctf / self.Ctm
            self.Tstress, self.Ttangent = cs * ks * u, ks
        else:  # no tension reached yet: elastic tension line of the backbone
            f, k = self._bbu(u)
            self.Ttm, self.Ttf = u, f
            self.Tstress, self.Ttangent = cs * f, k

    def _reload(self, u):
        """(force, slope) on the compression reloading line at u (u <= the largest compression), or None."""
        um, fm = self.Cum, self.Cfm
        if um <= 0.0 or fm <= 0.0:
            return None
        u0 = self._u0(um, fm)
        us = (1.0 - self.f) * u0
        if um <= us:
            return None
        k = fm / (um - us)
        return max(k * (u - us), 0.0), k


# ============================================================================
class Parallel(UniaxialMaterial):
    """Materials acting in parallel (same strain, stresses add)."""

    type_name = "Parallel"

    def __init__(self, materials, n: int = 1):
        super().__init__(n)
        self.mats = [m.clone(n) for m in materials]
        self.rate_dependent = any(m.rate_dependent for m in self.mats)
        self.tangent = sum(m.initial_tangent for m in self.mats)

    def params(self):
        return {"materials": self.mats}

    @property
    def initial_tangent(self):
        return sum(m.initial_tangent for m in self.mats)

    def set_trial(self, strain, rate=None):
        for m in self.mats:
            m.set_trial(strain, rate)
        self.strain = self.mats[0].strain
        self.stress = sum(m.stress for m in self.mats)
        self.tangent = sum(m.tangent for m in self.mats)
        self.damping_tangent = sum(m.damping_tangent for m in self.mats)

    def commit(self):
        for m in self.mats:
            m.commit()

    def revert(self):
        for m in self.mats:
            m.revert()
        self.stress = sum(m.stress for m in self.mats)
        self.tangent = sum(m.tangent for m in self.mats)


# ============================================================================
MATERIAL_TYPES = {cls.type_name: cls for cls in (Elastic, ElasticPP, Steel01, Steel02, SteelPlateau, Concrete01, Concrete02,
                                                  ConcreteMander, ConcreteThorenfeldt, ConcreteEPP,
                                                  Hysteretic, BoucWen, Viscous, HingeMaterial)}


def make_material(type_name: str, params: Dict[str, float], n: int = 1) -> UniaxialMaterial:
    try:
        cls = MATERIAL_TYPES[type_name]
    except KeyError as exc:
        raise ValueError(f"Unknown nonlinear material type {type_name!r}; choose from {sorted(MATERIAL_TYPES)}") from exc
    return cls(**params, n=n)
