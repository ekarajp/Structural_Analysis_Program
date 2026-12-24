"""Static and transient nonlinear solution algorithms.

* Equilibrium iterations: ``Newton`` (tangent every iteration),
  ``ModifiedNewton`` (tangent of the step start), ``InitialNewton`` (initial
  stiffness), ``NewtonLineSearch`` (interpolated line search, ratio 0.8) -
  the OpenSees algorithms of the same names.
* Convergence tests: ``NormDispIncr``, ``NormUnbalance``, ``EnergyIncr``
  (absolute, OpenSees semantics) and ``Relative`` (unbalance relative to the
  applied load plus displacement increment relative to the step), the
  default.
* Static control: load control and displacement control (Batoz & Dhatt
  1979 / OpenSees ``DisplacementControl``).
* Transient: Newmark (gamma, beta) and HHT-alpha (OpenSees convention,
  alpha in [2/3, 1], alpha = 1 is Newmark), relative-displacement
  formulation with uniform base excitation; Rayleigh damping on the initial,
  committed or current tangent stiffness and constant modal damping
  (low-rank, solved with the Woodbury identity).
* Robustness: when a step fails the next algorithm in ``fallback`` is tried,
  then the step is subdivided (up to ``max_subdivisions`` halvings).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg.blas import dnrm2
from scipy.sparse.linalg import splu

from ...model.base import ModelError
from .domain import NonlinearDomain
from .elements import ElementNonConvergence


class StepFailed(Exception):
    pass


class _Event(Exception):
    """A hinge changes within the time step in a way its length matters to: taken again in halves."""


EVENT_HALVINGS = 6  # (a time step with such a change: down to 1/64 of it)
# (24 Dec 2026, Codex P1-3) where in a static step a hinge comes to a drop of its strength: reckoned from how far each hinge has
# come to its drop, to this share of it (at least ten times the tolerance of balance: hinges that are alike drop together)
DROP_NEAR = 1e-5
DROP_SHARE = 1.0 / 64.0  # (the share of the step it goes on with after the drop, then doubled)
DAMPING_JUMP = 0.02  # (of the largest force so far, by the share of the time step it acts over)


def _norm(x: np.ndarray) -> float:
    """A scaled Euclidean norm avoids false convergence by underflow or overflow."""
    x = np.asarray(x, dtype=float).ravel()
    value = float(dnrm2(x)) if x.size else 0.0
    if not math.isfinite(value):
        raise StepFailed("Non-finite iteration vector or norm overflow")
    return value


def _load_scale(force: np.ndarray, total: float, resistance=None) -> float:
    """Do not allow max(x, NaN) or a finite + finite overflow to hide imbalance."""
    if not math.isfinite(total) or total < 0:
        raise StepFailed("Invalid reference load scale")
    scale = max(_norm(force), float(total))
    if resistance is not None:
        scale += _norm(resistance)
    if not math.isfinite(scale):
        raise StepFailed("Force scale overflow")
    return scale + 1e-300


# ============================================================================
@dataclass
class ConvergenceTest:
    kind: str = "Relative"  # Relative | NormDispIncr | NormUnbalance | EnergyIncr
    tol: float = 1e-6
    max_iter: int = 25
    disp_tol: float = 1e-8  # Relative: |du| / |u step| (and absolute floor)

    def check(self, du: np.ndarray, r: np.ndarray, ref_force: float, ref_disp: float) -> Tuple[bool, float]:
        if not (math.isfinite(ref_force) and math.isfinite(ref_disp)
                and np.isfinite(du).all() and np.isfinite(r).all()):
            raise StepFailed("Non-finite displacement, residual or convergence scale")
        k = self.kind.lower()
        if k == "normdispincr":
            e = _norm(du)
            return e <= self.tol, e
        if k == "normunbalance":
            e = _norm(r)
            return e <= self.tol, e
        if k == "energyincr":
            with np.errstate(over="raise", invalid="raise"):
                e = 0.5 * abs(float(du @ r))
            if not math.isfinite(e):
                raise StepFailed("Non-finite work increment")
            return e <= self.tol, e
        # relative: unbalance vs reference force and displacement increment vs step size
        ef = _norm(r) / max(ref_force, 1e-300)
        ed = _norm(du) / max(ref_disp, 1e-300)
        return (ef <= self.tol and ed <= max(self.disp_tol, 1e-12)) or ef <= 1e-3 * self.tol, max(ef, ed)


class _Factor:
    """LU of a sparse matrix with an optional low-rank symmetric update
    K + U diag(d) U^T (Woodbury)."""

    def __init__(self, K: sparse.csr_matrix, U: Optional[np.ndarray] = None, d: Optional[np.ndarray] = None):
        n = K.shape[0]
        if n == 0:
            self.lu = None
            return
        try:
            self.lu = splu(K.tocsc(), diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        except RuntimeError as exc:
            raise StepFailed(f"singular tangent: {exc}") from exc
        self.U, self.d = U, d
        if U is not None and U.shape[1]:
            KiU = self.lu.solve(U)
            S = np.diag(1.0 / d) + U.T @ KiU
            self.KiU = KiU
            self.S = np.linalg.inv(S)

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self.lu is None:
            return np.zeros_like(b)
        x = self.lu.solve(b)
        if self.U is not None and self.U.shape[1]:
            x = x - self.KiU @ (self.S @ (self.U.T @ x))
        if not np.all(np.isfinite(x)):
            raise StepFailed("non-finite solution (singular tangent)")
        return x


ROUND_OFF = 1e-12  # (of the load of the step: the digits a number has, not a tolerance)


def _held_solve(K, P, c, rhs, g: float):
    """(24 Dec 2026, Codex D2) The correction (du, dlam) at a held displacement from both conditions at once,

        [K  -P] [du  ]   [rhs]
        [c'  0] [dlam] = [g  ].

    Batoz and Dhatt's two solutions with K need K to have an inverse.  Where a member is at its tension / compression limit,
    or a hinge flows, and the push goes along it, K has none - and yet the load and the displacements at the held one are
    as definite as before it: this matrix has an inverse as long as the structure moves in no other way without resistance."""
    n = K.shape[0]
    size = float(np.abs(K.data).max()) if K.nnz else 1.0
    b = size / max(float(np.abs(P).max()), 1e-300)  # (the border at the size of K)
    col = sparse.csr_matrix(-b * P.reshape(-1, 1))
    row = sparse.csr_matrix(size * np.asarray(c, float).reshape(1, -1))
    A = sparse.bmat([[K, col], [row, None]], format="csc")
    f = np.concatenate([rhs, [size * g]])
    try:
        x = splu(A).solve(f)
    except RuntimeError as exc:
        raise StepFailed(f"singular tangent at the held displacement: {exc}") from exc
    if not np.all(np.isfinite(x)) or _norm(A @ x - f) > 1e-6 * (_norm(f) + 1e-300):
        raise StepFailed("singular tangent at the held displacement")
    return x[:n], float(b * x[n])


class _Watch:
    """(22 Dec 2026, Codex P0-2) Stops an algorithm that is getting nowhere, so that a structure that cannot carry
    the load is told in seconds: the corrections leave the model (more than 1000 x its size: a mechanism - no
    equilibrium there), or the unbalance has not fallen by 1 % in ``patience`` iterations.  The convergence test
    itself is not touched: a step is accepted only by it."""

    def __init__(self, dom, algorithm: str, patience: int = 40):
        self.dom, self.patience = dom, patience
        self.best, self.since = math.inf, 0
        self.lim = 1e3 * dom.extent() if hasattr(dom, "extent") else math.inf
        self.mon = m = getattr(dom, "monitor", None)
        if m is not None:
            m.algorithm, m.iteration, m.residual = algorithm, 0, None

    def residual(self, it: int, r: np.ndarray, ref: float):
        e = _norm(r) / max(ref, 1e-300)
        m = self.mon
        if m is not None:
            m.iteration, m.residual = it, e
            m._r = r
        if e < 0.99 * self.best:
            self.best, self.since = e, 0
        else:
            self.since += 1
            if self.since >= self.patience:
                raise StepFailed(f"no progress in {self.patience} iterations (unbalance {self.best:.1e})")

    def move(self, u: np.ndarray):
        if u.size and float(np.max(np.abs(u))) > self.lim:
            raise StepFailed("the displacements grow without limit (a mechanism)")


ALGORITHMS = ("Newton", "AcceleratedNewton", "NewtonLineSearch", "ModifiedNewton", "InitialNewton")


class _Anderson:
    """Anderson acceleration (depth m) of a fixed-point correction x <- x + g(x).
    With g = K0^-1 r this is an accelerated modified Newton method, akin to
    OpenSees' KrylovNewton (Scott & Fenves 2010); it does not cycle at the
    stiffness jumps of piecewise linear hinge laws."""

    def __init__(self, m: int = 6):
        self.m = m
        self.X: List[np.ndarray] = []
        self.G: List[np.ndarray] = []

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.X.append(x.copy())
        self.G.append(g.copy())
        if len(self.X) > self.m + 1:
            self.X.pop(0)
            self.G.pop(0)
        if len(self.X) < 2:
            return g
        dX = np.array([self.X[k + 1] - self.X[k] for k in range(len(self.X) - 1)]).T
        dG = np.array([self.G[k + 1] - self.G[k] for k in range(len(self.G) - 1)]).T
        try:
            gam, *_ = np.linalg.lstsq(dG, g, rcond=None)
        except np.linalg.LinAlgError:
            return g
        return g - (dX + dG) @ gam


def _interpolated_line_search(residual, u, du, r0, ratio: float = 0.8, max_iter: int = 10):
    """OpenSees InterpolatedLineSearch (NewtonLineSearch): the scale eta of the Newton
    correction du from secant (regula falsi) steps on s(eta) = du . r(u + eta du), until
    |s(eta)| <= ratio |s(0)|; eta kept in [0.1, 10].  Returns (eta, residual evaluations)."""
    s0 = float(du @ r0)
    if s0 == 0:
        return 1.0, 0
    s = float(du @ residual(u + du))
    n = 1
    if abs(s) <= ratio * abs(s0):
        return 1.0, n
    eta, eta_prev, s_prev = 1.0, 0.0, s0
    for _ in range(max_iter):
        if s == s_prev:
            break
        eta_new = eta - s * (eta - eta_prev) / (s - s_prev)
        eta_new = min(max(eta_new, 0.1), 10.0)
        eta_prev, s_prev = eta, s
        eta = eta_new
        s = float(du @ residual(u + eta * du))
        n += 1
        if abs(s) <= ratio * abs(s0):
            break
    return eta, n


# ============================================================================
class StaticAnalysis:
    """Incremental-iterative static analysis of a :class:`NonlinearDomain`.

    ``const``: pattern factors held constant (e.g. gravity from a previous
    case), ``ref``: reference pattern factors scaled by the load factor."""

    def __init__(self, dom: NonlinearDomain, const: Dict[str, float], ref: Dict[str, float],
                 test: Optional[ConvergenceTest] = None, algorithm: str = "Newton",
                 fallback: Sequence[str] = ("AcceleratedNewton", "NewtonLineSearch", "ModifiedNewton", "InitialNewton"),
                 max_subdivisions: int = 8, ref_vector: Optional[np.ndarray] = None,
                 const_vector: Optional[np.ndarray] = None):
        self.dom = dom
        self.branch_events: List[dict] = []  # arc-length steps that held softening hinges on loading
        self.const_vector = const_vector  # constant extra load (free), e.g. from a previous pushover
        self.const = dict(const)
        self.ref = dict(ref)
        self.test = test or ConvergenceTest()
        self.algorithms = [algorithm] + [a for a in fallback if a != algorithm]
        self.max_sub = max_subdivisions
        self.lam = 0.0
        self.ref_vector = ref_vector  # extra reference load (free coords), e.g. modal / acceleration pushover
        self.iterations: List[int] = []
        self.halvings = 0  # (increments taken again in halves: no balance found over the whole)
        self.log: List[str] = []

    def _factors(self, lam: float) -> Dict[str, float]:
        f = dict(self.const)
        for p, s in self.ref.items():
            f[p] = f.get(p, 0.0) + lam * s
        return f

    def _set_lambda(self, lam: float):
        self.dom.set_factors(self._factors(lam))
        F = self.dom.F.copy()
        if self.ref_vector is not None:
            F += lam * self.ref_vector
        if self.const_vector is not None:
            F += self.const_vector
        self._F = F

    def ref_load(self) -> np.ndarray:
        """Reference load vector P_ref (free) for a unit load factor."""
        self.dom.set_factors(self._factors(1.0))
        F1 = self.dom.F.copy()
        self.dom.set_factors(self._factors(0.0))
        F0 = self.dom.F.copy()
        P = F1 - F0
        if self.ref_vector is not None:
            P = P + self.ref_vector
        self._set_lambda(self.lam)
        return P

    # --------------------------------------------------------- load control
    def load_step(self, dlam: float) -> int:
        """Advance the load factor by ``dlam`` with fallbacks and subdivision."""
        return self._with_subdivision(lambda frac, alg: self._load_increment(dlam * frac, alg))

    def _tangent(self, K, algorithm):
        return self.dom.initial_stiffness() if algorithm == "InitialNewton" else K

    def _max_iter(self, algorithm):
        return self.test.max_iter if algorithm in ("Newton", "NewtonLineSearch") else 6 * self.test.max_iter

    def _load_increment(self, dlam: float, algorithm: str) -> int:
        dom = self.dom
        lam = self.lam + dlam
        self._set_lambda(lam)
        u = dom.u.copy()
        u0 = u.copy()
        fac0 = None
        du = None
        acc = _Anderson() if algorithm == "AcceleratedNewton" else None
        ref_f = _load_scale(self._F, dom.load_norm)
        watch = _Watch(dom, algorithm)
        for it in range(self._max_iter(algorithm) + 1):
            need_k = algorithm in ("Newton", "NewtonLineSearch") or fac0 is None
            R, K, _ = dom.resisting(u, tangent=need_k)
            r = self._F - R
            if du is None:
                start = _norm(r)  # (the load of this step)
            else:
                ok, _ = self.test.check(du, r, ref_f + _norm(R), _norm(u - u0) + 1e-300)
                # (24 Dec 2026) a step that ends with no load at all (loaded, then taken off exactly): there is nothing left
                # to measure the unbalance against but round-off - zero to the digits of the load just taken off is balance
                if ok or _norm(r) <= ROUND_OFF * start:
                    dom.u = u
                    self.lam = lam
                    return it
            watch.residual(it, r, ref_f + _norm(R))
            if need_k:
                fac = _Factor(self._tangent(K, algorithm))
                fac0 = fac0 or fac
            else:
                fac = fac0
            du = fac.solve(r)
            if algorithm == "NewtonLineSearch":
                du = self._line_search(u, du, r)
            elif acc is not None:
                du = acc.step(u, du)
            u = u + du
            watch.move(u - u0)
        raise StepFailed(f"load step did not converge with {algorithm}")

    def _line_search(self, u, du, r0, ratio: float = 0.8, max_iter: int = 10):
        eta, _ = _interpolated_line_search(lambda x: self._F - self.dom.resisting(x, tangent=False)[0],
                                           u, du, r0, ratio, max_iter)
        return eta * du if eta != 1.0 else du

    # ------------------------------------------------- displacement control
    def disp_step(self, c: np.ndarray, du_target: float) -> int:
        """Advance so that c . u increases by ``du_target`` (displacement control).

        When displacement control fails (typically a snap-back after a hinge
        loses strength), the path is followed with arc-length steps until the
        control displacement reaches the target again; every committed arc step
        is reported through ``on_substep``."""
        start = float(c @ self.dom.u)
        target = start + du_target
        u_before = self.dom.u.copy()
        try:
            inc = lambda frac, alg: self._disp_increment(c, du_target * frac, alg)
            if self.arc_length:
                # (22 Dec 2026) interacting hinges with faceted yield surfaces: Newton alone goes round between the faces
                first = "NewtonLineSearch" if getattr(self.dom, "faceted", False) else "Newton"
                n = self._with_subdivision(inc, max_sub=3, algorithms=(first, "AcceleratedNewton"))
            else:
                n = self._with_subdivision(inc)
            self._last_du = self.dom.u - u_before
            return n
        except ModelError as exc:
            if exc.code != "NONCONVERGENCE" or not self.arc_length or getattr(exc, "final", False):
                raise
        return self._arc_until(c, target, u_before)

    arc_length = True
    shared = False  # (how members in line at their limits share the movement was taken from their elastic stiffness)
    on_substep = None
    # (23 Dec 2026, Codex's retest) called where a hinge has come to a drop of its strength within a step: it lets it go there,
    # and the step goes on from what is left.  Without it the hinge held on to the end of the step: a structure with another
    # path for the load carried up to a step more than it can, and one that falls was said to have come to the step's end.
    on_drop = None
    # (24 Dec 2026, Codex P1-3) called once in the state in which the first hinge yields, not committed
    on_yield = None

    def _arc_until(self, c, target, u_before, max_steps: int = 400) -> int:
        dom = self.dom
        sign = 1.0 if target >= float(c @ u_before) else -1.0
        last = getattr(self, "_last_du", None)
        dl = _norm(last) if last is not None and np.any(last) else 1e-3
        dl0 = dl
        prev_dir = last.copy() if last is not None else sign * np.asarray(c, float)  # (no step before: towards the target -
        # along the load alone, a push the other way set out from it)
        n_it = 0
        near = 1e-9 * max(abs(target - float(c @ u_before)), 1e-12)
        close, seek, tries = min(max(DROP_NEAR, 10.0 * self.test.tol), 1e-3), None, 0  # (24 Dec 2026: as _with_subdivision)
        for _ in range(max_steps):
            if sign * (float(c @ dom.u) - target) >= -near:
                self.log.append("arc-length: control displacement recovered")
                return n_it
            done = False
            for shrink in range(10):
                lam0 = self.lam
                u0 = dom.u.copy()
                if shrink == 3:
                    if self._freeze(True):
                        # a constitutive branch choice made by the solver, not by the material law:
                        # recorded so the result can disclose it (see NonlinearRunner)
                        self.branch_events.append({"load_factor": float(self.lam), "substep_length": float(dl)})
                    self.log.append("arc-length: softening hinges held on their loading branch")
                for alg in ("Newton", "AcceleratedNewton"):
                    try:
                        with np.errstate(over="raise", invalid="raise"):
                            k, du = self._arc_increment(dl, prev_dir, alg)
                        n_it += k
                        done = True
                        break
                    except (StepFailed, ElementNonConvergence, np.linalg.LinAlgError, FloatingPointError,
                            OverflowError) as exc:
                        self.log.append(f"Arc-length {alg}: {type(exc).__name__}: {exc}")
                        dom.revert()
                        self.lam = lam0
                        self._set_lambda(lam0)
                if done:
                    if sign * (float(c @ dom.u) - target) > near:  # (23 Dec 2026, Codex P1-01: it went on past the target)
                        k, du = self._land(c, target, u0, lam0, dl, prev_dir, alg, near)
                        n_it += k
                    break
                dl *= 0.5
            self._freeze(False)
            if not done:
                raise ModelError("NONCONVERGENCE", "no way on: neither at a held displacement nor by the length of the path")
            if self.on_drop is not None:
                a, b, over = dom.drop_shares()
                if over.any() and tries < 40 and b[over].max() > 1.0 + 2.0 * close and a[over].max() < 1.0 - 2.0 * close:
                    # past a drop of a hinge's strength: the step again, up to it
                    tries += 1
                    at = float(np.min((1.0 - 0.5 * close - a[over]) / (b[over] - a[over])))
                    seek = dl if seek is None else seek
                    dl = _norm(du) * (at if 1e-6 < at < 1.0 else 0.5)
                    dom.revert()
                    self.lam = lam0
                    self._set_lambda(lam0)
                    continue
                if seek is not None and not over.any():  # (before it: on at this rate)
                    dom.commit()
                    prev_dir = self._last_du = du
                    go = b > a + 1e-14
                    aim = np.where(b[go] < 1.0 - 2.0 * close, 1.0 - close, 1.0 + close)
                    k = float(np.min((aim - b[go]) / (b[go] - a[go]))) if go.any() else 1.0
                    tries += 1
                    dl = min(_norm(du) * k, seek) if k > 0.0 and tries < 40 else seek
                    continue
            dom.commit()
            prev_dir = du
            self._last_du = du
            if self.on_drop is not None and dom.pending_drops():
                self.on_drop()
            elif self.on_substep is not None:
                self.on_substep()
            dl = min((seek or dl) * 1.5, 4.0 * dl0)
            seek, tries = None, 0
        raise ModelError("NONCONVERGENCE", "Arc-length continuation did not recover the control displacement")

    def _land(self, c, target, u0, lam0, dl, prev_dir, alg, near):
        """The last arc-length step of ``_arc_until``, whose end lies past the control displacement, taken again to end at
        it: a state of balance there on the same path - by displacement control over what is left, else by the length
        of the step.  Neither converging, the step as it was.  Returns (iterations, displacement increment)."""
        dom, n = self.dom, 0

        def back():
            dom.revert()
            self.lam = lam0
            self._set_lambda(lam0)
        errors = (StepFailed, ElementNonConvergence, np.linalg.LinAlgError, FloatingPointError, OverflowError, ModelError)
        past, left = float(c @ dom.u) - target, float(c @ u0) - target
        for a in ("Newton", "AcceleratedNewton"):
            back()
            try:
                with np.errstate(over="raise", invalid="raise"):
                    n += self._disp_increment(c, target - float(c @ u0), a)
                du = dom.u - u0
                if _norm(du) <= 1.05 * dl and (prev_dir is None or float(du @ prev_dir) > 0.0):
                    return n, du
            except errors as exc:
                self.log.append(f"arc-length, to the target with {a}: {exc}")
        lo, hi, flo, fhi, best = 0.0, dl, left, past, None
        for k in range(40):  # (regula falsi with halving: the end moves with the length in one way over so short a step)
            x = 0.5 * (lo + hi) if k % 3 == 2 else lo + (hi - lo) * flo / (flo - fhi)
            back()
            try:
                with np.errstate(over="raise", invalid="raise"):
                    i, du = self._arc_increment(x, prev_dir, alg)
            except errors:
                break
            n += i
            f = float(c @ dom.u) - target
            if abs(f) <= near:
                return n, du
            if f * flo > 0:
                lo, flo = x, f
            else:
                hi, fhi, best = x, f, x
        back()
        i, du = self._arc_increment(best or dl, prev_dir, alg)
        return n + i, du

    def _freeze(self, on: bool) -> bool:
        any_ = False
        for e in self.dom.nl_frames.values():
            for hg in getattr(e, "hinges", []):
                if getattr(hg.material, "freeze_loading", False) != on:
                    hg.material.freeze_loading = on
                    any_ = True
        return any_

    def _arc_increment(self, dl: float, prev_dir, algorithm: str):
        """Cylindrical arc-length increment |du| = dl (Crisfield 1981)."""
        dom = self.dom
        P = self.ref_load()
        u0 = dom.u.copy()
        R, K, _ = dom.resisting(u0)
        fac = _Factor(K)
        uh = fac.solve(P)
        s = 1.0
        if prev_dir is not None and float(prev_dir @ uh) < 0.0:
            s = -1.0
        dlam = s * dl / max(_norm(uh), 1e-300)
        Du = dlam * uh
        lam = self.lam + dlam
        self._set_lambda(lam)
        fac0 = fac
        acc = _Anderson() if algorithm == "AcceleratedNewton" else None
        watch = _Watch(dom, algorithm)
        for it in range(1, self._max_iter(algorithm) + 1):
            u = u0 + Du
            need_k = algorithm == "Newton"
            R, K, _ = dom.resisting(u, tangent=need_k)
            r = self._F - R
            ref_f = _load_scale(self._F, dom.load_norm, R)
            if _norm(r) / ref_f <= self.test.tol:
                dom.u = u
                self.lam = lam
                return it, Du
            watch.residual(it, r, ref_f)
            fac = _Factor(K) if need_k else fac0
            ur = fac.solve(r)
            uh = fac.solve(P)
            a = float(uh @ uh)
            w = Du + ur
            b = 2.0 * float(uh @ w)
            cq = float(w @ w) - dl * dl
            disc = b * b - 4 * a * cq
            if disc < 0.0:
                raise StepFailed("arc-length: no real root")
            r1 = (-b + np.sqrt(disc)) / (2 * a)
            r2 = (-b - np.sqrt(disc)) / (2 * a)
            c1 = w + r1 * uh
            c2 = w + r2 * uh
            dlm = r1 if float(c1 @ Du) >= float(c2 @ Du) else r2
            step_u = ur + dlm * uh
            if acc is not None:
                x = np.concatenate([Du, [lam]])
                st = acc.step(x, np.concatenate([step_u, [dlm]]))
                step_u, dlm = st[:-1], float(st[-1])
            Du = Du + step_u
            lam += dlm
            self._set_lambda(lam)
        raise StepFailed("arc-length increment did not converge")

    def _disp_increment(self, c: np.ndarray, du_target: float, algorithm: str) -> int:
        dom = self.dom
        P = self.ref_load()
        u = dom.u.copy()
        u0 = u.copy()
        lam = self.lam
        fac0 = None
        du = None
        acc = _Anderson() if algorithm == "AcceleratedNewton" else None
        watch = _Watch(dom, algorithm)
        for it in range(self._max_iter(algorithm) + 1):
            need_k = algorithm in ("Newton", "NewtonLineSearch") or fac0 is None
            R, K, _ = dom.resisting(u, tangent=need_k)
            r = self._F - R
            if du is not None:
                ref_f = _load_scale(self._F, dom.load_norm, R)
                ok, _ = self.test.check(du, r, ref_f, _norm(u - u0) + 1e-300)
                if ok:
                    dom.u = u
                    self.lam = lam
                    return it
            watch.residual(it, r, _load_scale(self._F, dom.load_norm, R))
            g = du_target - float(c @ (u - u0))  # (what is left to the held displacement)
            alone = False
            if need_k:
                Kt = self._tangent(K, algorithm)
                try:
                    fac = _Factor(Kt)
                    uh = fac.solve(P)
                    alone = _norm(Kt @ uh - P) <= 1e-6 * _norm(P)
                except StepFailed:
                    pass
                if not alone:  # (no inverse along the push: a member at its limit, a hinge that flows)
                    try:
                        du, dl = _held_solve(Kt, P, c, r, g)
                    except StepFailed:
                        # more than one way to share the movement (members in line, all at their limit): as their elastic stiffness
                        # shares it.  The state is still taken by the unbalance alone
                        fac = _Factor(dom.initial_stiffness())
                        uh, alone = fac.solve(P), True
                        self.shared = True
                else:
                    fac0 = fac0 or fac
                if fac0 is None:
                    fac0 = _Factor(dom.initial_stiffness())
            else:
                fac = fac0
                uh, alone = fac.solve(P), True
            ur = fac.solve(r) if alone else None
            cu = float(c @ uh) if alone else 1.0
            if alone and abs(cu) < 1e-6 * float(np.abs(uh).max()) or abs(cu) < 1e-300:
                raise ModelError("CONTROL_DOF", "Displacement control: the pushover load hardly moves the monitored "
                                                "DOF (check the monitored point / direction against the load pattern "
                                                "or mode)")
            if alone:
                dl = ((du_target if du is None else 0.0) - float(c @ ur)) / cu
                du = ur + dl * uh
            if acc is not None:
                # accelerate the bordered correction on (u, lambda); the constraint
                # c . u = target stays exact because every correction satisfies it
                x = np.concatenate([u, [lam]])
                step = acc.step(x, np.concatenate([du, [dl]]))
                du, dl = step[:-1], float(step[-1])
            if algorithm == "NewtonLineSearch" and it > 0:
                # (22 Dec 2026) the correction halved until the unbalance falls (the control stays met: c . du = 0);
                # before, the name alone: the same iterations as Newton's, going round between the faces of the hinges'
                # yield surfaces
                e0, eta = _norm(r), 1.0
                for _ in range(7):
                    self._set_lambda(lam + eta * dl)
                    if _norm(self._F - dom.resisting(u + eta * du, tangent=False)[0]) < (1.0 - 0.1 * eta) * e0:
                        break
                    eta *= 0.5
                du, dl = eta * du, eta * dl
            u = u + du
            watch.move(u - u0)
            lam += dl
            self._set_lambda(lam)
        raise StepFailed(f"displacement step did not converge with {algorithm}")

    # ------------------------------------------------------------ robustness
    def _with_subdivision(self, increment, max_sub: Optional[int] = None,
                          algorithms: Optional[Sequence[str]] = None) -> int:
        """Try the algorithms on the full increment, then on halves, quarters ...

        With ``on_drop``, an increment in which a hinge passes a drop of its strength is taken again up to that drop: where
        it is follows from the share of the way each hinge has come at the ends of the increment (``dom.drop_shares``) -
        a chord from past the drop, then the rate of the last increment before it."""
        dom = self.dom
        max_sub = self.max_sub if max_sub is None else max_sub
        algorithms = self.algorithms if algorithms is None else list(algorithms)
        frac_left = 1.0
        n_iter = 0
        level = 0
        frac = 1.0
        mon = getattr(dom, "monitor", None)
        dropping = getattr(dom, "dropping", None) if self.on_drop is not None else None
        near = min(max(DROP_NEAR, 10.0 * self.test.tol), 1e-3)
        hi, tries, take = None, 0, False  # (an increment known to pass a drop; how often looked for; taken as it comes)
        while frac_left > 1e-12:
            frac = min(frac, frac_left)
            if mon is not None:
                mon.level, mon.left = level, frac_left
            ok = False
            for alg in algorithms:
                lam0 = self.lam
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        n_iter += increment(frac, alg)
                    ok = True
                    break
                except (StepFailed, ElementNonConvergence, np.linalg.LinAlgError, FloatingPointError,
                        OverflowError) as exc:
                    self.log.append(f"{alg} failed ({exc}); ")
                    dom.revert()
                    self.lam = lam0
                    self._set_lambda(self.lam)
            if ok and self.on_yield is not None and dom.yield_shares()[2].any():
                n_iter += self._first_yield(increment, frac, alg, lam0, near)
                self.on_yield = None
                continue  # (the increment again, as it was)
            if ok and dropping is not None:
                c, t, over = dom.drop_shares()
                past = bool(over.any())
                tries += past or hi is not None
                if past and not (take or tries > 40 or frac <= 1e-9 or t[over].max() <= 1.0 + 2.0 * near
                                 or c[over].max() >= 1.0 - 2.0 * near):
                    dom.revert()
                    self.lam = lam0
                    self._set_lambda(self.lam)
                    at = float(np.min((1.0 - 0.5 * near - c[over]) / (t[over] - c[over])))
                    # (no share to go by past the strength of an interacting hinge, or the chord falls short: halves)
                    at = 0.5 if not 1e-6 < at < 1.0 or (hi is not None and frac > 0.5 * hi) else at
                    hi = frac
                    frac *= at
                    continue
                if not past and hi is not None:  # (before the drop: from here on at this rate)
                    hi -= frac
                    go = t > c + 1e-14
                    aim = np.where(t[go] < 1.0 - 2.0 * near, 1.0 - near, 1.0 + near)
                    nxt = frac * float(np.min((aim - t[go]) / (t[go] - c[go]))) if go.any() else hi
                    dom.commit()
                    frac_left -= frac
                    frac = nxt if 0.0 < nxt < hi else 0.5 * hi if tries % 3 else hi
                    continue
            if ok:
                dom.commit()
                frac_left -= frac
                if frac_left > 1e-12:
                    if dropping is not None and dom.pending_drops():
                        self.on_drop()
                        frac = max(frac, DROP_SHARE / 2.0)
                    if level > 0 or frac < 1.0:
                        frac = min(frac * 2.0, frac_left)
                        level = max(level - 1, 0)
                hi, tries, take = None, 0, False
            elif hi is not None:  # (no balance found that close to the drop: the increment that had one)
                frac, hi, take = hi, None, True
            else:
                level += 1
                self.halvings += 1
                if level > max_sub:
                    raise ModelError("NONCONVERGENCE", "Nonlinear static step did not converge after "
                                                       f"{max_sub} subdivisions: " + "".join(self.log[-4:]))
                frac = frac / 2.0
        if mon is not None:
            mon.level, mon.left = 0, 1.0
        self.iterations.append(n_iter)
        return n_iter


    def _first_yield(self, increment, frac: float, alg: str, lam0: float, near: float) -> int:
        """Where within an increment the first hinge yields, found as a drop is but told alone (``on_yield``): nothing is
        committed, and the increment is then taken as if this had not been - results do not hang on it."""
        dom = self.dom

        def back():
            dom.revert()
            self.lam = lam0
            self._set_lambda(lam0)
        c, t, over = dom.yield_shares()
        c, lo, slo, hi, n = c.copy(), 0.0, c.copy(), frac, 0
        for k in range(30):
            if t[over].max() <= 1.0 + 2.0 * near or hi - lo <= max(4.0 * near * hi, 1e-9 * frac):
                break
            back()
            # from the last state before it: its rate from the start of the increment, else the chord to the state past it
            go = slo > c + 1e-14
            x = lo * float(np.min(((np.where(slo < 1.0 - 2.0 * near, 1.0 - near, 1.0 + near) - c) / np.where(go, slo - c, 1.0))[go])) \
                if lo > 0.0 and go.any() else lo + (hi - lo) * float(np.min((1.0 - 0.5 * near - slo[over]) / (t[over] - slo[over])))
            if not lo < x < hi or k % 4 == 3:
                x = 0.5 * (lo + hi)
            try:
                with np.errstate(over="raise", invalid="raise"):
                    n += increment(x, alg)
            except (StepFailed, ElementNonConvergence, np.linalg.LinAlgError, FloatingPointError, OverflowError):
                back()
                return n  # (no state of balance that close: not told)
            _c, s, past = dom.yield_shares()
            if past.any():
                hi, t, over = x, s, past
            else:
                lo, slo = x, s
        else:
            back()
            return n
        if k:  # (the state found is the last one past it: again, when a state before it was looked at since)
            back()
            n += increment(hi, alg)
        self.on_yield()
        back()
        return n


# ============================================================================
def _function_value(times: np.ndarray, values: np.ndarray, t: float) -> float:
    """Linear interpolation of a time function, zero outside it.  A time within round-off
    of an end of the function (a time accumulated from many steps: 100 x 0.001 s gives
    0.10000000000000007) is that end: the end value is never lost to round-off."""
    t0, t1 = float(times[0]), float(times[-1])
    tol = 1e-9 * max(abs(t0), abs(t1), t1 - t0, 1e-12)
    if t < t0 - tol or t > t1 + tol:
        return 0.0
    return float(np.interp(min(max(t, t0), t1), times, values))


@dataclass
class GroundMotion:
    """Uniform base excitation: acceleration history (m/s^2) along a global
    direction (UX, UY, UZ), linearly interpolated, zero outside the record."""

    direction: str
    times: np.ndarray
    values: np.ndarray
    scale: float = 1.0

    def __call__(self, t: float) -> float:
        return _function_value(self.times, self.values, t) * self.scale


@dataclass
class TimeLoad:
    """Load pattern multiplied by a time function."""

    pattern: str
    times: np.ndarray
    values: np.ndarray
    scale: float = 1.0

    def __call__(self, t: float) -> float:
        return _function_value(self.times, self.values, t) * self.scale


@dataclass
class Damping:
    """Rayleigh (alpha M + beta K) and/or constant modal damping."""

    alpha_m: float = 0.0
    beta_k: float = 0.0
    stiffness: str = "initial"  # initial | committed | current | mixed (mix x initial + (1 - mix) x current)
    mix: float = 0.5
    modal_ratio: Optional[float] = None  # constant modal damping ratio (applied to modal_shapes)
    modal_shapes: Optional[np.ndarray] = None  # (n_free, m) mass normalised
    modal_omegas: Optional[np.ndarray] = None
    modal_ratios: Optional[np.ndarray] = None  # per mode (overrides modal_ratio)

    @classmethod
    def rayleigh_from_periods(cls, zeta1: float, T1: float, zeta2: float, T2: float, stiffness: str = "initial"):
        """Mass- and stiffness-proportional damping with the ratios ``zeta1`` at period ``T1``
        and ``zeta2`` at ``T2``.  The two periods must be two: equal ones give two equal
        equations and no answer - said as that (DAMPING_PERIODS), not as a "singular matrix",
        which reads as a structure that cannot stand (CS03, 2026-12-12)."""
        for T in (T1, T2):
            if not (isinstance(T, (int, float, np.floating)) and math.isfinite(T) and T > 0):
                raise ModelError("DAMPING_PERIODS", f"Rayleigh damping: the period {T!r} is not a number > 0")
        if not periods_differ(T1, T2):
            raise ModelError("DAMPING_PERIODS",
                             f"Rayleigh damping needs two different periods; both are {float(T1):.6g} s. Give two "
                             "periods (the first mode's T and T/5 is a common choice), or use modal damping")
        w1, w2 = 2 * math.pi / T1, 2 * math.pi / T2
        A = np.array([[1 / (2 * w1), w1 / 2], [1 / (2 * w2), w2 / 2]])
        a, b = np.linalg.solve(A, [zeta1, zeta2])
        return cls(float(a), float(b), stiffness)


def periods_differ(T1: float, T2: float, rel: float = 0.01) -> bool:
    """Two periods far enough apart to fix the two coefficients of Rayleigh damping (1 %:
    closer, and the damping between and beyond them is set by round-off)."""
    return abs(float(T1) - float(T2)) > rel * max(abs(float(T1)), abs(float(T2)))


def rayleigh_period_pair(periods, second: int) -> Tuple[float, float, str]:
    """The two periods of automatic Rayleigh damping from the periods of the modes (longest
    first): the first mode's and the one at index ``second`` - when that one is a period of
    its own.  A structure alike in X and Y has its first two modes at one period: then the
    next mode with another period, and when there is none (a single mass) T1 / 5, the rule of
    a model with one mode.  Returns (T1, T2, what was done - "" when nothing had to be)."""
    T = [float(t) for t in periods if math.isfinite(float(t)) and float(t) > 0]
    if not T:
        raise ModelError("DAMPING_PERIODS", "Rayleigh damping: the model has no mode with a period to take")
    T1 = T[0]
    k = min(max(int(second), 0), len(T) - 1)
    if k > 0 and periods_differ(T1, T[k]):
        return T1, T[k], ""
    later = [t for t in T[k + 1:] if periods_differ(T1, t)] or [t for t in T[1:] if periods_differ(T1, t)]
    if later:
        return T1, later[0], (f"Rayleigh damping: the modes it would be set at have one period ({T1:.6g} s) - "
                              f"set at {T1:.6g} s and the next other period, {later[0]:.6g} s")
    why = "the model has one mode" if len(T) == 1 else f"its modes have one period ({T1:.6g} s)"
    return T1, T1 / 5.0, f"Rayleigh damping: {why} - set at T = {T1:.6g} s and T / 5 = {T1 / 5.0:.6g} s"


class TransientAnalysis:
    """Direct integration (Newmark / HHT) of M a + C v + R(u) = F(t) - M r a_g(t)."""

    def __init__(self, dom: NonlinearDomain, const: Dict[str, float], ground: Sequence[GroundMotion] = (),
                 time_loads: Sequence[TimeLoad] = (), damping: Optional[Damping] = None,
                 integrator: str = "Newmark", gamma: float = 0.5, beta: float = 0.25, alpha: float = 1.0,
                 test: Optional[ConvergenceTest] = None, algorithm: str = "Newton",
                 fallback: Sequence[str] = ("AcceleratedNewton", "NewtonLineSearch", "ModifiedNewton", "InitialNewton"),
                 max_subdivisions: int = 8, const_vector: Optional[np.ndarray] = None):
        self.dom = dom
        self.const = dict(const)
        self.const_vector = const_vector
        self.ground = list(ground)
        self.time_loads = list(time_loads)
        self.damp = damping or Damping()
        from ...model.nonlinear import integrator_contract
        eff, errors, warnings = integrator_contract(integrator, gamma, beta, alpha)
        if errors:  # never fall back to another integrator than the one asked for
            code, msg = errors[0]
            raise ModelError(code, msg)
        self.integrator, self.gamma, self.beta, self.alpha = eff
        self.integrator_warnings = list(warnings)
        self.test = test or ConvergenceTest()
        unknown = [a for a in [algorithm, *fallback] if a not in ALGORITHMS]
        if unknown:
            raise ModelError("INVALID_ALGORITHM", f"unknown solution algorithm {unknown[0]!r}: use one of "
                             f"{', '.join(ALGORITHMS)}")
        self.algorithms = [algorithm] + [a for a in fallback if a != algorithm]
        self.max_sub = max_subdivisions
        n = dom.n
        self.u = dom.u.copy()
        self.v = np.zeros(n)
        self.a = np.zeros(n)
        self.t = 0.0
        self._r = {g.direction: dom.influence(g.direction) for g in self.ground}
        self._ag_prev = 0.0
        self.M = dom.M
        self._Kc = None  # committed tangent (for "committed" Rayleigh)
        self._K0 = dom.initial_stiffness()
        self._modal = None
        if self.damp.modal_shapes is not None:
            Phi = self.damp.modal_shapes
            om = self.damp.modal_omegas
            z = self.damp.modal_ratios if self.damp.modal_ratios is not None else np.full(len(om), self.damp.modal_ratio)
            MPhi = self.M @ Phi
            self._modal = (MPhi, 2.0 * z * om)
        self.log: List[str] = []
        self.iterations: List[int] = []
        # what the iteration algorithms actually did (line search scale factors, Anderson
        # corrections), so a result can show that the named method was applied
        self.stats = {"line_search_evaluations": 0, "line_search_scaled": 0, "line_search_eta": [],
                      "anderson_corrections": 0, "anderson_max_change": 0.0}
        self._follows = bool(self.damp.beta_k) and self.damp.stiffness in ("current", "mixed")  # (damping by the tangent)
        # (steps are halved for it where there are hinges: they change at an instant, members of fibers all along by degrees)
        self._hinged = self._follows and len(getattr(dom, "hinge_results", list)()) > 0
        self._Kt = self._fs = None  # (the tangent at the start of the step, the largest force so far)
        self.events = self.halvings = 0  # (steps taken again in halves: for a hinge's change, where no balance was found)
        self._F_prev = self._external(0.0)
        self.energy = {"external_work": 0.0, "internal_work": 0.0, "damping_work": 0.0, "kinetic": 0.0,
                       "error": 0.0, "max_abs_error": 0.0, "_scale": 0.0, "_R": None, "_fd": None, "_kinetic0": 0.0}
        self.a = self._initial_acceleration(self._F_prev)

    def _initial_acceleration(self, F0: np.ndarray) -> np.ndarray:
        """a(0) from the equation of motion at t = 0: M a0 = F(0) - C v0 - R(u0) on the DOFs
        with mass; the massless DOFs follow the massive ones through the stiffness
        (a_z = -K_zz^-1 K_zm a_m).  Zero when the start is in equilibrium."""
        n = self.dom.n
        try:
            R, K, _ = self.dom.resisting(self.u, self.v, tangent=True)
        except Exception:  # an element that cannot give its state at rest: start from rest
            return np.zeros(n)
        fd, _ = self._damping_force_and_matrix(self.v, K if K is not None else self._K0)
        r = F0 - R - fd
        if self._modal is not None:
            MPhi, cd = self._modal
            r = r - MPhi @ (cd * (MPhi.T @ self.v))
        scale = max(_norm(F0), _norm(R), 1e-300)
        if _norm(r) <= 1e-12 * scale:
            return np.zeros(n)
        M = sparse.csr_matrix(self.M)
        row_mass = np.asarray(abs(M).sum(axis=1)).ravel()
        mm = np.where(row_mass > 0)[0]
        zz = np.where(row_mass <= 0)[0]
        a = np.zeros(n)
        if mm.size == 0:
            return a
        from scipy.sparse.linalg import spsolve, splu
        Mmm = M[mm][:, mm].tocsc()
        a[mm] = np.atleast_1d(spsolve(Mmm, r[mm]))
        if zz.size:
            Kt = sparse.csc_matrix(K if K is not None else self._K0)
            try:
                lu = splu(Kt[zz][:, zz].tocsc())
                a[zz] = -lu.solve(np.asarray(Kt[zz][:, mm] @ a[mm]).ravel())
            except RuntimeError:  # singular massless block: those DOFs start at rest
                a[zz] = 0.0
        if not np.all(np.isfinite(a)):
            return np.zeros(n)
        return a

    # ----------------------------------------------------------------- loads
    def _factors(self, t: float) -> Dict[str, float]:
        f = dict(self.const)
        for tl in self.time_loads:
            f[tl.pattern] = f.get(tl.pattern, 0.0) + tl(t)
        return f

    def _external(self, t: float) -> np.ndarray:
        self.dom.set_factors(self._factors(t))
        F = self.dom.F.copy()
        for g in self.ground:
            F -= self.M @ (self._r[g.direction] * g(t))
        if self.const_vector is not None:
            F += self.const_vector
        return F

    def ground_accel(self, t: float) -> Dict[str, float]:
        """Total ground acceleration per global direction (every record along it added)."""
        out: Dict[str, float] = {}
        for g in self.ground:
            out[g.direction] = out.get(g.direction, 0.0) + g(t)
        return out

    def _energy_step(self, u, v, F1, R1, K):
        """Energy balance of the accepted step (trapezoidal work over the step):
        kinetic + internal work (strain and hysteretic) + damping work - external work.
        Zero to rounding for a linear model with Newmark average acceleration; otherwise it
        measures numerical dissipation and the time-step error of the nonlinear path -
        a check that equilibrium convergence at each step does not give."""
        e = self.energy
        fd, _ = self._damping_force_and_matrix(v, K if K is not None else self._K0)
        if self._modal is not None:
            MPhi, cd = self._modal
            fd = fd + MPhi @ (cd * (MPhi.T @ v))
        if e["_R"] is None:  # state at the start of the analysis
            e["_R"], e["_fd"] = np.zeros_like(R1), np.zeros_like(fd)
            if np.any(self.u):
                e["_R"] = np.array(self.dom.resisting(self.u, self.v, tangent=False)[0], float)
        du = u - self.u
        e["external_work"] += 0.5 * float((self._F_prev + F1) @ du)
        e["internal_work"] += 0.5 * float((e["_R"] + R1) @ du)
        e["damping_work"] += 0.5 * float((e["_fd"] + fd) @ du)
        e["kinetic"] = 0.5 * float(v @ (self.M @ v))
        e["_R"], e["_fd"] = R1, fd
        err = e["kinetic"] - e["_kinetic0"] + e["internal_work"] + e["damping_work"] - e["external_work"]
        scale = max(abs(e["external_work"]), abs(e["internal_work"]), e["kinetic"], abs(e["damping_work"]))
        e["_scale"] = max(e["_scale"], scale)
        e["max_abs_error"] = max(e["max_abs_error"], abs(err))
        e["error"] = err

    def energy_balance(self) -> dict:
        e = self.energy
        rel = e["max_abs_error"] / e["_scale"] if e["_scale"] > 0 else None
        out = {k: v for k, v in e.items() if not k.startswith("_")}
        out["relative_error"] = rel  # None: no energy in the system (N/A)
        return out

    def _damping_K(self, K_tan):
        """The stiffness of the stiffness-proportional damping."""
        d = self.damp
        if d.stiffness == "mixed":
            if K_tan.nnz == self._K0.nnz == len(self.dom.M_data):  # (the domain's own pattern kept)
                return self.dom._csr(d.mix * self._K0.data + (1.0 - d.mix) * K_tan.data)
            return d.mix * self._K0 + (1.0 - d.mix) * K_tan
        return {"initial": self._K0, "committed": self._Kc if self._Kc is not None else self._K0, "current": K_tan}[d.stiffness]

    def _damping_force_and_matrix(self, v, K_tan):
        d = self.damp
        C = None
        f = np.zeros_like(v)
        if d.alpha_m:
            f += d.alpha_m * (self.M @ v)
            C = d.alpha_m * self.M
        if d.beta_k:
            Kd = self._damping_K(K_tan)
            f += d.beta_k * (Kd @ v)
            C = d.beta_k * Kd if C is None else C + d.beta_k * Kd
        return f, C

    def _keff(self, K, al, c1, c2, Cel):
        """al K + c1 M + al c2 (C_rayleigh + C_elements) on the domain's fixed pattern."""
        dom = self.dom
        npat = len(dom.M_data)
        d = self.damp
        if K.nnz == npat and self._K0.nnz == npat:
            data = al * K.data + c1 * dom.M_data
            cd = al * c2
            if d.alpha_m:
                data = data + cd * d.alpha_m * dom.M_data
            if d.beta_k:
                Kd = self._damping_K(K)
                data = data + cd * d.beta_k * Kd.data
            if Cel is not None:
                data = data + cd * Cel.data
            return dom._csr(data)
        Keff = al * K + c1 * self.M
        _, C = self._damping_force_and_matrix(np.zeros(K.shape[0]), K)
        if C is not None:
            Keff = Keff + al * c2 * C
        if Cel is not None:
            Keff = Keff + al * c2 * Cel
        return Keff

    on_substep = None  # (called at the end of every part of a step but the last)

    def damping_force(self) -> np.ndarray:
        """(23 Dec 2026) C v at the end of the last step, free coordinates: Rayleigh and modal damping."""
        d = self.damp
        K = self._Kt if self._Kt is not None else self.dom.resisting(self.u, self.v)[1] if self._follows else self._K0
        f = self._damping_force_and_matrix(self.v, K)[0] if d.alpha_m or d.beta_k else np.zeros(self.dom.n)
        if self._modal is not None:
            MPhi, cd = self._modal
            f = f + MPhi @ (cd * (MPhi.T @ self.v))
        return f

    # ------------------------------------------------------------------ step
    def step(self, dt: float, t_end: Optional[float] = None) -> int:
        """Advance by dt.  ``t_end``: the exact time of the end of the step on the case's
        time grid (k dt), so that times do not drift by round-off over many steps."""
        target = (self.t + dt) if t_end is None else float(t_end)
        frac_left = 1.0
        frac = 1.0
        level = 0
        n_it = 0
        while frac_left > 1e-12:
            frac = min(frac, frac_left)
            ok = False
            for alg in self.algorithms:
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        n_it += self._step(dt * frac, alg, target, frac if level < min(EVENT_HALVINGS, self.max_sub) else None)
                    ok = True
                    break
                except _Event:
                    self.events += 1
                    self.halvings -= 1
                    self.dom.revert()
                    break
                except (StepFailed, ElementNonConvergence, np.linalg.LinAlgError, FloatingPointError,
                        OverflowError) as exc:
                    self.log.append(f"t={self.t:.4f} {alg}: {type(exc).__name__}: {exc}")
                    self.dom.revert()
            if ok:
                frac_left -= frac
                if frac_left > 1e-12 and self.on_substep is not None:
                    self.on_substep()
                if level > 0:
                    frac = min(2 * frac, frac_left) if frac_left > 0 else frac
                    level -= 1
            else:
                level += 1
                self.halvings += 1
                if level > self.max_sub:
                    raise ModelError("NONCONVERGENCE", f"Time step at t={self.t:.5f} s did not converge after "
                                                       f"{self.max_sub} subdivisions. Last trial: {self.log[-1]}")
                frac /= 2.0
        self.iterations.append(n_it)
        return n_it

    def _event(self, frac: float, K, v, R) -> bool:
        """(23 Dec 2026, Codex P0-01, P0-02) What the end of the step alone would misplace in time: a force-controlled hinge
        that breaks in it, and the damping force that goes (or comes) with a hinge's tangent stiffness."""
        breaking = getattr(self.dom, "breaking", None)
        if breaking is not None and breaking():
            return True
        if not self._hinged:
            return False
        if self._Kt is None:
            self._Kt = self.dom.resisting(self.u, self.v)[1]
            self.dom.resisting(self._u_trial, v, tangent=False)  # (the elements at the trial state again)
        self._fs = max(self._fs or 0.0, _norm(R), _norm(self._F_prev))
        jump = _norm(self._damping_K(K) @ v - self._damping_K(self._Kt) @ v) * self.damp.beta_k
        return jump * frac > DAMPING_JUMP * self._fs

    def _step(self, dt: float, algorithm: str, target: Optional[float] = None, frac: Optional[float] = None) -> int:
        """``frac``: the share of the case's time step this is, when it may be taken again in halves (``_event``)."""
        dom = self.dom
        g, b, al = self.gamma, self.beta, self.alpha
        un, vn, an = self.u, self.v, self.a
        t1 = self.t + dt
        if target is not None and abs(t1 - target) <= 1e-9 * max(abs(dt), 1e-12):
            t1 = target  # the end of the step on the time grid
        F1 = self._external(t1)
        Fn = self._F_prev if hasattr(self, "_F_prev") else self._external(self.t)
        if al != 1.0:
            F = al * F1 + (1 - al) * Fn
            self._external(t1)  # element loads at t1 (constant patterns in practice)
        else:
            F = F1
        c1 = 1.0 / (b * dt * dt)
        c2 = g / (b * dt)
        u = un + dt * vn + dt * dt * (0.5 - b) * an  # predictor consistent with a = 0 correction
        u = un.copy()
        fac0 = None
        acc = _Anderson() if algorithm == "AcceleratedNewton" else None
        ref_f = _load_scale(F, dom.load_norm, self.M @ an)

        def residual(u, tangent):
            """Effective dynamic residual F - M a - C v - R(u) (inertia, Rayleigh, element and
            modal damping) at the trial u of this step, with the Newmark a, v of that u."""
            a1 = c1 * (u - un) - vn / (b * dt) - (0.5 / b - 1.0) * an
            v1 = vn + dt * ((1 - g) * an + g * a1)
            ua = un + al * (u - un)
            va = vn + al * (v1 - vn)
            # (23 Dec 2026) damping by the tangent needs it at every trial: the algorithms that keep a tangent, and the
            # line search, took K0 for it
            R, K, Cel = dom.resisting(ua, va, tangent=tangent or self._follows)
            fd, _ = self._damping_force_and_matrix(va, K if K is not None else self._K0)
            r = F - self.M @ a1 - fd - R
            if self._modal is not None:
                MPhi, cd = self._modal
                r = r - MPhi @ (cd * (MPhi.T @ va))
            return r, R, K, Cel, a1, v1

        for it in range(1, self.test.max_iter + 1):
            need_k = algorithm in ("Newton", "NewtonLineSearch") or fac0 is None
            r, R, K, Cel, a1, v1 = residual(u, need_k)
            if need_k:
                Keff = self._keff(self._K0 if algorithm == "InitialNewton" else K, al, c1, c2, Cel)
                U = d = None
                if self._modal is not None:
                    U, d = self._modal[0], al * c2 * self._modal[1]
                fac = _Factor(Keff.tocsr(), U, d)
                if fac0 is None:
                    fac0 = fac
            else:
                fac = fac0
            if it > 1:
                ok, _ = self.test.check(du, r, ref_f + _norm(R), _norm(u - un) + 1e-300)
                if ok:
                    self._u_trial = u
                    if frac is not None and self._event(frac, K, v1, R):
                        raise _Event
                    self._accept(u, v1, a1, t1, F1, K, R if al == 1.0 else None)
                    return it
            du = fac.solve(r)
            if algorithm == "NewtonLineSearch":
                eta, n_eval = _interpolated_line_search(lambda x: residual(x, False)[0], u, du, r)
                self.stats["line_search_evaluations"] += n_eval
                if eta != 1.0:
                    self.stats["line_search_scaled"] += 1
                    self.stats["line_search_eta"].append(eta)
                du = eta * du
            elif acc is not None:
                du_acc = acc.step(u, du)
                if len(acc.X) >= 2:
                    self.stats["anderson_corrections"] += 1
                    self.stats["anderson_max_change"] = max(self.stats["anderson_max_change"],
                                                            _norm(du_acc - du))
                du = du_acc
            u = u + du
        raise StepFailed(f"time step did not converge with {algorithm}")

    def _accept(self, u, v, a, t, F1, K, R=None):
        dom = self.dom
        # make sure the element state corresponds to u_{n+1}
        if self.alpha != 1.0 or R is None:
            R = dom.resisting(u, v, tangent=False)[0]
        self._energy_step(u, v, F1, np.array(R, float), K)
        self._Kt = K if self._follows else None
        dom.u = u
        dom.commit()
        self.u, self.v, self.a, self.t = u, v, a, t
        self._F_prev = F1
        if self.damp.stiffness == "committed" and self.damp.beta_k:
            _, Kc, _ = dom.resisting(u, v)
            self._Kc = Kc
