"""(22 Dec 2026, Codex P0-2) What the nonlinear solver is doing, and why it stopped.

:class:`Monitor` travels with the domain: the solution algorithms write the step, iteration, residual and
sub-step into it, and each evaluation of the internal forces calls :meth:`Monitor.beat` - the progress line of
the Run window and its Cancel button (the callback raises to stop; the solvers do not catch it).

:func:`failure` explains a static case that stopped: how far it came, the last iterations, the members and hinges
at their capacity in the last converged state, the cause as far as that state shows it, and what to look at."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np

LIVE = "\u200b"  # (a progress message that replaces the one before - not written to the log)


class Monitor:
    """The state of the running case.  ``callback(fraction of the case, text)`` at most every ``every`` seconds."""

    def __init__(self, case: str = "", steps: int = 0, callback=None, every: float = 0.15):
        self.case, self.steps, self.callback, self.every = case, steps, callback, every
        self.step = 0
        self.algorithm = ""
        self.iteration = 0
        self.residual: Optional[float] = None  # (|unbalance| / reference force)
        self.dof: Optional[str] = None          # (the DOF of the largest unbalance)
        self.level = 0                          # (halvings of the step)
        self.left = 1.0                         # (what is left of the step)
        self.evaluations = 0
        self._t = 0.0

    def __deepcopy__(self, memo):  # (a copied domain keeps the same monitor: it is not part of the state)
        return self

    def text(self) -> str:
        s = f"{self.case}: step {self.step}/{self.steps}, iteration {self.iteration}"
        if self.residual is not None and math.isfinite(self.residual):
            s += f", unbalance {self.residual:.1e}"
        if self.level:
            s += f", sub-step 1/{2 ** self.level}"
        return s

    def beat(self):
        self.evaluations += 1
        if self.callback is None:
            return
        t = time.monotonic()
        if t - self._t >= self.every:
            self._t = t
            n = max(self.steps, 1)
            self.callback(min((max(self.step - 1, 0) + 1.0 - self.left) / n, 1.0), LIVE + self.text())


def _dof_label(dom, j: int) -> str:
    col = dom.Afree.getcol(int(j)).tocoo()
    if not col.nnz:
        return ""
    node, comp = divmod(int(col.row[int(np.argmax(np.abs(col.data)))]), 6)
    name = dom.am.nodes[node].point if 0 <= node < len(dom.am.nodes) else None
    return f"{name or f'node {node}'} {('UX', 'UY', 'UZ', 'RX', 'RY', 'RZ')[comp]}"


def stressed_hinges(dom, limit: int = 8) -> List[dict]:
    """The hinges at or past their capacity in the present (last converged) state, the worst first: member,
    hinge, end, state, axial force / axial capacity where the hinge has one."""
    out = []
    rank = {">E": 0, "D to E": 1, "C to D": 2, "B to C": 3}
    chs = {(e.id, ch.end, ch.name): ch for e in dom.nl_frames.values() for ch in getattr(e, "chinges", ())}
    for x in dom.hinge_results():
        st = x.get("state") or ""
        ch = chs.get((x["element"], x["end"], x["name"]))
        pr = None
        if ch is not None and hasattr(ch, "axial_ratio"):
            pr = ch.axial_ratio()
        full = x.get("loses") and x.get("share", 0.0) >= 0.999 and st == "A to B"
        if full:  # (force controlled, about to lose its force)
            st = "at strength"
        if st in rank or full or (pr is not None and pr >= 0.999):
            out.append({"frame": dom.am.frames[x["element"]].object, "hinge": x["name"], "dof": x["dof"],
                        "end": x["end"], "state": st, "loses": bool(x.get("loses")), "axial_ratio": pr, "performance": x.get("performance", "")})
    out.sort(key=lambda h: (-(h["axial_ratio"] or 0.0) if (h["axial_ratio"] or 0.0) >= 0.999 else 0.0,
                            rank.get(h["state"], 9)))
    return out[:limit] if limit else out


def softening(dom, P: np.ndarray) -> Optional[float]:
    """The stiffness left along the load P in the present state / the initial one, P K0^-1 P / P Kt^-1 P (0: a
    mechanism; negative: past a limit point).  None where it cannot be had."""
    from scipy.sparse.linalg import splu
    if not np.any(P):
        return None
    try:
        _R, Kt, _c = dom.resisting(dom.u)
        c1 = float(P @ splu(Kt.tocsc()).solve(P))
        c0 = float(P @ splu(dom.initial_stiffness().tocsc()).solve(P))
    except (RuntimeError, ArithmeticError, ValueError):
        return 0.0
    finally:
        dom.revert()
    if not (math.isfinite(c0) and math.isfinite(c1)) or c1 == 0.0:
        return 0.0
    return c0 / c1


NOTHING_LEFT = 0.01  # (the share of the initial stiffness under which nothing holds; a broken hinge keeps a small one, for the solution)


def least_stiffness(dom, lost_only: bool = False) -> Optional[float]:
    """The least stiffness left in any direction, as a share of the initial one there: the smallest eigenvalue of
    Kt x = s K0 x (0 or less: unstable in that direction).  ``lost_only``: the members with no hinge that lost its strength for
    good at their initial stiffness, as if nothing had yielded - a mechanism then is one whatever the rest does.  None where
    it cannot be had."""
    from scipy.sparse.linalg import LinearOperator, eigsh, splu
    try:
        _R, Kt, _c = dom.resisting(dom.u)
        K0 = dom.initial_stiffness().tocsc()
        if lost_only:
            gone = {x["element"] for x in dom.hinge_results() if (x.get("state") or "") == ">E"}
            keep = [dom.nl_frames[i] for i in gone if i in dom.nl_frames]
            data = np.zeros_like(dom._K_lin_data)
            for e in dom.elements:
                if not any(e is k for k in keep):
                    data[e._pos] += (e._E.T @ (e.initial_stiffness_global() - e.k) @ e._E).ravel()
            Kt = Kt + dom._csr(data)
        if K0.shape[0] < 60:
            from scipy.linalg import eigh
            sym = [0.5 * (K + K.T) for K in (Kt.toarray(), K0.toarray())]
            s = float(eigh(*sym, eigvals_only=True, subset_by_index=[0, 0])[0])
        else:
            lu = splu(K0)
            inv = LinearOperator(K0.shape, matvec=lu.solve)
            s = 1.0 - float(eigsh((K0 - Kt).tocsc(), k=1, M=K0, Minv=inv, which="LA", return_eigenvectors=False, tol=1e-6)[0])
        return s if math.isfinite(s) else None
    except Exception:  # noqa: BLE001 (a state or a stiffness it cannot give)
        return None
    finally:
        dom.revert()


def open_springs(dom) -> tuple:
    """(open, all) of the joints on one-way springs at the last balance."""
    c = getattr(dom, "contacts", None)
    if c is None or not c.m:
        return 0, 0
    return int(np.sum(c.law(c.Bf @ dom.u)[1] == 0.0)), int(c.m)


def failure(dom, mon: Monitor, *, load_control: bool, lam: float, control: Optional[float], target: Optional[float],
            iterations: int, tolerance: float, P: Optional[np.ndarray], reason: str) -> Dict:
    """Why a static case stopped (see the module)."""
    r = getattr(mon, "_r", None)
    if r is not None and len(r):
        mon.dof = _dof_label(dom, int(np.argmax(np.abs(r))))
    hs = stressed_hinges(dom, 0)
    k = softening(dom, P) if P is not None else None
    axial = [h for h in hs if (h["axial_ratio"] or 0.0) >= 0.999 and h["state"] != ">E"]
    lost = [h for h in hs if h["state"] in (">E", "D to E", "C to D")]

    def names(lst):
        t = ", ".join(f"{h['hinge']} ({h['frame']} {h['end']})" for h in lst[:4])
        return t + (f" +{len(lst) - 4} more" if len(lst) > 4 else "")
    # (24 Dec 2026, Codex D2) members at their tension / compression limit, where the load finds no stiffness left
    held = [e.id for e in dom.nl_frames.values() if getattr(e, "limit_share", 0.0) >= 0.999]
    if not load_control and k is not None and abs(k) >= 1e-6:
        held = []  # (the load still finds stiffness: not what stopped it)

    def fnames(ids):
        fr = dom.asm.am.frames
        t = list(dict.fromkeys(str(fr[i].object) for i in ids))
        return ("Frame " if len(t) == 1 else "Frames ") + ", ".join(t[:4]) + (f" +{len(t) - 4} more" if len(t) > 4 else "")
    failed = [h for h in lost if h["state"] == ">E"]
    brittle = [h for h in hs if h["state"] == "at strength"]
    if brittle and not failed:
        cause, text = "hinge failed", f"{names(brittle)} at the strength, force controlled"
        advice = ["The structure cannot carry its load without these hinges: a collapse at this step",
                  "Strengthen these members"]
    elif failed:
        fc = [h for h in failed if h.get("loses")]
        cause = "hinge failed"
        text = f"{names(fc)} lost the strength, force controlled" if fc else f"{names(failed)} past point E"
        advice = ["The structure cannot carry its load without these hinges: a collapse at this step",
                  "Check points C, D, E of the hinge"]
    elif axial:
        cause, text = "axial capacity", f"axial force at the capacity of {names(axial)}"
        advice = ["Reduce the axial load or strengthen the member", "Check the hinge's compression strength (Pcr, K)"]
    elif lost:
        cause, text = "strength loss", f"{names(lost)} losing strength"
        advice = ["More steps, or Displacement control", "Hinge unloading: Regularised"]
    elif held:
        cause, text = "axial limit", f"{fnames(held)} at the tension / compression limit"
        advice = (["No more load can be carried: they take no more axial force", "Displacement control follows the curve past it"]
                  if load_control else ["Without them the structure moves with no resistance", "Check the members at their limits"])
    elif k is not None and k < 0.0:
        cause, text = "limit point", "the structure has lost its stiffness (negative) along the load"
        advice = ["Displacement control follows the curve past the peak", "Check P-Delta and the axial loads"]
    elif not hs and open_springs(dom)[0]:  # (24 Dec 2026: "more iterations" was the advice for a structure turning over)
        cause = "springs open"
        text = "the iterations did not converge; {} of {} joints on one-way springs are open".format(*open_springs(dom))
        advice = ["Check that the loads' resultant falls within the supports: it may tip, slide or lift off",
                  "Apply the permanent loads first (Start from case)", "More steps"]
    elif hs and k is not None and k < 0.02:
        cause, text = "mechanism", f"a mechanism with {names(hs)} yielded"
        advice = ["The load is at the structure's capacity", "Displacement control follows the curve past it"]
    elif mon.residual is not None and mon.residual <= tolerance:
        # (24 Dec 2026, Codex D2: in balance, and yet no next state - not a matter of steps or iterations)
        cause, text = "unstable", "a part of the structure moves without resistance"
        advice = ["Check supports, end releases and members that carry one way", "Check the model for instabilities"]
    else:
        cause, text = "iterations", "the iterations did not converge"
        advice = ["More steps or more iterations per step", "Check short, very stiff or very soft members",
                  "Check the hinges' curves (steep drops)"]
    d = {"step": mon.step, "steps": mon.steps, "load_factor": float(lam), "control": control, "target": target,
         "load_control": bool(load_control), "algorithm": mon.algorithm, "iteration": mon.iteration,
         "iterations": int(iterations), "residual": mon.residual, "tolerance": float(tolerance), "dof": mon.dof,
         "subdivisions": mon.level, "stiffness_ratio": k, "cause": cause, "text": text, "advice": advice,
         "hinges": hs[:20], "solver": reason}
    return d


# (23 Dec 2026, Codex P0-02, P1-02) what kind of end it is: the structure's, or the solution's
KINDS = {"undecided": "No convergence after a strength loss (not decided)", "hinge failed": "Collapse (physical)", "axial capacity": "Collapse (physical)", "mechanism": "Mechanism (physical)",
         "unstable": "Unstable (physical)", "axial limit": "At a member's axial limit (physical)",
         "limit point": "Past the largest load (physical)", "strength loss": "Strength loss, not followed (physical)",
         "springs open": "No convergence with springs open (not decided)", "iterations": "No convergence (numerical)"}


# what stopped it, in the kinds an engineer tells apart
CAUSES = {"axial limit": "limit", "hinge failed": "collapse", "axial capacity": "collapse", "limit point": "collapse",
          "strength loss": "collapse", "mechanism": "mechanism", "unstable": "unstable", "iterations": "numerical",
          "undecided": "undecided", "springs open": "undecided"}


def failure_in_time(dom, t: float, reason: str) -> Dict:
    """Why a time history stopped.  A collapse only when hinges have lost their strength for good and nothing holds the
    structure any more (least_stiffness); hinges lost and stiffness left: not decided; else no convergence alone."""
    lost = [h for h in stressed_hinges(dom, 0) if h["state"] == ">E"]
    if lost:
        names = ", ".join(f"{h['hinge']} ({h['frame']} {h['end']})" for h in lost[:4])
        names += f" +{len(lost) - 4} more" if len(lost) > 4 else ""
        s = least_stiffness(dom, lost_only=True)
        if s is not None and s < NOTHING_LEFT:
            return {"cause": "hinge failed", "time": float(t), "solver": reason, "stiffness_ratio": s,
                    "text": f"{names} lost the strength before it: without them nothing holds the structure",
                    "advice": ["The structure has collapsed: its motion from here is not followed"]}
        left = "" if s is None else f", {100.0 * s:.2g} % of the stiffness left without them, in its weakest direction"
        return {"cause": "undecided", "time": float(t), "solver": reason, "stiffness_ratio": s,
                "text": f"the iterations did not converge; {names} lost the strength before it{left}",
                "advice": ["Smaller time step: a collapse is not shown", "Check the hinges' curves (steep drops)"]}
    return {"cause": "iterations", "time": float(t), "solver": reason, "text": "the iterations did not converge",
            "advice": ["Smaller time step", "Check the hinges' curves (steep drops)"]}


def message(d: Dict, units=None) -> str:
    """One line for the results' warnings."""
    s = f"step {d['step']} of {d['steps']} - {d['text']}"
    if d["load_control"]:
        s += f"; load factor reached {d['load_factor']:.4g}"
    elif d.get("control") is not None:
        s += f"; displacement reached {d['control']:.4g}" + (f" of {d['target']:.4g}" if d.get("target") else "")
        if units:
            s += f" {units}"
    if d.get("cause") != "unstable" and d.get("residual") is not None and math.isfinite(d["residual"]):
        s += (f"; unbalance {d['residual']:.1e} (tolerance {d['tolerance']:.0e})"
              + (f" at {d['dof']}" if d.get("dof") else "") + f" after {d['iteration']} iterations")
    if d.get("subdivisions"):
        s += f", step halved {d['subdivisions']} times"
    return s + ". " + d["advice"][0] + "."
