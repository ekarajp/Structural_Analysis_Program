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
    elif k is not None and k < 0.0:
        cause, text = "limit point", "the structure has lost its stiffness (negative) along the load"
        advice = ["Displacement control follows the curve past the peak", "Check P-Delta and the axial loads"]
    elif hs and k is not None and k < 0.02:
        cause, text = "mechanism", f"a mechanism with {names(hs)} yielded"
        advice = ["The load is at the structure's capacity", "Displacement control follows the curve past it"]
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


def message(d: Dict, units=None) -> str:
    """One line for the results' warnings."""
    s = f"step {d['step']} of {d['steps']} - {d['text']}"
    if d["load_control"]:
        s += f"; load factor reached {d['load_factor']:.4g}"
    elif d.get("control") is not None:
        s += f"; displacement reached {d['control']:.4g}" + (f" of {d['target']:.4g}" if d.get("target") else "")
        if units:
            s += f" {units}"
    if d.get("residual") is not None and math.isfinite(d["residual"]):
        s += (f"; unbalance {d['residual']:.1e} (tolerance {d['tolerance']:.0e})"
              + (f" at {d['dof']}" if d.get("dof") else "") + f" after {d['iteration']} iterations")
    if d.get("subdivisions"):
        s += f", step halved {d['subdivisions']} times"
    return s + ". " + d["advice"][0] + "."
