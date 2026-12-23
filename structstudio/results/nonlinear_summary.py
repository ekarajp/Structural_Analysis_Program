"""What a nonlinear case was asked for and what it came to (23 Dec 2026, Codex P1-01, P1-02, P3-03): completion, solution, energy,
damping, the vectors of FNA and the hinges - rows (group, name, value, unit) for the summary window and its export."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

DAMPING_WORDS = {"initial": "K0 (initial stiffness)", "current": "KT (tangent stiffness)", "committed": "KT of the step before",
                 "mixed": "K0 and KT"}


def nonlinear_cases(results) -> List[str]:
    return [n for n, c in results.cases.items() if isinstance(c.history, dict) and c.history.get("asked")]


def summary(results, case: str) -> List[Tuple[str, str, object, str]]:
    h = results._hist(case)
    U, out = results.U, []
    fF, fL = U.factor("force"), U.factor("length")
    fE, uE = fF * fL, f"{U.force} {U.length}"

    def row(group, name, value, unit=""):
        if value is not None and value != "":
            out.append((group, name, value, unit))
    asked, failed = h.get("asked") or {}, h.get("failed")
    static = h.get("kind") == "NonlinearStatic"
    why = h.get("failure") or {}
    g = "Completion"
    row(g, "Result", "Stopped early" if failed else "Complete")
    if failed:
        from ..engine.nonlinear.monitor import KINDS
        row(g, "Kind", KINDS.get(why.get("cause")))
        row(g, "Because", why.get("text") or str(failed))
        row(g, "What it means", "; ".join(why.get("advice") or []))
    if static:
        steps = h.get("steps") or []
        n, last = int(asked.get("steps") or 0), steps[-1] if steps else {}
        if asked.get("control") == "displacement":
            tr = str(h.get("control_dof") or "UX").upper().startswith("U")
            k, u = (fL, U.length) if tr else (1.0, "rad")
            row(g, f"Asked, {h.get('control_dof')} of {h.get('monitored_point')}", asked["target"], u)
            row(g, "Reached", None if last.get("control") is None else last["control"] / k, u)
        else:
            row(g, "Asked, share of the load", 1.0)
            row(g, "Reached", last.get("lambda"))
        row(g, "Steps asked", n)
        done = min(int(why.get("step") or n) - 1, n) if failed and why else n if not failed else None
        row(g, "Steps completed", done)
        row(g, "States kept", len(steps))
        if h.get("drop_substeps"):
            row(g, "- of a hinge's strength let go", int(h["drop_substeps"]))
        if h.get("arc_steps"):
            row(g, "Steps followed by arc length", int(h["arc_steps"]))
        cap = (h.get("capacity_points") or {}).get("peak")
        if cap:
            row(g, "Largest load factor", cap["lambda"])
            row(g, "Load factor at the end", last.get("lambda"))
    else:
        t = np.asarray(h.get("time") if h.get("time") is not None else [0.0], float)
        n, dt = int(asked.get("steps") or 0), float(asked.get("dt") or 0.0)
        row(g, "Asked", n * dt, "s")
        row(g, "Reached", why.get("time", float(t[-1])) if failed else float(t[-1]), "s")
        row(g, "Steps asked", n)
        row(g, "Time step", dt, "s")
        row(g, "States kept", len(t))
    g = "Solution"
    it = h.get("iterations") or []
    row(g, "Iterations", int(np.sum(it)) if len(it) else None)
    row(g, "Tolerance", h.get("tolerance"))
    row(g, "Unbalance at the end", why.get("residual") if failed and why.get("residual") is not None else h.get("unbalance"))
    row(g, "Increments halved, no balance", h.get("halvings"))
    row(g, "Steps halved for a hinge's change", h.get("halved"))
    e = h.get("energy_balance")
    if e:
        g = "Energy"
        row(g, "Input", e["external_work"] / fE, uE)
        row(g, "Strain and hysteretic", e["internal_work"] / fE, uE)
        row(g, "Damping", e["damping_work"] / fE, uE)
        row(g, "Kinetic at the end", e["kinetic"] / fE, uE)
        rel = e.get("relative_error")
        row(g, "Error, of the largest", None if rel is None else 100.0 * rel, "%")
    d = h.get("damping")
    if d and not static:
        g = "Damping"
        if d.get("alpha_m") or d.get("beta_k"):
            row(g, "Rayleigh, of the mass", d["alpha_m"], "1/s")
            row(g, "Rayleigh, of the stiffness", d["beta_k"], "s")
            row(g, "Stiffness", DAMPING_WORDS.get(d.get("stiffness"), d.get("stiffness")))
        elif d.get("modal_ratio"):
            row(g, "Modal", 100.0 * d["modal_ratio"], "%")
        elif d.get("modal_ratios") and any(d["modal_ratios"]):
            row(g, "Modal, largest", 100.0 * max(d["modal_ratios"]), "%")
        else:
            row(g, "Damping", "None")
        env, tot = h.get("envelope") or {}, h.get("base_total")
        for k, name in enumerate(("FX", "FY", "FZ")):
            if env.get("base_max") is None:
                continue
            a = max(abs(env["base_max"][k]), abs(env["base_min"][k])) / fF
            if a < 1e-9:
                continue
            row(g, f"Largest base {name}, structure", a, U.force)
            if tot:
                row(g, f"Largest base {name}, with the damping", max(abs(tot["max"][k]), abs(tot["min"][k])) / fF, U.force)
    f = h.get("fna")
    if f:
        g = "FNA vectors"
        row(g, "Vectors", f["n_vectors"])
        row(g, "- modes", f["n_eigen"])
        row(g, "- without mass (static)", f.get("n_static"))
        row(g, "Hinges", f.get("n_hinges"))
        row(g, "Links", f.get("n_links"))
        for k, v in (f.get("mass_share") or {}).items():
            row(g, f"Mass moved, {k}", 100.0 * v, "%")
    hs = results.hinge_results(case)
    if hs:
        g = "Hinges" if static else "Hinges (worst of the record)"
        row(g, "Number", len(hs))
        for key, names in (("State", ("A to B", "B to C", "C to D", "D to E", ">E")), ("Performance", ("<IO", "IO to LS", "LS to CP", ">CP"))):
            for v in names:
                c = sum(x[key] == v for x in hs)
                if c:
                    row(g, f"{'Status' if key == 'Performance' else key} {v}", c)
        for v in ("Exceeded, carries", "Lost"):
            c = sum(x.get("Strength") == v for x in hs)
            if c:
                row(g, f"Strength: {v.lower()}", c)
    return out
