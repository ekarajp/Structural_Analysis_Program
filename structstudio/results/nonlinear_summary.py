"""What a nonlinear case was asked for and what it came to (23 Dec 2026, Codex P1-01, P1-02, P3-03): completion, solution, energy,
damping, the vectors of FNA and the hinges - rows (group, name, value, unit) for the summary window and its export."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

DAMPING_WORDS = {"initial": "K0 (initial stiffness)", "current": "KT (tangent stiffness)", "committed": "KT of the step before",
                 "mixed": "K0 and KT"}


def nonlinear_cases(results) -> List[str]:
    return [n for n, c in results.cases.items() if isinstance(c.history, dict) and c.history.get("asked")]


def _when(hi, lo, t_hi, t_lo, k):
    """The time of the larger of the two peaks of component k (None: not kept, results of before)."""
    if t_hi is None or t_lo is None:
        return None
    return float(t_hi[k] if abs(hi[k]) >= abs(lo[k]) else t_lo[k])


def series(results, case: str) -> List[Tuple[str, str, List[float]]]:
    """(23 Dec 2026, Codex's retest) A time history at its kept steps, for a check of one's own: [(name, unit, values)] - the
    ground, the base force in its parts, the energies and the motion of the highest joint kept (relative to the ground).  The
    structure's and the damping's base force together are minus the inertia force."""
    h, U = results._hist(case), results.U
    if h.get("kind") != "TimeHistory":
        return []
    fF, fL = U.factor("force"), U.factor("length")
    out = [("Time", "s", np.asarray(h["time"], float))]
    n = len(out[0][2])
    ag, br, bd = (None if h.get(k) is None else np.asarray(h[k], float) for k in ("ground_acceleration", "base_reaction", "base_damping"))
    for k, d in enumerate("XYZ"):
        if ag is not None and len(ag) == n and np.any(ag[:, k]):
            out.append((f"Ground acceleration {d}", f"{U.length}/s2", ag[:, k] / fL))
    for k, d in enumerate("XYZ"):
        if br is None or len(br) != n:
            continue
        damp = bd[:, k] if bd is not None and len(bd) == n else None
        if not np.any(np.abs(br[:, k]) > 1e-9 * fF) and (damp is None or not np.any(np.abs(damp) > 1e-9 * fF)):
            continue
        out.append((f"Base F{d}, structure", U.force, br[:, k] / fF))
        if damp is not None:
            out += [(f"Base F{d}, damping", U.force, damp / fF), (f"Base F{d}, with the damping", U.force, (br[:, k] + damp) / fF)]
    en = h.get("energies")
    if en is not None and len(en) == n:
        for k, name in enumerate(("Input", "Strain and hysteretic", "Damping", "Kinetic")):
            out.append((f"Energy, {name.lower()}", f"{U.force} {U.length}", np.asarray(en, float)[:, k] / fF / fL))
    mon = list(h.get("monitor_nodes") or [])
    names = {i: p for p, i in results.am.point_to_node.items()}
    tops = [i for i in mon if i in names]
    if tops:
        i = max(tops, key=lambda j: (float(results.am.nodes[j].xyz[2]), -j))
        k = mon.index(i)
        for key, q, u in (("displacements", "displacement", U.length), ("velocities", "velocity", f"{U.length}/s"),
                          ("accelerations", "acceleration", f"{U.length}/s2")):
            for c, d in enumerate("XYZ"):
                v = np.asarray(h[key], float)[:, k, c]
                if np.any(v):
                    out.append((f"Joint {names[i]} {d}, {q}", u, v / fL))
    return out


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
    gone = h.get("no_strength") if static else None
    row(g, "Result", "Stopped early" if failed else "Collapsed on the way" if gone else "Complete")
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
        if gone and gone.get("control") is not None and asked.get("control") == "displacement":
            row(g, "No strength from", gone["control"] / k, u)
        share = results.reached(case)
        row(g, "- of what was asked", None if share is None else round(100.0 * share, 4), "%")
        row(g, "Steps asked", n)
        done = min(int(why.get("step") or n) - 1, n) if failed and why else n if not failed else None
        row(g, "Steps completed", done)
        row(g, "States kept", len(steps))
        if h.get("drop_substeps"):
            row(g, "- of a hinge's strength let go", int(h["drop_substeps"]))
        if h.get("arc_steps"):
            row(g, "Steps followed by arc length", int(h["arc_steps"]))
        first = next((e for e in h.get("events") or [] if e["kind"] == "first yield"), None)  # (24 Dec 2026, Codex P1-3)
        if first and first.get("before"):
            row(g, "First yield", "In the case it goes on from")
        elif first:
            hs = first["hinges"]
            row(g, "First yield, hinge", ", ".join(f"{x['frame']} ({x['name']}, {x['end']})" for x in hs[:3])
                + (f" +{len(hs) - 3} more" if len(hs) > 3 else ""))
            row(g, "- load factor", first["lambda"])
            dof = str(h.get("control_dof") or "UX").upper()
            if first.get("control") is not None:
                row(g, f"- {dof} of {h.get('monitored_point')}", first["control"] / (fL if dof.startswith("U") else 1.0),
                    U.length if dof.startswith("U") else "rad")
            k = ("UX", "UY", "UZ", "RX", "RY", "RZ").index(dof)
            row(g, "- base force" if k < 3 else f"- base moment {'MX MY MZ'.split()[k - 3]}, about the origin",
                -first["base_reaction"][k] / (fF if k < 3 else fF * fL), U.force if k < 3 else U.label("moment"))
        cap = (h.get("capacity_points") or {}).get("peak")
        if cap:
            on = float(h.get("load_on_at_start") or 0.0)
            row(g, "Largest load factor", cap["lambda"] + on)
            row(g, "Load factor at the end", None if last.get("lambda") is None else last["lambda"] + on)
            if on:
                row(g, "- of it on when the case starts", on)
    else:
        t = np.asarray(h.get("time") if h.get("time") is not None else [0.0], float)
        n, dt = int(asked.get("steps") or 0), float(asked.get("dt") or 0.0)
        row(g, "Asked", n * dt, "s")
        row(g, "Reached", why.get("time", float(t[-1])) if failed else float(t[-1]), "s")
        share = results.reached(case)
        row(g, "- of what was asked", None if share is None else round(100.0 * share, 4), "%")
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
            # (23 Dec 2026, Codex's retest) each with its time, and beside it the largest of the steps kept: a series read or
            # exported holds those only, the peak may lie between two of them or within a step
            kept, bd = np.asarray(h.get("base_reaction") if h.get("base_reaction") is not None else []), h.get("base_damping")
            kept = kept[:, k] if kept.ndim == 2 and len(kept) else None
            row(g, f"Largest base {name}, structure", a, U.force)
            row(g, f"Largest base {name}, structure: time", _when(env["base_max"], env["base_min"], env.get("base_t_max"), env.get("base_t_min"), k), "s")
            row(g, f"Largest base {name}, structure: of the steps kept", None if kept is None else float(np.abs(kept).max()) / fF, U.force)
            c = h.get("base_damping_peaks")
            if c and max(abs(c["max"][k]), abs(c["min"][k])) > 0:
                row(g, f"Largest base {name}, damping", max(abs(c["max"][k]), abs(c["min"][k])) / fF, U.force)
                row(g, f"Largest base {name}, damping: time", _when(c["max"], c["min"], c["t_max"], c["t_min"], k), "s")
            if tot:
                row(g, f"Largest base {name}, with the damping", max(abs(tot["max"][k]), abs(tot["min"][k])) / fF, U.force)
                row(g, f"Largest base {name}, with the damping: time", _when(tot["max"], tot["min"], tot.get("t_max"), tot.get("t_min"), k), "s")
                if kept is not None and bd is not None and len(bd) == len(kept):
                    row(g, f"Largest base {name}, with the damping: of the steps kept", float(np.abs(kept + np.asarray(bd)[:, k]).max()) / fF, U.force)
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
        oob = f.get("out_of_balance")
        row(g, "Forces out of balance, of the largest", None if oob is None else 100.0 * oob, "%")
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
