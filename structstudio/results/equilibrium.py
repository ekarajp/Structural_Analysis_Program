"""The equilibrium page (the 60-item list of 2026-12-12, P-E): do the loads of a case and the
reactions of its supports sum to zero, and where does the mass of the model come from.

Equilibrium of a case
    ``Applied``       the loads of the case as the analysis applies them (joint loads, member
                      and area loads, acceleration loads): their resultant in the GLOBAL axes,
                      moments about the global origin (0, 0, 0)
    ``Joint supports``     the reactions of restraints, springs and grounded links
    ``Distributed supports`` the reaction of the soil under members (line springs) - reported
                      apart from the joints, counted once
    ``Difference``    Applied + Joint supports + Distributed supports: zero for a solution
                      in equilibrium; ``Limit`` is what is taken for zero

Only results that can be added up are checked: one static state.  A response spectrum (peaks
of modes), a time history (peaks at different instants), an envelope or SRSS combination have
no one state - they are said to be not checked, never summed.  With P-Delta the forces sum to
zero; the moments about the origin differ by the moments of the axial forces on the
displacements (that is the P-Delta effect) and are shown without a verdict.

Floors that only pass their load to the beams (load panels, membrane floors) are in the
``Applied`` row as the beams carry it: the totals are checked panel by panel (applied =
carried, :func:`panel_rows`); the moment of the load as carried against the load where it
lies is not an error and is not flagged.

Mass
    :func:`mass_sources` - the translational mass by where it comes from (the members' own,
    additional mass, joints, loads; frames / areas / joints apart) against the total of the
    mass matrix the dynamic analysis uses.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

COMPONENTS = ("FX", "FY", "FZ", "MX", "MY", "MZ")
REL = 1e-6  # the difference taken for zero: this share of the largest sum of the row's kind


def _resultant(asm, F: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """(FX .. MZ about the origin, sum of |force|, sum of |moment arm x force| + |moment|) of a
    full load vector (6 per node, global axes), SI."""
    am = asm.am
    n = am.n_nodes
    B = np.asarray(F[:6 * n], float).reshape(n, 6)
    xyz = np.array([nd.xyz for nd in am.nodes], float).reshape(n, 3)
    f, m = B[:, :3], B[:, 3:]
    arm = np.cross(xyz, f)
    tot = np.concatenate([f.sum(axis=0), (m + arm).sum(axis=0)])
    return tot, float(np.abs(f).sum()), float(np.abs(arm).sum() + np.abs(m).sum())


def summable(results, case: str) -> Tuple[bool, str]:
    """Can the results of ``case`` be added up into one state of equilibrium - and why not."""
    model = results.model
    if case in model.load_combinations:
        from ..model.loads import combo_kind
        combo = model.load_combinations[case]
        kind = combo_kind(getattr(combo, "type", "LinearAdd")) or "unknown"
        if kind != "linearadd":
            return False, f"{kind} combination: its values are not of one state"
        from ..model import ModelError
        try:
            items = results._combo(case).items
        except ModelError as exc:
            return False, str(exc)
        if not items:
            return False, "empty combination has no state"
        for it in items:
            ok, why = summable(results, it.name)
            if not ok:
                return False, f"{it.name}: {why}"
        return True, ""
    r = results.cases.get(case)
    if r is None:
        return False, "no results"
    if r.type == "Modal":
        return False, "modal case: mode shapes, no loads"
    if getattr(r, "spectrum_base", None) is not None or r.type == "ResponseSpectrum":
        return False, "response spectrum: peaks of the modes, not one state"
    if r.is_envelope or isinstance(r.history, dict):
        return False, "values of different steps or instants, not one state"
    lc = model.load_cases.get(case)
    if lc is None or not hasattr(lc, "loads") or not isinstance(getattr(lc, "loads", None), dict):
        return False, "the loads of this kind of case are not summed here"
    if r.type not in ("LinearStatic", "NonlinearStatic", "PDelta"):
        return False, f"{r.type}: not a single static state"
    return True, ""


def _second_order(results, case: str) -> bool:
    lc = results.model.load_cases.get(case)
    r = results.cases.get(case)
    return bool(getattr(lc, "stiffness_from", None)) or (r is not None and r.type == "PDelta")


def _applied_pattern(asm, pattern: str) -> Tuple[np.ndarray, float, float]:
    """The loads of one pattern as they lie on the structure: (resultant (6,) about the origin,
    sum of |force|, sum of |moment|), SI.  The members' loads are summed where they act, from
    the loads themselves - not from the members' nodal load vectors, which leave out what a
    member on soil passes to the soil along its length."""
    from ..engine.elements.frame import _load_resultant_left
    am = asm.am
    n = am.n_nodes
    sw = am.self_weight.get(pattern, 0.0)
    tot = np.zeros(6)
    fs = ms = 0.0
    for fe in asm.frames:
        loads = fe.element_loads(pattern, sw, am.gravity)
        if not loads:
            continue
        k = fe.kin
        F, M = np.zeros(3), np.zeros(3)
        for ld in loads:  # (about the station of end J; a load at end J itself counts)
            f, m = _load_resultant_left(ld, k.L, None)
            F += f
            M += m
        Fg = k.axes.T @ F
        Mg = k.axes.T @ M + np.cross(fe.xj + fe.el.offset_j, Fg)
        tot[:3] += Fg
        tot[3:] += Mg
        fs += float(np.abs(Fg).sum())
        ms += float(np.abs(Mg).sum())
    V = np.zeros(6 * n)
    for se in asm.shells:
        f = se.load_vector_global(pattern, sw)
        if np.any(f):
            V[asm._element_dofs(se.el.nodes)] += f
    for nid, vec in am.nodal_loads.get(pattern, {}).items():
        V[6 * nid:6 * nid + 6] += vec
    t, a, b = _resultant(asm, V)
    return tot + t, fs + a, ms + b


def _case_parts(results, case: str) -> Dict[str, np.ndarray]:
    """applied / joints / distributed (6,) SI and the scales, for one analysis case."""
    asm, am = results.engine.asm, results.am
    lc, r = results.model.load_cases[case], results.cases[case]
    applied = np.zeros(6)
    fs = ms = 0.0
    for pat, sf in lc.loads.items():
        if sf:
            t, a, b = _applied_pattern(asm, pat)
            applied += sf * t
            fs += abs(sf) * a
            ms += abs(sf) * b
    acc = getattr(lc, "acceleration_loads", None) or {}
    if acc:
        M = np.asarray(asm.mass_full(), float)
        F = np.zeros(6 * am.n_nodes)
        for d, factor in acc.items():
            F += (-M * asm.influence_vector_full(d) * factor * am.gravity)[:6 * am.n_nodes]
        t, a, b = _resultant(asm, F)
        applied += t
        fs += a
        ms += b
    joints = np.zeros(6)
    rs = rm = 0.0
    for nid, rv in r.reactions.items():
        x = np.asarray(am.nodes[nid].xyz, float)
        arm = np.cross(x, rv[:3])
        joints[:3] += rv[:3]
        joints[3:] += rv[3:] + arm
        rs += float(np.abs(rv[:3]).sum())
        rm += float(np.abs(arm).sum() + np.abs(rv[3:]).sum())
    dist = getattr(r, "distributed_reaction", None)
    has = dist is not None
    dist = np.zeros(6) if dist is None else np.asarray(dist, float)
    return {"applied": applied, "joints": joints, "distributed": dist,
            "scale": np.array([max(fs, rs + float(np.abs(dist[:3]).sum())),
                               max(ms, rm + float(np.abs(dist[3:]).sum()))]),
            "has_distributed": np.array([has]),
            "ground": np.array([any(nd.ground_disp.get(p) is not None and np.any(nd.ground_disp[p])
                                    for nd in am.nodes for p, sf in lc.loads.items() if sf)])}


def _parts(results, case: str) -> Dict[str, np.ndarray]:
    if case in results.model.load_combinations:
        out: Dict[str, np.ndarray] = {}
        for it in results._combo(case).items:
            p = _parts(results, it.name)
            for k, v in p.items():
                if k in ("has_distributed", "ground"):
                    out[k] = out.get(k, np.array([False])) | v
                elif k == "scale":
                    out[k] = out.get(k, 0.0) + abs(it.scale) * v
                else:
                    out[k] = out.get(k, 0.0) + it.scale * v
        return out
    return _case_parts(results, case)


def _active_patterns(results, case: str) -> set:
    """Patterns used by a nonzero term, including nested linear combinations."""
    if case in results.model.load_combinations:
        pats = set()
        for it in results._combo(case).items:
            if it.scale:
                pats.update(_active_patterns(results, it.name))
        return pats
    return {p for p, sf in results.model.load_cases[case].loads.items() if sf}


def equilibrium(results, case: str) -> dict:
    """The equilibrium of ``case`` (see the module text).  ``checked`` False with ``reason``
    when its results are not one state; else ``rows`` (label, six values in the model's
    units), ``difference``, ``limit`` (force, moment), ``ok`` and ``notes``."""
    U = results.U
    out = {"case": case, "components": COMPONENTS, "axes": "global",
           "reference": (0.0, 0.0, 0.0), "length_unit": U.shown("length"),
           "force_unit": U.shown("force"), "moment_unit": U.shown("moment"),
           "checked": False, "reason": "", "rows": [], "notes": []}
    ok, why = summable(results, case)
    if not ok:
        out["reason"] = why
        return out
    p = _parts(results, case)
    ff = results._force_factor()
    diff = p["applied"] + p["joints"] + p["distributed"]
    rows = [("Applied", p["applied"] * ff), ("Joint supports", p["joints"] * ff)]
    if bool(p["has_distributed"][0]):
        rows.append(("Distributed supports", p["distributed"] * ff))
    rows.append(("Difference", diff * ff))
    tiny = 1e-9  # N, N m: below any load
    lim = np.array([REL * p["scale"][0] + tiny, REL * p["scale"][1] + tiny])
    second = any(_second_order(results, n) for n in _leaves(results, case))
    force_ok = bool(np.all(np.abs(diff[:3]) <= lim[0]))
    moment_ok = bool(np.all(np.abs(diff[3:]) <= lim[1]))
    out.update(checked=True, rows=[(lab, [float(v) for v in vals]) for lab, vals in rows],
               difference=[float(v) for v in diff * ff],
               limit=(float(lim[0] * ff[0]), float(lim[1] * ff[3])),
               force_ok=force_ok, moment_ok=None if second else moment_ok,
               ok=force_ok and (second or moment_ok))
    if second:
        out["notes"].append("P-Delta: the moments differ by the axial forces on the displacements - not judged.")
    if bool(p["ground"][0]):
        out["notes"].append("Support movement: reactions without a load; they sum to zero.")
    active = _active_patterns(results, case)
    panels = [row for row in panel_rows(results) if row["Pattern"] in active]
    missing = [row for row in panels if not row["OK"]]
    out.update(panels_ok=not missing, missing_panels=missing, ok=out["ok"] and not missing)
    if missing:
        row = missing[0]
        amount = max(row["Missing"] + row["Excess"], abs(row["Applied"] - row["Carried"]))
        out["notes"].append(f"Load panels: {len(missing)} incomplete. {row['Panel']} / {row['Pattern']}: "
                            f"{amount:.6g} {out['force_unit']} unaccounted for before case factors.")
    elif panels:
        out["notes"].append("Load panels: the load is where the members carry it (see Load panels).")
    return out


def _leaves(results, case: str) -> List[str]:
    if case in results.model.load_combinations:
        out: List[str] = []
        for it in results._combo(case).items:
            out += _leaves(results, it.name)
        return out
    return [case]


def equilibrium_rows(results, case: str) -> List[dict]:
    """The page as table rows: Item, FX .. MZ, and a last row "Limit"."""
    e = equilibrium(results, case)
    if not e["checked"]:
        return [{"Case": case, "Item": "Not checked", "Note": e["reason"]}]
    rows = [{"Case": case, "Item": lab, **dict(zip(COMPONENTS, vals))} for lab, vals in e["rows"]]
    lf, lm = e["limit"]
    rows.append({"Case": case, "Item": "Limit", **{c: (lf if i < 3 else lm) for i, c in enumerate(COMPONENTS)}})
    if not e["panels_ok"]:
        rows.append({"Case": case, "Item": "Incomplete load transfer", "Note": e["notes"][-1]})
    return rows


def panel_rows(results) -> List[dict]:
    """Load panels and area loads passed to members: per panel and pattern the load applied
    and the load carried (a force, model units). OK requires complete coverage
    and conservation per load item before summation."""
    from ..mesh.panel_balance import panel_status
    rows = []
    for panel, per in (getattr(results.am, "panel_report", None) or {}).items():
        for pat, (app, car) in per.items():
            rows.append({"Panel": panel, "Pattern": pat, "Applied": float(app), "Carried": float(car),
                         **panel_status(results.am, panel, pat, app, car)})
    return rows


# --------------------------------------------------------------------------- mass
def default_mass_source(model) -> Optional[str]:
    return next((key for key, src in model.mass_sources.items() if src.is_default),
                next(iter(model.mass_sources), None))


def mass_sources(results, source: Optional[str] = None) -> dict:
    """The translational mass of the analysis model by source (rows: Source, From, X, Y, Z in
    the model's mass unit), their sum, the total of the assembled mass matrix and the
    difference.  X / Y are the lateral directions, Z the vertical one (global axes)."""
    asm, am = results.engine.asm, results.am
    U = results.U
    k = 1.0 / U.factor("mass")
    from ..engine.elements.frame import _load_resultant_left
    default = default_mass_source(results.model)
    name = source or default
    M = np.asarray(results.engine.mass_full_for(source), float)
    src = results.model.mass_sources.get(name)
    lat = bool(src.include_lateral if src else am.mass_lateral)
    ver = bool(src.include_vertical if src else am.mass_vertical)
    elements = bool(src.include_element_mass if src else am.mass_include_elements)
    additional = bool(src.include_added_mass if src else am.mass_include_added)
    patterns = src.load_patterns if src else am.mass_from_loads
    modal = [key for key, result in results.cases.items() if result.type == "Modal" and
             (getattr(results.model.load_cases.get(key), "mass_source", None) or default) == name]
    rows: List[dict] = []

    def add(source: str, where: str, m: float):
        if m:
            rows.append({"Source": source, "From": where, "X": m * lat * k, "Y": m * lat * k, "Z": m * ver * k})

    def tot(v) -> float:
        return float(np.sum(v))

    own = {"Frames": 0.0, "Areas": 0.0}
    extra = {"Frames": 0.0, "Areas": 0.0}
    for group, elems in (("Frames", asm.frames), ("Areas", asm.shells)):
        for e in elems:
            m = tot([np.mean(np.atleast_1d(x)) for x in e.lumped_mass()])
            a = float(getattr(e.el, "mass_added_share", 0.0))
            own[group] += (1.0 - a) * m
            extra[group] += a * m
    added_nodes = getattr(am, "area_node_mass_added", {}) or {}
    for nid, m in (getattr(am, "area_node_mass", {}) or {}).items():
        a = float(added_nodes.get(nid, 0.0))
        own["Areas"] += float(m) - a
        extra["Areas"] += a
    if elements:
        add("Self mass", "Frames", own["Frames"])
        add("Self mass", "Areas", own["Areas"])
        add("Self mass", "Links", tot([getattr(lk, "mass", 0.0) for lk in asm.links]))
    if additional:
        add("Additional mass", "Frames", extra["Frames"])
        add("Additional mass", "Areas", extra["Areas"])
        jm = np.array([np.asarray(nd.mass, float)[:3] for nd in am.nodes], float).reshape(-1, 3).sum(axis=0)
        if np.any(jm):
            rows.append({"Source": "Additional mass", "From": "Joints",
                         "X": float(jm[0]) * lat * k, "Y": float(jm[1]) * lat * k, "Z": float(jm[2]) * ver * k})
    n = am.n_nodes
    for pattern, mult in (patterns or {}).items():
        sw = am.self_weight.get(pattern, 0.0)
        fz = {"Frames": 0.0, "Areas": 0.0, "Joints": 0.0}
        for fe in asm.frames:
            loads = fe.element_loads(pattern, sw, am.gravity)
            # Independent check: integrate the original loads to end J without
            # assembling or condensing nodal forces. Count point loads at J too.
            for ld in loads:
                if ld.load_type == "Force" and ld.kind in ("point", "distributed"):
                    f, _ = _load_resultant_left(ld, fe.kin.L, None)
                    fz["Frames"] += float((fe.kin.axes.T @ f)[2])
        for se in asm.shells:
            f = np.asarray(se.load_vector_global(pattern, sw), float)
            if np.any(f):
                fz["Areas"] += float(f.reshape(-1, 6)[:, 2].sum())
        for nid, vec in am.nodal_loads.get(pattern, {}).items():
            if nid < n:
                fz["Joints"] += float(vec[2])
        for where, v in fz.items():
            add(f"Load {pattern} x {mult:g}", where, -v * mult / am.gravity)
    parts = np.array([[r["X"], r["Y"], r["Z"]] for r in rows], float).reshape(-1, 3).sum(axis=0)
    assembled = np.array([M[0:6 * n:6].sum(), M[1:6 * n:6].sum(), M[2:6 * n:6].sum()]) * k
    diff = parts - assembled
    lim = REL * max(float(np.abs(assembled).max()), float(np.abs(parts).max())) + 1e-12
    trans = M[:6 * n].reshape(n, 6)[:, :3]
    # Report negative net translational DOFs even if positive ones hide them
    # in the sum. Apply the modal solver's relative roundoff rule per axis.
    neg = np.argwhere(trans < -1e-9 * np.max(np.abs(trans), axis=0, initial=0.))
    negative = [{"node": am.nodes[i].point or str(i), "axis": "XYZ"[j],
                 "mass": float(trans[i, j] * k)} for i, j in neg]
    return {"name": name, "default": default, "modal_cases": modal, "negative": negative,
            "unit": U.shown("mass"), "axes": "global", "rows": rows,
            "sum": [float(v) for v in parts], "assembled": [float(v) for v in assembled],
            "difference": [float(v) for v in diff], "limit": float(lim),
            "ok": not negative and bool(np.all(np.abs(diff) <= lim)),
            "switches": {"Element self mass": elements,
                         "Additional mass": additional,
                         "Lateral": lat, "Vertical": ver}}


def mass_rows(results, source: Optional[str] = None) -> List[dict]:
    """:func:`mass_sources` as table rows, ending with Sum, Mass matrix and Difference."""
    return mass_table(mass_sources(results, source))


def mass_table(ms: dict) -> List[dict]:
    rows = [dict(r) for r in ms["rows"]]
    for lab, key in (("Sum", "sum"), ("Mass matrix", "assembled"), ("Difference", "difference")):
        v = ms[key]
        rows.append({"Source": lab, "From": "", "X": v[0], "Y": v[1], "Z": v[2]})
    return rows
