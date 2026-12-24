"""High-level API: the boundary used by the CLI, the desktop app and agents."""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from ..engine import Engine
from ..engine.kernel import Kernel
from ..mesh import MeshOptions, build_analysis_model
from ..model import Model, ModelError
from ..results import Results


def analyze(model: Model, cases: Optional[Iterable[str]] = None, kernel: Optional[Kernel] = None,
            mesh_options: Optional[MeshOptions] = None, progress=None) -> Results:
    """Mesh the model, run the requested (default: all) load cases and return
    a :class:`~structstudio.results.Results` object in the model's units.

    ``progress(percent, message)`` is called as the analysis goes.  Problems
    are reported as :class:`~structstudio.diagnostics.Issue` objects naming the
    object and where it is: ``results.issues`` (warnings / notes), or an
    :class:`~structstudio.diagnostics.AnalysisError` (its ``issues``) when the
    analysis cannot run (an unstable structure, a bad element...)."""
    from .. import diagnostics as dg

    def report(pct, msg):
        if progress is not None:
            progress(float(min(max(pct, 0.0), 100.0)), msg)

    # A rejected case can itself cause UNKNOWN_CASE / NO_LOAD_CASES.
    # Report the actionable source error first, also for explicit case lists.
    if getattr(model, "import_issues", None):
        issues = [dg.Issue("error", f"{e.code}: {e.message}") for e in model.validate()
                  if e.code == "IMPORT_INCOMPLETE"]
        if issues:
            raise dg.AnalysisError(issues, "IMPORT_INCOMPLETE")
    if cases is not None:  # (an iterator is read once: the mesh check and the run take the same names)
        cases = [cases] if isinstance(cases, str) else list(cases)
        unknown = [c for c in cases if c not in model.load_cases]
        if unknown:
            raise dg.AnalysisError([dg.Issue("error", f"There is no load case '{c}'",
                                             hint="Check the name (Define > Load Cases)") for c in unknown[:20]],
                                   "UNKNOWN_CASE")
    report(0, "Preparing the analysis model")
    springs = any(any(p.springs) or any(p.rotational_springs) or p.spring_property for p in model.points.values())
    if not model.frames and not model.areas and not getattr(model, "links", None) and not springs:
        raise dg.AnalysisError([dg.Issue("error", "The model has no frames, areas, links or "
                                         "joint springs: there is nothing to analyse")], "EMPTY_MODEL")
    if not model.load_cases:
        raise dg.AnalysisError([dg.Issue("error", "The model has no load cases: define one in "
                                         "Define > Load Cases")], "NO_LOAD_CASES")
    # NaN / infinity in any input (coordinates, loads, springs, masses, properties)
    # is refused here, before meshing, rather than surfacing later as an
    # "unstable" or garbage solution (audit G01).
    errs = model.validate()
    bad = [e for e in errs if str(e.code).startswith("NONFINITE")]
    if bad:
        raise dg.AnalysisError([dg.Issue("error", e.message, hint="Enter a finite number for this value")
                                for e in bad[:20]], "NONFINITE_INPUT")
    bad = [e for e in errs if e.code == "INVALID_SHELL_TYPE"]
    if bad:  # (a misspelt shell type must not be analysed as another one)
        raise dg.AnalysisError([dg.Issue("error", e.message, hint="Choose the model type from the list")
                                for e in bad[:20]], "INVALID_SHELL_TYPE")
    fine_note = None
    o = model.options
    if mesh_options is None and getattr(o, "use_fine_mesh", False) and getattr(o, "fine_mesh_factor", None):
        f = min(1.0, float(o.fine_mesh_factor))  # never coarser than the automatic mesh
        mesh_options = MeshOptions(size_factor=f, refine_check=False, area_fine=False)
        fine_note = (f"Fine mesh from Analyze > Check Mesh: automatic element size x {f:g}"
                     + ("" if o.fine_mesh_signature == mesh_signature(model) else
                        " - the model has changed since the check: run Check Mesh again to confirm it"))
    try:
        am = _mesh(model, mesh_options, report)
    except dg.AnalysisError:
        raise
    except MemoryError as exc:
        raise _out_of_memory(model, None, exc) from exc
    except (ModelError, ValueError) as exc:
        raise dg.AnalysisError(_located(model, dg.explain(model, None, exc)), getattr(exc, "code", "MESH_ERROR")) from exc
    am = _refine_until_converged(model, am, mesh_options, kernel, cases, report)
    if fine_note:
        (am.info if "changed" not in fine_note else am.warnings).append(fine_note)
    s = am.summary()
    report(35, f"Mesh: {s['nodes']} nodes, {s['frame_elements']} frame and {s['shell_elements']} shell elements")
    if s["shell_elements"] >= LARGE_MODEL_SHELLS:
        report(35.5, f"Large analysis model: about {6 * s['nodes']:,} equations - this can take long and needs "
                     f"a lot of memory")
        am.info.append(f"Large analysis model: {s['shell_elements']:,} shell elements, about {6 * s['nodes']:,} "
                       f"equations - the solution needs a lot of memory and time.  " + _size_hint(model, am))
    report(36, "Checking connections and loads")
    issues = dg.pre_checks(model, am)
    if any(i.severity == "error" for i in issues):
        raise dg.AnalysisError(_located(model, issues), "UNSTABLE_STRUCTURE")
    engine = None
    try:
        report(38, "Building element matrices")
        engine = getattr(am, "_engine", None)  # from the mesh check: matrices already built
        if engine is not None:
            del am._engine
        else:
            engine = Engine(model, am, kernel)
        names = list(cases) if cases else None

        def case_progress(k, n, name):
            if name:
                report(42 + 55 * k / max(n, 1), f"Solving load case {name} ({k + 1}/{n})")
        def live(x, n, text):  # (inside a nonlinear case: a line that replaces the last one)
            report(42 + 55 * x / max(n, 1), text)
        case_results = engine.run(names, progress=case_progress, live=live if progress is not None else None)
    except MemoryError as exc:
        raise _out_of_memory(model, am, exc) from exc
    except (ModelError, ValueError, ArithmeticError) as exc:
        asm = getattr(engine, "asm", None)
        fac = getattr(engine, "_factor", None)
        if getattr(exc, "code", "") == "NONCONVERGENCE" and any(s.ways for s in am.supports):
            issues = issues + [dg.Issue("info", "The model stands on one-way springs: where too few stay in contact it lifts off, "
                                        "slides or turns over, and no equilibrium exists",
                                        hint="Apply the permanent loads first (Start from case) and check the supports")]
        raise dg.AnalysisError(_located(model, issues + dg.explain(model, am, exc, asm, fac)),
                               getattr(exc, "code", "ANALYSIS_ERROR")) from exc
    report(98, "Collecting results")
    res = Results(model, am, case_results, engine)
    extra = dg.from_warnings(model, am.warnings)
    for name, r in case_results.items():
        extra += [dg.Issue("warning", f"{name}: {w}") for w in getattr(r, "warnings", [])]
    extra += dg.runaway(model, am, case_results)
    extra += _spring_notes(model, am, res)
    for name in model.load_combinations:  # (24 Dec 2026, Codex P2-02: a design made from a part of a load)
        part = res.partial(name)
        if part:
            extra.append(dg.Issue("warning", f"Combination {name} holds results of a part of a case - "
                                  + "; ".join(f"{c} {t}" for c, t in part.items()) + ": not for design"))
    extra += [dg.Issue("error", t) for t in getattr(engine, "not_run", {}).values()]
    extra += [dg.Issue("info", t) for t in getattr(am, "info", [])]
    from ..engine import kernel as _k
    solver = f"Equation solver: {_k.describe(engine.kernel)}"
    if _k.KERNEL_NOTE and getattr(engine.kernel, "name", "") == "scipy":
        solver += f" - {_k.KERNEL_NOTE}"
    extra.append(dg.Issue("info", solver))
    res.issues = _located(model, issues + extra)
    report(100, "Analysis complete")
    return res


def _spring_notes(model, am, res) -> list:
    """(24 Dec 2026) One-way springs in the linear cases just run: they act both ways there - where one is pulled the way
    it cannot act, the result is not the structure's.  In the combinations of linear cases too: contact depends on
    the whole load, not on each case."""
    from .. import diagnostics as dg
    from ..engine.springs import SpringRows, wrong_way
    from ..model.loads import combo_kind
    from ..model.springs import case_limits
    out = [dg.Issue("info", text) for sev, _c, text in case_limits(model) if sev == "info"]
    if not any(s.ways for s in am.supports):
        return out
    rows, bad = SpringRows(am), []
    linear = [n for n, r in res.cases.items() if r.type in ("LinearStatic", "PDelta") and not r.diagnostics.get("nonlinear")]
    sums = {}
    for n in linear:
        F = rows.linear(res.cases[n].displacements, rows.ground_of(res._case_loads(n)))
        sums[n] = F
        k, of = wrong_way(rows, F)
        if k:
            bad.append((n, k, of))
    combos = []
    for n, c in model.load_combinations.items():
        items = [it for it in c.items]
        if combo_kind(c.type) == "linearadd" and items and all(not it.is_combo and it.name in sums for it in items):
            k, of = wrong_way(rows, sum(it.scale * sums[it.name] for it in items))
            combos.append((n, k, of))
    if combos:  # (what the user reads: the combinations; the cases they are made of only when none is formed of them)
        inside = {it.name for c in model.load_combinations.values() for it in c.items}
        bad = [b for b in bad if b[0] not in inside] + [c for c in combos if c[1]]
    if bad:
        out.append(dg.Issue("warning", "Springs that act one-way are pulled the way they cannot act in linear results: "
                            + ", ".join(f"{n} ({k} of {of} joints)" for n, k, of in bad[:6]) + (" ..." if len(bad) > 6 else "")
                            + " - not the real forces. Use a Nonlinear Static case with those loads",
                            hint="Define > Load Cases: Nonlinear Static"))
    return out


def _folded(am) -> list:
    """The shell elements whose shape is folded (a corner pushed in: no stiffness can be worked out)."""
    import numpy as np
    if not am.shells:
        return []
    P = np.array([n.xyz for n in am.nodes], float)[np.array([s.nodes for s in am.shells], int)]  # (n, 4, 3)
    nrm = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    bad = np.zeros(len(P), bool)
    g = 1.0 / 3.0 ** 0.5
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        a = 0.25 * ((1 - eta) * (P[:, 1] - P[:, 0]) + (1 + eta) * (P[:, 2] - P[:, 3]))
        b = 0.25 * ((1 - xi) * (P[:, 3] - P[:, 0]) + (1 + xi) * (P[:, 2] - P[:, 1]))
        bad |= np.einsum("ij,ij->i", np.cross(a, b), nrm) <= 0.0
    return [am.shells[k] for k in np.where(bad)[0]]


def _mesh(model, mesh_options, report):
    """The analysis model.  Two mesh lines a little more than the merge tolerance apart (a beam and its
    real axis, the face of a column and a skew beam) can fold an element between them, and the
    analysis stopped ("non-positive Jacobian"): meshed again with another tolerance (a smaller one first: it moves nothing), and said."""
    def build(note=""):
        return build_analysis_model(model, mesh_options, progress=lambda f, msg: report(2 + 23 * f, msg + note))
    am = build()
    folded = _folded(am)
    if not folded:
        return am
    o = model.options
    tol, first = o.merge_tolerance, am
    try:
        for k in (0.5, 0.2, 0.1, 0.05, 2.0, 3.0, 5.0):
            o.merge_tolerance = k * tol
            try:
                am = build(f" (merge tolerance {k:g} times)")
            except (ModelError, ValueError):
                continue
            if not _folded(am):
                am.info.append(f"Mesh of {folded[0].object}: two lines almost on each other there - joints and lines "
                               f"merged within {k * tol:.4g} {model.units.label('length')} instead of {tol:.4g} "
                               "(Options > Tolerances)")
                return am
    finally:
        o.merge_tolerance = tol
    return first


# A note in the analysis log from this many shell elements: what makes the model large
LARGE_MODEL_SHELLS = 150_000


def _size_hint(model, am) -> str:
    """What the user can change when the analysis model is very large."""
    tips = []
    if am is not None and getattr(am, "bodies", None) and model.options.slab_column_rigid_zone:
        tips.append("turn off 'Slabs: rigid zone over columns' in Analyze > Analysis Model Defaults (each column "
                    "gets a fine graded mesh in every slab it meets, whatever the maximum mesh size; without it the "
                    "slab-column joints are more flexible and the results change)")
    tips.append("use a larger maximum mesh size (Analyze > Automatic Mesh Settings)")
    tips.append("model floors that only spread load as membranes with a rigid diaphragm")
    return ("Without changing the model: close other programs (and other open models) to free memory, then run "
            "again. To make the model smaller: " + "; or ".join(tips) + ".")


def _out_of_memory(model, am, exc=None):
    from .. import diagnostics as dg
    if am is not None:
        s = am.summary()
        size = (f" ({s['nodes']} nodes, {s['frame_elements']} frame and {s['shell_elements']} shell elements - "
                f"about {6 * s['nodes']:,} equations)")
    else:
        size = " (while the mesh was being made)"
    why = str(exc) if exc is not None and str(exc) and "PARDISO" not in str(exc) else ""
    return dg.AnalysisError([dg.Issue("error", "The analysis model is too large for the memory of this computer" + size
                                      + (f": {why}" if why else ""),
                                      hint=_size_hint(model, am))], "OUT_OF_MEMORY")


def mesh_signature(model) -> str:
    """Fingerprint of what Check Mesh depends on: the geometry, how each floor / wall / frame is
    meshed and joined (sizes of its own, divisions, releases, end zones), the sections and
    materials, the supports, the mesh options, and the linear static cases with their loads
    (the estimate is of their deflections).  In SI, rounded, so that a change of units is not a
    change."""
    import hashlib
    import json
    from ..model.base import convert_dataclass, to_dict
    from ..units import SI
    units = model.units
    k = units.factor("length")
    pts = model.points
    # (rounded, a hair above the value: a round number that sits exactly between two rounded ones
    # - 1.2345 m to the millimetre - must not fall either way after a change of units and back)
    r = lambda xyz: [round(float(v) * k + 1e-9, 3) for v in xyz]  # noqa: E731
    ln = lambda v: None if v is None else round(float(v) * k + 1e-10, 6)  # noqa: E731

    def rounded(v):
        if isinstance(v, float):
            return float(f"{v * (1 + 1e-11):.9g}")
        if isinstance(v, dict):
            return {str(q): rounded(x) for q, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [rounded(x) for x in v]
        return v

    def si(obj):
        import dataclasses as _dc
        if _dc.is_dataclass(obj) and not isinstance(obj, type):
            return rounded(to_dict(convert_dataclass(obj, units, SI)))
        if isinstance(obj, dict):
            return {str(q): si(x) for q, x in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [si(x) for x in obj]
        return rounded(obj)

    o = model.options
    static = {n: c for n, c in model.load_cases.items() if type(c).__name__ == "LinearStaticCase"}
    data = {
        "areas": sorted([a.name, a.type, [r(pts[q].xyz) for q in a.points], a.section, round(float(a.angle or 0.0), 6),
                         rounded(list(a.modifiers or ())), rounded(si(a.lateral_modifiers)), bool(a.auto_mesh),
                         a.mesh_type, ln(a.max_mesh_size), rounded(si(a.mesh_divisions)), rounded(si(a.edge_releases)),
                         a.spring is not None and bool(a.spring), a.diaphragm]
                        + ([a.spring_property] if a.spring_property else []) for a in model.areas.values()),
        "frames": sorted([f.name, r(pts[f.point_i].xyz), r(pts[f.point_j].xyz), f.section, f.type,
                          round(float(f.angle or 0.0), 6), rounded(si(f.releases_i)), rounded(si(f.releases_j)),
                          ln(f.end_offset_i), ln(f.end_offset_j), f.rigid_factor, f.auto_end_offsets,
                          bool(f.offsets_in_analysis), rounded(si(f.modifiers)), bool(f.auto_mesh),
                          bool(f.mesh_at_intersections), bool(f.mesh_at_floor)] for f in model.frames.values()),
        "supports": sorted([p.name, list(p.restraints), any(p.springs or ()), any(p.rotational_springs or ()),
                            rounded(si(p.local_axes))] for p in pts.values()
                           if any(p.restraints) or any(p.springs or ()) or any(p.rotational_springs or ())),
        "diaphragms": sorted([p.name, p.diaphragm] for p in pts.values() if p.diaphragm),
        "mesh": [ln(o.floor_mesh_max_size), ln(o.wall_mesh_max_size), ln(o.merge_tolerance),
                 bool(o.slab_column_rigid_zone), bool(o.frame_auto_end_offsets), o.rigid_zone_factor_concrete,
                 o.rigid_zone_factor_steel, o.rigid_zone_factor_other, o.mesh_refine_tolerance],
        "definitions": {t: {n: si(v) for n, v in sorted(getattr(model, t).items())}
                        for t in ("materials", "frame_sections", "shell_sections", "line_springs", "diaphragms")},
        "cases": {n: si(c) for n, c in sorted(static.items())},
        "patterns": {n: si(v) for n, v in sorted(model.load_patterns.items())},
        "loads": [[t, x.name, si(x.loads)] for t in ("points", "frames", "areas")
                  for x in getattr(model, t).values() if x.loads],
        "panel_loads": si(model.panel_loads),
    }
    held = {t: sorted([x.name, x.spring_property] for x in getattr(model, t).values() if x.spring_property)
            for t in ("points", "frames", "areas")}
    if any(held.values()):  # (24 Dec 2026; only when there are any: the checks already kept in files stand)
        data["spring_properties"] = [held] + [
            {n: si(v) for n, v in sorted(getattr(model, t).items())}
            for t in ("point_spring_properties", "line_spring_properties", "area_spring_properties", "link_properties")]
    from ..mesh import area_mesh as _am
    if _am.AUTO_RULE != "fine":  # the automatic size rule (a check made with another rule is out of date)
        data["auto"] = [_am.AUTO_RULE, _am.DEFAULT_MAX_SIZE]
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _mesh_percent(value: float, limit: float) -> str:
    """Format an error already in percent without masking a near-limit result."""
    label = f"{value:.2f}"
    rounded = float(label)
    changes_side = (rounded - limit) * (value - limit) <= 0 and rounded != value
    if (value and not rounded) or changes_side:
        return f"{value:.6g}" if f"{value:.6g}" != f"{limit:g}" else str(value)
    return label


def check_mesh(model: Model, kernel: Optional[Kernel] = None, progress=None) -> dict:
    """Analyze > Check Mesh: find the fine mesh of the automatically meshed floors and
    walls once (h-convergence of the largest slab / wall deflection of the linear static
    cases; see :func:`_refine_until_converged`).  Returns ``factor`` (the automatic
    element size x factor, at most 1 - never coarser than the automatic mesh), whether the
    estimate met the allowed error, the levels solved and a text for the user."""
    import dataclasses

    def report(pct, msg):
        if progress is not None:
            progress(float(min(max(pct, 0.0), 100.0)), msg)
    o = model.options
    opts = MeshOptions(refine_check=True, area_fine=False, refine_tolerance=float(getattr(o, "mesh_refine_tolerance", 0.02)))
    report(0, "Preparing the analysis model")
    am = build_analysis_model(model, opts, progress=lambda f, msg: report(2 + 20 * f, msg))

    def no_result(status, why):
        text = ("Check Mesh: not applicable - " if status == "not_applicable" else "Check Mesh failed - ") + why
        report(100, text)
        return {"status": status, "factor": None, "converged": False, "levels": [], "error": None, "reason": why,
                "text": text, "signature": mesh_signature(model), "size_min": None, "size_max": None}
    if not am.auto_sizes or not am.shells:
        return no_result("not_applicable", "no automatically meshed floors / walls: nothing to refine (the mesh sizes are set)")
    am = _refine_until_converged(model, am, opts, kernel, None,
                                 lambda pct, msg: report(min(95.0, 25 + (pct - 26) * 6), msg))
    chk = getattr(am, "mesh_check", None) or {"status": "failed", "reason": "the check returned nothing"}
    status = chk.get("status", "failed")
    if status in ("not_applicable", "failed"):
        return no_result(status, chk.get("reason") or "no reason was recorded")
    levels = chk["levels"]
    factor = min(1.0, float(levels[-1][0]))
    k = model.units.factor("length")  # (the mesher's sizes are in metres)
    sizes = sorted({float(v) / k for v in am.auto_sizes.values()})
    size_txt = f"{sizes[0]:.4g}" + (f"-{sizes[-1]:.4g}" if len(sizes) > 1 else "") + f" {model.units.length}"
    err = float(chk["estimated_error"])
    ok = status == "converged"
    step = "h" if factor >= 1.0 else f"h/{round(1 / factor):d}"
    text = (f"Fine mesh: {step} = element size {size_txt}, {len(am.shells)} shell elements; estimated error of the "
            f"largest deflection {_mesh_percent(100 * err, 100 * opts.refine_tolerance)} % (allowed {100 * opts.refine_tolerance:g} %)"
            + ("" if ok else " - not reached" + (" (stopped at the 12,000 element limit)" if chk.get("capped") else "")
               + (f" ({chk['reason']})" if chk.get("reason") else "")))
    report(100, text)
    return {"status": status, "factor": factor, "converged": ok, "levels": levels, "error": err, "text": text,
            "reason": chk.get("reason", ""), "signature": mesh_signature(model),
            "size_min": float(sizes[0]), "size_max": float(sizes[-1])}


def _shell_peak(model, am, res) -> dict:
    """Largest translation of the nodes of automatically meshed shells, per case."""
    nodes = sorted({n for a in am.auto_sizes for e in am.object_to_shells.get(a, ())
                    for n in am.shells[e].nodes})
    out = {}
    for name, r in res.items():
        if nodes and r.displacements is not None and len(r.displacements):
            out[name] = float(np.max(np.linalg.norm(r.displacements[nodes, :3], axis=1)))
    return out


def _refine_until_converged(model, am, mesh_options, kernel, cases, report):
    """Mesh refinement check (h-convergence) of the automatically meshed shells.

    The linear static cases are solved on the automatic mesh (size h) and on
    meshes twice and four times as coarse (2h, 4h: a quarter and a sixteenth of
    the elements - cheap).  From the three largest shell displacements of each
    case the observed order of convergence p = log2(|u4h - u2h| / |u2h - uh|)
    and the error left at h, |u2h - uh| / (2^p - 1), are estimated
    (Richardson).  No assumed order: near column joints and point loads plates
    converge slower than O(h^2).  When the three values do not approach a limit
    the error is taken as the whole last change.  While the estimate is above
    ``refine_tolerance`` the size is halved (at most ``refine_levels`` times,
    never past ``refine_max_shells`` elements) and the last three meshes are used
    again.  The finest mesh solved is kept; the outcome goes to ``am.mesh_check``
    and to the analysis notes / warnings."""
    import dataclasses
    import math as _m
    if mesh_options is None:  # Analyze > Analysis Model Defaults
        o = model.options
        opts = MeshOptions(refine_check=bool(getattr(o, "mesh_refine_check", False)),
                           refine_tolerance=float(getattr(o, "mesh_refine_tolerance", 0.02)))
    else:
        opts = mesh_options
    if not (opts.refine_check and am.auto_sizes and am.shells):
        return am
    names = [n for n in (list(cases) if cases else list(model.load_cases))
             if type(model.load_cases[n]).__name__ == "LinearStaticCase"]

    def without(status, why, warn):
        """No estimate: said so (never 'converged' or an error of 0 % from nothing compared)."""
        am.mesh_check = {"status": status, "reason": why, "converged": False, "levels": [],
                         "estimated_error": None, "order": None, "tolerance": opts.refine_tolerance, "capped": False}
        (am.warnings if warn else am.info).append(
            ("Mesh check could not be made: " if status == "failed" else "Mesh check not made: ") + why)
        return am
    if not names:
        return without("not_applicable", "there is no linear static load case"
                       + (" among the cases asked for" if cases else "")
                       + " (the check compares the deflections of linear static cases)", False)

    engines = {}

    def solve(a):
        eng = Engine(model, a, kernel)
        eng.displacements_only = True  # no stress resultants: only the deflections are compared
        out = _shell_peak(model, a, eng.run(names))
        engines.clear()  # keep only the latest (finest) one: its matrices serve the analysis proper
        engines[id(a)] = eng
        return out

    def estimate(seq):
        """(relative error at the finest, observed order or None) from the last
        two or three solutions (coarse -> fine)."""
        worst, order = None, None
        for c in seq[-1]:
            vals = [s[c] for s in seq[-3:] if c in s]
            if len(vals) < 2 or not all(_m.isfinite(v) for v in vals) or abs(vals[-1]) <= 1e-12:
                continue  # (nothing to compare for this case)
            d2 = abs(vals[-1] - vals[-2])
            p = None
            if len(vals) == 3:
                d1 = abs(vals[-2] - vals[-3])
                if d2 <= 1e-9 * abs(vals[-1]):
                    p, err = 4.0, 0.0
                elif d1 > d2:
                    p = min(max(_m.log2(d1 / d2), 0.5), 4.0)
                    err = d2 / (2 ** p - 1)
                else:
                    err = d2  # not settling: the whole last change
            else:
                err = d2  # order unknown: the whole last change
            rel = err / abs(vals[-1])
            if worst is None or rel >= worst:
                worst = rel
                order = p
        return worst, order  # (None: no case had two meshes with a deflection to compare)

    def said(exc):
        """One line of why a mesh of the check could not be made or solved."""
        issues = getattr(exc, "issues", None)
        text = "; ".join(str(getattr(i, "message", i)) for i in list(issues)[:2]) if issues else str(exc)
        if isinstance(exc, MemoryError):
            text = "not enough memory" + (f" ({text})" if text else "")
        text = " ".join((text or type(exc).__name__).split())
        return text if len(text) <= 300 else text[:297] + "..."

    factor = opts.size_factor
    seq, levels = [], []
    step = "the automatic mesh (h)"
    try:
        for k, f in enumerate((4 * factor, 2 * factor)):
            report(26 + 2 * k, f"Mesh refinement check: coarser mesh ({round(f / factor):d}h)")
            step = f"the coarser mesh {round(f / factor):d}h"
            try:
                a = build_analysis_model(model, dataclasses.replace(opts, size_factor=f))
                seq.append(solve(a))
                levels.append((f, len(a.shells)))
            except Exception:
                if f == 2 * factor:
                    raise
        report(30, "Mesh refinement check: automatic mesh (h)")
        step = "the automatic mesh (h)"
        seq.append(solve(am))
        levels.append((factor, len(am.shells)))
    except Exception as exc:  # (the analysis proper reports the problem itself, if it is the model's)
        engines.clear()
        return without("failed", f"{step} could not be solved: {said(exc)}", True)
    est, order = estimate(seq)
    if est is None:
        engines.clear()
        return without("not_applicable", "no linear static case moves an automatically meshed floor / wall "
                                         "(nothing to compare between the meshes)", False)
    best, capped, stopped = am, False, ""
    for k in range(max(opts.refine_levels, 0)):
        if est <= opts.refine_tolerance:
            break
        factor /= 2
        report(32 + 3 * k, f"Mesh refinement check: element size h/{round(opts.size_factor / factor):d}")
        try:
            fine = build_analysis_model(model, dataclasses.replace(opts, size_factor=factor))
        except Exception as exc:
            stopped = f"the mesh h/{round(opts.size_factor / factor):d} could not be made: {said(exc)}"
            break
        if len(fine.shells) > opts.refine_max_shells:
            capped = True
            break
        try:
            seq.append(solve(fine))
        except Exception as exc:
            seq = seq[:len(levels)]
            stopped = f"the mesh h/{round(opts.size_factor / factor):d} could not be solved: {said(exc)}"
            break
        nxt = estimate(seq)[0]
        if nxt is None:
            seq.pop()
            stopped = f"the mesh h/{round(opts.size_factor / factor):d} gave nothing to compare"
            break
        best = fine
        levels.append((factor, len(fine.shells)))
        est, order = estimate(seq)
    ok = est <= opts.refine_tolerance
    eng = engines.get(id(best))
    if eng is not None:  # the element matrices and the factorised stiffness of the mesh kept
        eng.displacements_only = False
        eng.results = {}
        best._engine = eng
    best.mesh_check = {"status": "converged" if ok else "not_reached", "reason": stopped,
                       "levels": levels, "estimated_error": est, "order": order, "converged": ok,
                       "tolerance": opts.refine_tolerance, "capped": capped}
    sizes = sorted(set(best.auto_sizes.values()))  # (the mesher's sizes: metres)
    size_txt = f"{sizes[0]:g}" + (f"-{sizes[-1]:g}" if len(sizes) > 1 else "") + " m"
    p_txt = f"observed order {order:.1f}" if order is not None else "order not established - error taken as the last change"
    if ok:
        best.info.append(f"Mesh check: automatic shell mesh {size_txt} ({len(best.shells)} shells), estimated "
                         f"error of the largest shell displacement {_mesh_percent(100 * est, 100 * opts.refine_tolerance)} % (limit "
                         f"{100 * opts.refine_tolerance:g} %, {p_txt})")
    else:
        why = (f" (not refined further: more than {opts.refine_max_shells} elements)" if capped
               else f" (not refined further: {stopped})" if stopped else "")
        best.warnings.append(f"Mesh check: estimated mesh error of the largest shell displacement is still "
                             f"{100 * est:.1f} % with the automatic mesh {size_txt} ({len(best.shells)} shells, "
                             f"{p_txt}){why} - set a smaller mesh size")
    return best


def _located(model, issues):
    """Fill in coordinates / story / grid for issues that only name an object."""
    from .. import diagnostics as dg
    from ..app.locate import object_xyz
    for i in issues:
        if i.xyz is None and i.attr and i.name:
            X = object_xyz(model, i.attr, i.name)
            if X is not None:
                i.xyz = tuple(float(c) for c in X.mean(axis=0))
        if i.xyz is not None and not i.where:
            i.where = dg._where(model, i.xyz)
    return issues


__all__ = ["analyze", "check_mesh", "mesh_signature"]
