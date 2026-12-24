"""Compare Structural Studio results with ETABS results exported by
``scripts/Export-VerificationResults.cmd`` (CSV tables in kip-in units).

    python -m structstudio.verification tests/verification/data/etabs

prints, per example, the worst relative difference of joint displacements,
modal periods and base reactions for every load case ETABS reports.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

INCH = 0.0254
KIP = 4448.2216152605


def read_csv(path: str) -> List[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


@dataclass
class Comparison:
    example: str
    quantity: str
    case: str
    n: int = 0
    max_abs_ref: float = 0.0
    max_err: float = 0.0  # largest absolute difference, in the original units
    worst: str = ""
    notes: List[str] = field(default_factory=list)

    period_rel: Optional[float] = None  # maximum of the individual mode ratios

    NUMERICAL_ZERO = 1e-6  # kip, inch: both results below this are equal (round-off)

    @property
    def rel(self) -> float:
        """The largest difference over the largest reference value.  Both below the numerical
        zero: 0.  A difference against a reference that is zero, or a value that is not a
        number: infinity - never "0 %" for a difference that has nothing to be measured
        against (QA01, Recheck-1853: a base reaction of 1.5 kip against zeros read 0 %)."""
        if not (math.isfinite(self.max_err) and math.isfinite(self.max_abs_ref)):
            return math.inf
        if self.period_rel is not None:
            return self.period_rel if math.isfinite(self.period_rel) else math.inf
        if self.max_err <= self.NUMERICAL_ZERO and self.max_abs_ref <= 1e3 * self.NUMERICAL_ZERO:
            return 0.0
        if self.max_abs_ref <= 0:
            return math.inf
        return self.max_err / self.max_abs_ref


def _finite(values, context):
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{context}: non-finite or missing numerical value")


def _step(row: dict) -> str:
    """Normalize CSI steps. A blank static step is also called Single Value."""
    return (row.get("StepType") or "").strip().lower() or "single value"


def _used_points(model):
    # SAFE and ETABS also report free design-strip or auxiliary points.
    used = {n for f in model.frames.values() for n in (f.point_i, f.point_j)}
    for a in model.areas.values():
        used.update(a.points)
    used.update(n for n, p in model.points.items() if any(p.restraints) or any(p.springs) or p.spring_property)
    return used


def _steps(res, case):
    return {"max", "min"} if res.two_valued(case) else {"single value"}


def _object_name(row: dict, names) -> Optional[str]:
    """Our object for a CSI result row: ETABS e2k models use "Label@Story", models
    imported from database tables (ETABS / SAP2000 / SAFE) the unique names."""
    label, story = (row.get("Label") or "").strip(), (row.get("Story") or "").strip()
    if label and story and f"{label}@{story}" in names:
        return f"{label}@{story}"
    u = (row.get("UniqueName") or "").strip()
    return u if u in names else None


def compare_example(name: str, e2k_path: str, results_dir: str, analyze_kw: Optional[dict] = None) -> List[Comparison]:
    """Compare a model file (``.e2k`` or any file :func:`~structstudio.io.import_model`
    reads) with the CSI results ``<results_dir>/<name>.<table>.csv`` (kip-in)."""
    from . import analyze
    from .io import E2KImporter

    from .verification_inputs import bound_input

    supplemental = bound_input(e2k_path)
    if supplemental is not None:
        model, provenance = supplemental
    elif str(e2k_path).lower().endswith((".e2k", ".$et")):
        model = E2KImporter.read(e2k_path).model
    else:
        from .io import import_model
        model = import_model(e2k_path).model
    # drop cases our engine cannot run (missing spectrum files, time history ...)
    for cname, c in list(model.load_cases.items()):
        for ld in getattr(c, "loads", []) or []:
            fn = getattr(ld, "function", None)
            if fn is not None and fn not in model.functions:
                model.load_cases.pop(cname, None)
                break
    res = analyze(model, **(analyze_kw or {}))
    L = res.U.factor("length") / INCH  # model length -> inch
    F = res.U.factor("force") / KIP
    out: List[Comparison] = []

    used = _used_points(model)

    # ---- joint displacements
    path = os.path.join(results_dir, f"{name}.joint_displacements.csv")
    if os.path.exists(path):
        rows = read_csv(path)
        by_case: Dict[str, List[dict]] = {}
        for r in rows:
            by_case.setdefault(r["Case"], []).append(r)
        for case, rr in by_case.items():
            if case not in res.cases and case not in model.load_combinations:
                continue
            r0 = res.cases.get(case)
            if r0 is not None and r0.modal is not None and not r0.is_envelope:
                continue
            cmp_ = Comparison(name, "joint displacement", case)
            steps = _steps(res, case)
            disp = res.displacement_envelope(case)
            seen = set()
            for r in rr:
                st = _step(r)
                if st not in steps:
                    continue
                point = _object_name(r, res.am.point_to_node)
                if point is None or point not in used:
                    continue
                if (point, st) in seen:
                    raise ValueError(f"{case}: duplicate displacement for {point} {st}")
                seen.add((point, st))
                nid = res.am.point_to_node[point]
                ours = (disp.min if st == "min" else disp.max)[nid]
                nd = res.am.nodes[nid]
                if nd.local_axes is not None:  # CSI reports joint results in the joint local axes
                    ours = np.concatenate([nd.local_axes @ ours[:3], nd.local_axes @ ours[3:]])
                ref = np.array([_f(r[k]) for k in ("Ux", "Uy", "Uz", "Rx", "Ry", "Rz")])
                mine = np.concatenate([ours[:3] * L, ours[3:]])
                _finite([mine[:3], ref[:3]], f"{case} {point} translation")
                for k in range(3):  # translations decide the comparison
                    cmp_.n += 1
                    cmp_.max_abs_ref = max(cmp_.max_abs_ref, abs(ref[k]))
                    err = abs(mine[k] - ref[k])
                    if err > cmp_.max_err:
                        cmp_.max_err = err
                        cmp_.worst = f"{point} U{'xyz'[k]}: ours {mine[k]:.6g} vs ETABS {ref[k]:.6g}"
            if cmp_.n:
                out.append(cmp_)

    # ---- modal periods
    path = os.path.join(results_dir, f"{name}.modal_periods.csv")
    if os.path.exists(path):
        rows = read_csv(path)
        by_case = {}
        for r in rows:
            by_case.setdefault(r["Case"], []).append(r)
        for case, rr in by_case.items():
            if case not in res.cases or res.cases[case].modal is None:
                continue
            ours = [row["Period"] for row in res.modal_periods(case)]
            cmp_ = Comparison(name, "period", case)
            # periods: relative to each period, not to the largest one - the largest of the
            # modes' own relative differences, whatever order the rows come in (QA02: it was
            # scaled by the largest period met so far, and changed with the order of the rows)
            worst_rel = 0.0
            seen_modes = set()
            for r in rr:
                mode = _f(r["Mode"])
                if not mode.is_integer() or mode < 1:
                    raise ValueError(f"{case}: invalid mode {r['Mode']!r}")
                k = int(mode) - 1
                if k in seen_modes:
                    raise ValueError(f"{case}: duplicate mode {k + 1}")
                seen_modes.add(k)
                if k >= len(ours):
                    raise ValueError(f"{case}: mode {k + 1} is unavailable (computed {len(ours)})")
                ref = _f(r["Period"])
                _finite([ours[k], ref], f"{case} mode {k+1}")
                cmp_.n += 1
                cmp_.max_abs_ref = max(cmp_.max_abs_ref, abs(ref))
                diff = abs(ours[k] - ref)
                cmp_.max_err = max(cmp_.max_err, diff)
                if abs(ref) > 0:
                    rel_k = diff / abs(ref)
                else:  # (a period of zero in the reference: equal only to a zero)
                    rel_k = 0.0 if diff <= Comparison.NUMERICAL_ZERO else float("inf")
                if rel_k > worst_rel:
                    worst_rel = rel_k
                    cmp_.worst = f"mode {k + 1}: ours {ours[k]:.6g} vs ETABS {ref:.6g}"
            cmp_.period_rel = worst_rel
            if cmp_.n:
                out.append(cmp_)

    # ---- frame internal forces at the ETABS output stations
    path = os.path.join(results_dir, f"{name}.frame_forces.csv")
    if os.path.exists(path):
        rows = read_csv(path)
        by_case = {}
        for r in rows:
            by_case.setdefault(r["Case"], []).append(r)
        M = F * L  # model moment -> kip-in
        for case, rr in by_case.items():
            if case not in res.cases and case not in model.load_combinations:
                continue
            r0 = res.cases.get(case)
            if r0 is not None and r0.modal is not None and not r0.is_envelope:
                continue  # modal case: mode-by-mode forces not compared
            cmp_ = Comparison(name, "frame forces", case)
            cache = {}
            steps = _steps(res, case)
            for r in rr:
                st = _step(r)
                if st not in steps:
                    continue
                frame = _object_name(r, model.frames)
                if frame is None:
                    continue
                x = _f(r["ObjSta"]) / L  # inch -> model length
                _finite(x, f"{case} {frame} station")
                # a station listed twice (point load, element end) is the value just
                # before and just after the discontinuity
                key = (frame, round(x, 9), st)
                k_seen = cache.get(key, 0)
                cache[key] = k_seen + 1
                fl = model.frames[frame]
                Lf = float(np.linalg.norm(np.subtract(model.points[fl.point_j].xyz, model.points[fl.point_i].xyz)))
                dup = sum(1 for q in rr if _object_name(q, model.frames) == frame
                          and abs(_f(q["ObjSta"]) / L - x) < 1e-9 * max(Lf, 1.0)
                          and _step(q) == st) > 1
                if dup:
                    x = x - 1e-7 * Lf if k_seen == 0 else x + 1e-7 * Lf
                    x = min(max(x, 0.0), Lf)
                station = res.frame_forces_at(frame, case, [x])
                mine_raw = (station.forces_min if st == "min" else station.forces)[0]
                mine = mine_raw * np.array([F, F, F, M, M, M])
                ref = np.array([_f(r[c]) for c in ("P", "V2", "V3", "T", "M2", "M3")])
                _finite([mine, ref], f"{case} {frame} forces")
                for j, lab in enumerate(("P", "V2", "V3", "T", "M2", "M3")):
                    cmp_.n += 1
                    scale_key = j >= 3
                    cmp_.max_abs_ref = max(cmp_.max_abs_ref, abs(ref[j]) if not scale_key else 0.0)
                    err = abs(mine[j] - ref[j])
                    # moments are judged relative to the largest moment, forces to the largest force
                    cmp_._m = max(getattr(cmp_, "_m", 0.0), abs(ref[j]) if scale_key else 0.0)
                    key = "_em" if scale_key else "_ef"
                    if err > getattr(cmp_, key, 0.0):
                        setattr(cmp_, key, err)
                        setattr(cmp_, key + "w", f"{frame} x={_f(r['ObjSta']):g} {lab}: ours {mine[j]:.6g} vs ETABS {ref[j]:.6g}")
            if cmp_.n:
                # numerical zeros: moments are judged against at least 1e-3 x (max force x 1 in)
                cmp_.max_abs_ref = max(cmp_.max_abs_ref, 1e-9)
                cmp_._m = max(getattr(cmp_, "_m", 0.0), 1e-3 * cmp_.max_abs_ref, 1e-9)
                rf = getattr(cmp_, "_ef", 0.0) / cmp_.max_abs_ref
                rm = getattr(cmp_, "_em", 0.0) / cmp_._m
                if rf >= rm:
                    cmp_.max_err, cmp_.worst = getattr(cmp_, "_ef", 0.0), getattr(cmp_, "_efw", "")
                else:
                    cmp_.max_err, cmp_.max_abs_ref, cmp_.worst = cmp_._em, cmp_._m, getattr(cmp_, "_emw", "")
                out.append(cmp_)

    # ---- base reactions
    path = os.path.join(results_dir, f"{name}.base_reactions.csv")
    if os.path.exists(path):
        by_case = {}
        for r in read_csv(path):
            by_case.setdefault(r["Case"], []).append(r)
        for case, rr in by_case.items():
            if case not in res.cases and case not in model.load_combinations:
                continue
            r0 = res.cases.get(case)
            if r0 is not None and r0.modal is not None and r0.type.lower().startswith("modal"):
                continue
            steps = _steps(res, case)
            reactions = res.base_reaction_envelope(case)
            cmp_ = Comparison(name, "base reaction", case)
            seen = set()
            for r in rr:
                st = _step(r)
                if st not in steps:
                    continue
                if st in seen:
                    raise ValueError(f"{case}: duplicate base reaction {st}")
                seen.add(st)
                ref = np.array([_f(r[k]) for k in ("FX", "FY", "FZ")])
                mine = (reactions.min if st == "min" else reactions.max)[:3] * F
                _finite([mine, ref], f"{case} base reaction")
                cmp_.n += 3
                cmp_.max_abs_ref = max(cmp_.max_abs_ref, float(np.max(np.abs(ref))))
                err = np.abs(mine - ref)
                k = int(np.argmax(err))
                if not cmp_.worst or err[k] > cmp_.max_err:
                    cmp_.max_err = float(err[k])
                    cmp_.worst = f"{st} F{'XYZ'[k]}: ours {mine[k]:.6g} vs ETABS {ref[k]:.6g}"
            if cmp_.n:
                out.append(cmp_)
    if supplemental is not None:
        for comparison in out:
            comparison.notes.append(provenance)
    return out


MODEL_SUFFIXES = (".e2k", ".tables.txt")


def _models(data_dir: str) -> Dict[str, str]:
    """name -> model file; ``Example 1-001.SAP2000.tables.txt`` -> ``Example1-001``."""
    out = {}
    for f in sorted(os.listdir(data_dir)):
        for suf in MODEL_SUFFIXES:
            if f.endswith(suf):
                base = f[: -len(suf)]
                if suf == ".tables.txt" and "." in base:
                    base = base.rsplit(".", 1)[0]
                out.setdefault(base.replace(" ", ""), os.path.join(data_dir, f))
    return out


def run(data_dir: str, examples: Optional[List[str]] = None, results_dir: Optional[str] = None) -> List[Comparison]:
    results_dir = results_dir or os.path.join(data_dir, "results")
    models = _models(data_dir)
    names = examples or sorted(models)
    out: List[Comparison] = []
    for n in names:
        e2k = models.get(n)
        if not e2k or not os.path.exists(e2k):
            continue
        try:
            out += compare_example(n, e2k, results_dir)
        except Exception as exc:  # report, keep going
            c = Comparison(n, "ERROR", "-")
            c.notes.append(f"{type(exc).__name__}: {exc}")
            out.append(c)
    return out


def format_table(rows: List[Comparison]) -> str:
    lines = [f"{'example':12s} {'quantity':20s} {'case':14s} {'n':>5s} {'rel.diff':>9s}  worst"]
    for c in rows:
        if c.quantity == "ERROR":
            lines.append(f"{c.example:12s} {'ERROR':20s} {'':14s} {'':>5s} {'':>9s}  {'; '.join(c.notes)[:120]}")
            continue
        lines.append(f"{c.example:12s} {c.quantity:20s} {c.case[:14]:14s} {c.n:5d} {100 * c.rel:8.3f}%  {c.worst}")
    for name, note in dict.fromkeys((c.example, s) for c in rows if c.quantity != "ERROR" for s in c.notes):
        lines.append(f"Input for {name}: {note}")
    return "\n".join(lines)


RESULT_FILES = {"joint_displacements": "joint displacement", "modal_periods": "period",
                "frame_forces": "frame forces", "base_reactions": "base reaction"}


def expected_quantities(results_dir: str, name: str) -> set:
    """Quantities for which a reference file exists, including empty exports."""
    return {q for suffix, q in RESULT_FILES.items()
            if os.path.isfile(os.path.join(results_dir, f"{name}.{suffix}.csv"))}


def _empty_export(path: str) -> bool:
    # A valid header alone can be normal for a model without this kind of result.
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = csv.DictReader(fh)
        fields = set(rows.fieldnames or ())
        required = {"Mode", "Period"} if path.endswith(".modal_periods.csv") else {"ObjSta", "P"}
        return "Case" in fields and required <= fields and next(rows, None) is None


def _row_problems(model, name, quantity, refs, mine, structural, strict):
    """Reconcile individual CSV rows, not just the presence of a case.

    Full structural exports must cover the model objects of every measured
    case. A selective strict export can contain just one joint or mode, but
    every supplied row of a supported quantity must then be accounted for.
    Mode shapes and modal forces are outside this comparator's scope.
    """
    from .model.loads import ModalCase

    active = {r.case for r in mine if r.n > 0}
    measured = {r.case: r.n for r in mine if r.quantity == quantity and r.n > 0}
    objects = None
    width = 3
    if quantity == "joint displacement":
        objects = _used_points(model)
    elif quantity == "frame forces":
        objects = set(model.frames)
        width = 6
    elif quantity == "period":
        width = 1
    grouped = {}
    for line, row in enumerate(refs, 2):
        case = row["Case"]
        if (quantity != "period" and _step(row) == "mode"
                and isinstance(model.load_cases.get(case), ModalCase)):
            continue
        grouped.setdefault(case, []).append((line, row))
    for case, rr in grouped.items():
        label = f"{name}: {quantity} case {case}"
        if case not in measured:
            if strict or case in active:
                yield f"{name}: no {quantity} comparison for case {case}"
            continue
        expected = 0
        matched = {}
        skipped = []
        for line, row in rr:
            step = _step(row)
            if quantity != "period" and step not in ("max", "min", "single value"):
                skipped.append(f"row {line} StepType={row.get('StepType')!r}")
                continue
            if objects is not None:
                obj = _object_name(row, objects)
                if obj is None:
                    # Auxiliary joints can be absent from structural models.
                    # Strict CSV coverage must still identify every omission.
                    if strict or quantity == "frame forces":
                        skipped.append(f"row {line} {row.get('UniqueName')!r} {row.get('Label')!r}")
                    continue
                matched.setdefault(step, set()).add(obj)
            expected += width
        if skipped:
            yield f"{label}: {len(skipped)} unmatched rows ({', '.join(skipped[:5])})"
        if measured[case] != expected:
            yield f"{label}: compared {measured[case]} of {expected} scalar values"
        if structural and objects is not None:
            for step, found in matched.items():
                missing = objects - found
                if missing:
                    yield f"{label} {step}: missing {len(missing)} objects {sorted(missing)[:5]}"
    for case in sorted(measured.keys() - grouped.keys()):
        yield f"{name}: no {quantity} reference for case {case}"


def evidence_problems(rows: List[Comparison], data_dir: str, examples: Optional[List[str]] = None,
                      results_dir: Optional[str] = None, *, structural=False, check_cases=False) -> List[str]:
    """Report absent, invalid or unused evidence independently of numerical tolerances.

    Structural examples require translations and base forces, plus frame forces
    and periods when the model contains those objects. Other callers can supply
    a single quantity. Strict CLI runs also report unmatched reference cases and rows.
    """
    from .io import import_model
    from .model.loads import ModalCase

    results_dir = results_dir or os.path.join(data_dir, "results")
    models = _models(data_dir) if os.path.isdir(data_dir) else {}
    names = examples or sorted(models)
    if not names:
        return [f"no model files in {data_dir}"]
    out = []
    for n in names:
        if n not in models:
            out.append(f"{n}: no model file in {data_dir}")
            continue
        mine = [r for r in rows if r.example == n]
        got = {r.quantity for r in mine if r.quantity != "ERROR" and r.n > 0}
        for r in mine:
            if r.quantity == "ERROR":
                out.append(f"{n}: not compared - {'; '.join(r.notes)[:200]}")
            elif r.n <= 0 or not math.isfinite(r.rel):
                out.append(f"{n} {r.quantity} {r.case}: no measurable comparison ({r.worst})")
        want = expected_quantities(results_dir, n)
        if not want:
            out.append(f"{n}: no reference results in {results_dir}")
            continue
        if not got:
            out.append(f"{n}: no comparisons")
            continue
        try:
            if structural or check_cases or (want - got) & {"period", "frame forces"}:
                from .verification_inputs import bound_input
                pair = bound_input(models[n])
                model = pair[0] if pair is not None else import_model(models[n]).model
                if structural:
                    want.update(("joint displacement", "base reaction"))
                for suffix, applies in (("modal_periods", any(isinstance(c, ModalCase)
                                                              for c in model.load_cases.values())),
                                        ("frame_forces", bool(model.frames))):
                    q = RESULT_FILES[suffix]
                    if applies and structural:
                        want.add(q)
                    if not applies and q in want - got:
                        if _empty_export(os.path.join(results_dir, f"{n}.{suffix}.csv")):
                            want.remove(q)
            for q in sorted(want - got):
                out.append(f"{n}: missing comparison for {q}")
            if structural or check_cases:
                for suffix, q in RESULT_FILES.items():
                    if q not in want & got:
                        continue
                    refs = read_csv(os.path.join(results_dir, f"{n}.{suffix}.csv"))
                    out.extend(_row_problems(model, n, q, refs, mine, structural, check_cases))
        except (ValueError, KeyError, OSError, csv.Error, TypeError) as exc:
            out.append(f"{n}: cannot check reference coverage: {exc}")
    return out


def main(argv=None) -> int:
    """Return nonzero on missing models, errors or empty runs. Strict checks coverage too."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="require coverage of reference quantities, cases and rows")
    parser.add_argument("--results", help="directory of reference CSV files")
    parser.add_argument("data_dir", nargs="?", default=os.path.join("tests", "verification", "data", "etabs"))
    parser.add_argument("examples", nargs="*")
    args = parser.parse_intermixed_args(argv)
    rows = run(args.data_dir, args.examples, args.results) if os.path.isdir(args.data_dir) else []
    print(format_table(rows))
    problems = evidence_problems(rows, args.data_dir, args.examples, args.results, check_cases=args.strict)
    for line in problems:
        print("NOT EVIDENCE:", line)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
