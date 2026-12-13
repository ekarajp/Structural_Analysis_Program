"""Incremental dynamic analysis (Vamvatsikos & Cornell 2002) and fragility fitting.

:func:`incremental_dynamic_analysis` scales each record to a list of
intensity levels, runs a nonlinear time history case of a model for each, and
collects an engineering demand parameter (peak story drift by default).
Collapse is flagged when the analysis stops (dynamic instability) or the EDP
exceeds ``collapse_edp``.

Fragility functions:

* :func:`fit_fragility_ida` - lognormal fit to the collapse (or limit-state)
  intensities of each record (method of moments in log space, Baker 2015 Eq. 3).
* :func:`fit_fragility_mle` - multiple stripe analysis: maximum likelihood fit
  of a lognormal CDF to the fraction of exceedances per intensity level
  (Baker 2015 Eq. 11).
"""
from __future__ import annotations

import copy
import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy import optimize, stats

from .. import analyze
from ..model.nonlinear import TimeHistoryLoad
from .records import G, GroundMotionRecord


class EdpNotAvailable(ValueError):
    """The demand parameter cannot be measured from these results (no story to measure a
    drift between): the run is not judged - neither safe nor collapsed."""


def peak_story_drift(res, case: str) -> float:
    """Peak story drift ratio over the time history: from the diaphragms' joints when the
    model has diaphragms, else from the joints that stand above each other (the story drifts
    of the results, every step).  EdpNotAvailable when neither can be measured - never 0 for
    "not measured" (CQ01, 2026-12-12: a frame without a diaphragm gave an EDP of 0 at every
    intensity)."""
    rows = res.story_drift_history(case)
    if rows:
        if any(r.get("Steps") != "all" for r in rows):  # (R02: never a peak of the saved steps only)
            raise EdpNotAvailable("the peak story drift of every step is not in these results (the history was "
                                  "saved every few steps by an earlier version): run the analysis again")
        return max(r["MaxDrift"] for r in rows)
    vals = [abs(float(r["Drift"])) for r in res.story_drifts(case) if r.get("Drift") is not None]
    if not vals:
        raise EdpNotAvailable("no story drift can be measured: the model has no diaphragm and no joint above "
                              "another joint of the story below (give an edp function of your own)")
    return max(vals)


# analysis failures that are the structure's answer (it does not stand at this intensity) -
# every other failure is a mistake in what was asked, and is no result
_INSTABILITY = ("NONCONVERGENCE", "DIVERGED", "STEP_FAILED", "UNSTABLE", "NEGATIVE_PIVOT")


def incremental_dynamic_analysis(model, records: Sequence[GroundMotionRecord], intensities: Sequence[float],
                                 im: str = "PGA", direction: str = "U1", gravity_case: Optional[str] = None,
                                 case_template: Optional[dict] = None, edp: Callable = peak_story_drift,
                                 collapse_edp: float = 0.10, im_function: Optional[Callable] = None,
                                 stop_after_collapse: bool = True, progress: Optional[Callable] = None) -> List[dict]:
    """Run an IDA.  ``im``: "PGA" (g) or "Sa" with ``im_function(record) -> Sa(T1)`` of
    the unscaled record; ``intensities`` in the same units.  ``case_template``:
    extra :class:`~structstudio.model.nonlinear.TimeHistoryCase` fields
    (damping, integrator, tolerance ...).  Returns one row per run, in increasing IM order.

    Each row has ``status``:

    * "ok" - the run finished and the EDP is below ``collapse_edp`` (``collapse`` False);
    * "collapse" - the EDP reached ``collapse_edp``, or the analysis stopped by dynamic
      instability (``collapse`` True, EDP inf when it stopped);
    * "after collapse" - a higher intensity of a record that already collapsed, not run
      (``collapse`` True);
    * "error" - no result: the analysis or the EDP function failed for another reason, or
      the EDP is not a number.  ``collapse`` is None, ``EDP`` NaN, ``error`` says why.  Such
      a run is neither safe nor collapsed, does not stop the record's higher intensities and
      is not used by :func:`collapse_intensities` (CQ02, 2026-12-12: a misspelt joint name
      was counted as a collapse at the lowest intensity, and an EDP of NaN as "no collapse").

    A gravity case that is not in the model is refused before anything is run.  An EDP function
    that fails the first time it is called (a misspelt joint, a wrong key: a mistake that every
    run would repeat) is not run again: its own exception is raised at once.  Only a failure
    after an EDP has been measured, and :class:`EdpNotAvailable`, make an "error" row."""
    # Always evaluate in ascending order: only a higher IM can be skipped.
    records = list(records)
    keys = [rec.name or k for k, rec in enumerate(records)]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("At least one record is required and duplicate record names are not allowed")
    intensities = sorted(float(x) for x in intensities)
    if not intensities or any(not math.isfinite(x) or x < 0 for x in intensities):
        raise ValueError("Provide finite, non-negative intensity levels")
    if im.upper() not in ("PGA", "SA"):
        raise ValueError("im must be PGA or Sa")
    if not math.isfinite(collapse_edp) or collapse_edp <= 0:
        raise ValueError("collapse_edp must be finite and positive")
    for rec in records:
        if (not math.isfinite(rec.dt) or rec.dt <= 0 or np.ndim(rec.acc_g) != 1
                or len(rec.acc_g) < 2 or not np.isfinite(rec.acc_g).all()):
            raise ValueError(f"Invalid record {rec.name}: check time step and acceleration samples")
    U = model.units
    if gravity_case is not None and gravity_case not in model.load_cases:
        raise ValueError(f"gravity_case {gravity_case!r} is not a load case of the model "
                         f"(its cases: {', '.join(list(model.load_cases)[:8]) or 'none'})")
    out = []
    measured = 0  # EDP values the function has given so far
    for k, rec in enumerate(records):
        if im.upper() == "PGA":
            im0 = float(np.abs(rec.acc_g).max())
        else:
            if im_function is None:
                raise ValueError("im='Sa' needs im_function(record) -> Sa of the unscaled record")
            im0 = float(im_function(rec))
        if not (math.isfinite(im0) and im0 > 0):
            raise ValueError(f"record {rec.name or k}: its intensity measure is {im0!r} - it cannot be scaled")
        collapsed = False
        for level in intensities:
            if collapsed and stop_after_collapse:
                out.append({"record": rec.name or k, "IM": level, "EDP": np.inf, "collapse": True, "scale": None,
                            "status": "after collapse", "error": ""})
                continue
            sf = level / im0
            m = copy.deepcopy(model)
            fn = f"__IDA_{k}"
            m.add_time_history_function(fn, rec.times, rec.acc_g)
            name = f"__IDA_{k}_{level:g}"
            kw = dict(n_steps=len(rec.acc_g) - 1, dt=rec.dt, initial_case=gravity_case)
            kw.update(case_template or {})
            m.add_time_history_case(name, [TimeHistoryLoad("Acceleration", direction, fn,
                                                           sf * G / U.factor("acceleration"))], **kw)
            cases = ([gravity_case] if gravity_case else []) + [name]
            status, error, e = "ok", "", math.nan
            try:
                res = analyze(m, cases)
            except Exception as exc:
                code = str(getattr(exc, "code", "") or "")
                text = f"{type(exc).__name__}: {exc}"
                if code in _INSTABILITY:
                    status, e = "collapse", np.inf  # dynamic instability: the record's flatline
                else:
                    status, error = "error", f"the analysis failed - {text}"
            else:
                if bool(res._case(name).history.get("failed")):
                    status, e = "collapse", np.inf
                else:
                    try:
                        e = float(edp(res, name))
                    except EdpNotAvailable as exc:
                        status, error = "error", f"the EDP could not be evaluated - {type(exc).__name__}: {exc}"
                    except Exception as exc:
                        if not measured:  # (the function's own mistake: said now, not at every run)
                            raise
                        status, error = "error", f"the EDP could not be evaluated - {type(exc).__name__}: {exc}"
                    else:
                        if not math.isfinite(e):
                            status, error = "error", "the EDP is not finite (NaN or infinity)"
                        else:
                            measured += 1
                            if e >= collapse_edp:
                                status = "collapse"
            col = True if status == "collapse" else (None if status == "error" else False)
            collapsed = collapsed or bool(col)
            row = {"record": rec.name or k, "IM": float(level), "EDP": math.nan if status == "error" else e,
                   "collapse": col, "scale": sf, "status": status, "error": error}
            out.append(row)
            if progress:
                progress(row)
    return out


def collapse_intensities(rows: List[dict]) -> Dict[str, float]:
    """Lowest intensity at which each record collapsed (IDA flatline).  Runs without a result
    (status "error") are not collapses and are not counted."""
    out: Dict[str, float] = {}
    for r in rows:
        if r["collapse"] is True:
            out[r["record"]] = min(out.get(r["record"], math.inf), r["IM"])
    return out


def unusable_runs(rows: List[dict]) -> List[dict]:
    """The runs that gave no result (status "error"): to be put right and run again before
    a fragility is fitted - a record with such a run below its collapse is not known to
    have stood there."""
    return [r for r in rows if r.get("status") == "error"]


def fit_fragility_ida(im_values: Sequence[float]) -> Dict[str, float]:
    """Lognormal fragility from limit-state intensities of individual records."""
    values = np.asarray(list(im_values), float)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("All limit-state intensities must be finite and positive")
    x = np.log(values)
    theta = float(np.exp(x.mean()))
    beta = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return {"theta": theta, "beta": beta, "n": len(x)}


def fit_fragility_mle(im_levels: Sequence[float], n_exceed: Sequence[int], n_total: Sequence[int]) -> Dict[str, float]:
    """Maximum likelihood lognormal fragility for multiple stripe analysis."""
    im = np.asarray(im_levels, float)
    z = np.asarray(n_exceed, float)
    n = np.asarray(n_total, float)
    if im.ndim != 1 or im.size < 2 or im.shape != z.shape or z.shape != n.shape:
        raise ValueError("Provide matching one-dimensional IM, exceedance and total arrays (two or more levels)")
    if not np.all(np.isfinite(im) & (im > 0)) or np.unique(im).size < 2:
        raise ValueError("At least two distinct, finite positive intensities are required")
    if not np.all(np.isfinite(z) & np.isfinite(n) & (z == np.floor(z)) & (n == np.floor(n))
                  & (n > 0) & (z >= 0) & (z <= n)):
        raise ValueError("Counts must be integers with n_total > 0 and 0 <= n_exceed <= n_total")
    if not np.any(z > 0) or not np.any(z < n):
        raise ValueError("Cannot estimate a fragility curve without both exceedances and non-exceedances")
    order = np.argsort(im)
    im, z, n = im[order], z[order], n[order]
    # In the probit parametrization log(IM) has slope 1/beta > 0.
    # A nonpositive score at the intercept-only fit puts the optimum
    # at zero slope. Perfect/quasi separation instead drives beta to zero.
    if im[z > 0].min() >= im[z < n].max():
        raise ValueError("Separated exceedances do not identify a finite positive dispersion")
    score = np.dot(np.log(im), z - n * (z.sum() / n.sum()))
    if np.ptp(z / n) == 0 or not score > 0:
        raise ValueError("No increasing fragility trend is supported by the counts")

    def nll(p):
        if np.any(np.abs(p) > math.log(np.finfo(float).max)):
            return math.inf
        P = stats.norm.cdf((np.log(im) - p[0]) / math.exp(p[1]))
        P = np.clip(P, 1e-12, 1 - 1e-12)
        return -float(np.sum(z * np.log(P) + (n - z) * np.log(1 - P)))

    frac = np.where(n > 0, z / np.maximum(n, 1), 0)
    th0 = float(np.interp(0.5, np.clip(frac, 0, 1), im)) if np.any(frac >= 0.5) else float(im.max())
    r = optimize.minimize(nll, [math.log(max(th0, 1e-6)), math.log(0.4)], method="Nelder-Mead",
                          options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
    if not r.success or not np.isfinite(r.fun):
        raise ValueError("Fragility fit did not converge")
    return {"theta": math.exp(r.x[0]), "beta": math.exp(r.x[1]), "neg_log_likelihood": float(r.fun)}


def fragility_curve(theta: float, beta: float, im: Sequence[float]) -> np.ndarray:
    return stats.norm.cdf(np.log(np.asarray(im, float) / theta) / beta)
