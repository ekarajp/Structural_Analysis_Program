"""Ground motion records."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

G = 9.80665


@dataclass
class GroundMotionRecord:
    """Acceleration history in units of g with a constant time step."""

    dt: float
    acc_g: np.ndarray
    name: str = ""
    meta: Dict[str, str] = field(default_factory=dict)

    @property
    def times(self) -> np.ndarray:
        return np.arange(len(self.acc_g)) * self.dt

    @property
    def duration(self) -> float:
        return (len(self.acc_g) - 1) * self.dt

    def scaled(self, factor: float) -> "GroundMotionRecord":
        return GroundMotionRecord(self.dt, self.acc_g * factor, self.name, dict(self.meta))

    # ---------------------------------------------------------- processing
    def baseline_corrected(self, order: int = 2) -> "GroundMotionRecord":
        """Remove a polynomial trend from the displacement (least squares fit of
        order ``order`` applied to the acceleration, Boore 2005 style)."""
        t = self.times
        a = self.acc_g * G
        v = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * self.dt)])
        d = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * self.dt)])
        # fit d(t) = sum c_k t^(k+2), k = 0..order-2 (keeps zero initial conditions)
        A = np.stack([t ** (k + 2) for k in range(max(order - 1, 1))], axis=1)
        c, *_ = np.linalg.lstsq(A, d, rcond=None)
        corr = sum(c[k] * (k + 2) * (k + 1) * t ** k for k in range(len(c)))
        return GroundMotionRecord(self.dt, (a - corr) / G, self.name, dict(self.meta))

    # ---------------------------------------------------------- measures
    def intensity_measures(self) -> Dict[str, float]:
        """PGA (g), PGV (m/s), PGD (m), Arias intensity (m/s), significant duration
        D5-95 (s) and cumulative absolute velocity CAV (m/s)."""
        a = self.acc_g * G
        dt = self.dt
        v = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * dt)])
        d = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
        ia_c = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] ** 2 + a[:-1] ** 2) * dt)]) * math.pi / (2 * G)
        ia = float(ia_c[-1])
        if ia > 0:
            t5 = float(np.interp(0.05 * ia, ia_c, self.times))
            t95 = float(np.interp(0.95 * ia, ia_c, self.times))
        else:
            t5 = t95 = 0.0
        return {"PGA": float(np.abs(self.acc_g).max()), "PGV": float(np.abs(v).max()), "PGD": float(np.abs(d).max()),
                "AriasIntensity": ia, "D5_95": t95 - t5,
                # (the integral of |a| over the record's duration, as the other measures: trapezoids -
                #  a sum of every point times dt counted one step more than the record lasts)
                "CAV": float(np.sum(0.5 * (np.abs(a[1:]) + np.abs(a[:-1]))) * dt)}


class RecordError(ValueError):
    """A ground motion file that cannot be used as it is: what is wrong and where (the file,
    the line, the numbers found against the numbers stated).  Nothing is read from it."""


def _numbers(lines, first: int, path: str):
    """The numbers of ``lines`` (from line number ``first`` on, 1-based) row by row; a value
    that is no number or is not finite: RecordError with its line."""
    import os
    rows = []
    for n, ln in enumerate(lines, start=first):
        raw = ln.split("#", 1)[0].strip()
        if raw and "," in raw and any(not field.strip() for field in raw.split(",")):
            raise RecordError(f"{os.path.basename(path)}, line {n}: empty numeric field")
        body = raw.replace(",", " ").split()
        if not body:
            continue
        vals = []
        for tok in body:
            try:
                v = float(tok)
            except ValueError:
                raise RecordError(f"{os.path.basename(path)}, line {n}: {tok!r} is not a number") from None
            if not math.isfinite(v):
                raise RecordError(f"{os.path.basename(path)}, line {n}: {tok!r} is not a finite number")
            if v == 0 and any(ch in "123456789" for ch in tok.lower().partition("e")[0]):
                raise RecordError(f"{os.path.basename(path)}, line {n}: {tok!r} underflows to zero")
            vals.append(v)
        rows.append((n, vals))
    return rows


def _check_dt(dt, path: str) -> float:
    import os
    if dt is None or not isinstance(dt, (int, float, np.floating)) or not math.isfinite(dt) or dt <= 0:
        raise RecordError(f"{os.path.basename(path)}: the time step must be a number > 0 (it is {dt!r})")
    return float(dt)


_AT2_UNITS = {**{w: 1.0 for w in ("G", "G'S", "GS")},
              **{w: 1.0 / G for w in ("M/S2", "M/S/S", "M/SEC2", "M/SEC/SEC", "M/SS")},
              **{w: 0.01 / G for w in ("CM/S2", "CM/S/S", "CM/SEC2", "CM/SEC/SEC", "CM/SS", "GAL", "GALS")}}


def read_peer_at2(path: str) -> GroundMotionRecord:
    """PEER NGA ``.AT2`` file (acceleration in g, NPTS / DT header line).  The file must hold
    exactly the NPTS values it states, all finite, at a time step > 0: a file cut short (or
    with more values than stated) is refused with both numbers (CQ03, 2026-12-12: a file
    stating 50 points and holding 5 was read as a record of 5)."""
    import os
    name = os.path.basename(path)
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    if len(lines) < 4:
        raise RecordError(f"{name}: not an AT2 file (4 header lines, then the values)")
    header = lines[:4]
    # Consume entire numeric fields, including the legacy header. A prefix
    # match would turn "3.9" into 3 or silently ignore the x of "0.02x".
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
    declared = rf"NPTS\s*=\s*(\d+)(?:\s*,\s*|\s+)DT\s*=\s*({number})\s*(?:SEC(?:ONDS?)?\.?|S)?"
    legacy = rf"(\d+)(?:\s*,\s*|\s+)({number})(?:\s+(?:SEC\.?|NPTS\s*,?\s*DT.*))?"
    line = header[3].strip()
    fields = re.fullmatch(declared, line, re.I) or re.fullmatch(legacy, line, re.I)
    if not fields:
        raise RecordError(f"{name}: valid NPTS and DT are not in the header (line 4: {line!r})")
    npts, dt = int(fields.group(1)), float(fields.group(2))
    dt = _check_dt(dt, path)
    if npts <= 0:
        raise RecordError(f"{name}: NPTS must be > 0 (it is {npts})")
    if npts < 2:
        raise RecordError(f"{name}: a record needs at least two samples")
    # the unit the header states ("... IN UNITS OF G"): g as PEER writes it, or another one it
    # names - never read as g when the header says otherwise (a record in m/s2 was 9.8 times
    # too strong); a unit that is not known is refused, not guessed
    factor = 1.0
    for ln in header:
        mu = re.search(r"UNITS?\s+OF\s+([^\s,;]+)", ln, re.I)
        if mu:
            word = mu.group(1).strip().strip(".").upper().replace("^", "").replace("**", "").replace("\u00b2", "2")
            factor = _AT2_UNITS.get(word)
            if factor is None:
                raise RecordError(f"{name}: the header gives the acceleration in units of {mu.group(1)!r}, which "
                                  f"is not known here (g, m/s2, cm/s2, gal) - read it with read_record and its units")
            break
    vals = [v * factor for _n, row in _numbers(lines[4:], 5, path) for v in row]
    if len(vals) != npts:
        diff = npts - len(vals)
        raise RecordError(f"{name}: the header states NPTS = {npts} but the file holds {len(vals)} value(s) - "
                          + (f"{diff} missing (the file is cut short?)" if diff > 0 else f"{-diff} more than stated"))
    return GroundMotionRecord(dt, np.array(vals), name=lines[1].strip() if len(lines) > 1 else path,
                              meta={"source": path, "header": "\n".join(header)})


def _summary(t: np.ndarray, a_g: np.ndarray) -> Dict[str, float]:
    d = np.diff(t) if len(t) > 1 else np.array([0.0])
    return {"npts": int(len(a_g)), "dt_min": float(d.min()), "dt_max": float(d.max()),
            "duration": float(t[-1] - t[0]) if len(t) else 0.0, "pga": float(np.abs(a_g).max()) if len(a_g) else 0.0}


def inspect_record(path: str, dt: Optional[float] = None, units: str = "g", skip: int = 0,
                   columns: Optional[str] = None) -> dict:
    """What a text record holds, before anything is done to it - and what each way of putting
    it on a constant time step would make of it (P-G, 2026-12-12):

    ``format``  "time-acceleration" | "acceleration"; ``before`` and, per way of resampling,
    ``after[way]``: npts, dt (min / max), duration (s), pga (g); ``times`` / ``acc_g`` and
    ``resampled[way]`` = (times, acc_g) are the series themselves, to be drawn.  ``regular``:
    the time step is constant (nothing to resample).  The ways: "median" (the median step),
    "finest" (the smallest step, which can still miss an off-grid peak)."""
    import os
    name = os.path.basename(path)
    f = {"g": 1.0, "m/s2": 1 / G, "cm/s2": 0.01 / G, "gal": 0.01 / G}.get(str(units).lower())
    if f is None:
        raise RecordError(f"{name}: units {units!r} are not one of g, m/s2, cm/s2, gal")
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    rows = _numbers(lines[skip:], skip + 1, path)
    if not rows:
        raise RecordError(f"{name}: no numbers in the file")
    widths = {len(v) for _n, v in rows}
    two = widths == {2}
    fmt = columns
    if fmt not in (None, "time-acceleration", "acceleration"):
        raise RecordError(f"{name}: columns must be 'time-acceleration' or 'acceleration' (not {columns!r})")
    first = np.array([v[0] for _n, v in rows])
    timelike = two and len(rows) > 1 and bool(np.all(np.diff(first) > 0))
    if fmt is None:
        if (2 in widths and not two) or (two and not timelike and len(rows) > 1):
            # An explicit acceleration-only choice is still possible for packed samples.
            fmt = "time-acceleration"
        elif two and dt is None:
            fmt = "time-acceleration"
        elif two and timelike:
            # two columns AND a time step given: the first column is a time axis - is it the
            # one of dt?  Then it is (time, acceleration); if not, the file is not what the
            # caller thinks: asked, never read as 2 n accelerations with the times among them
            step = float(np.median(np.diff(first)))
            if abs(step - float(_check_dt(dt, path))) <= 1e-6 * max(step, float(dt)):
                fmt = "time-acceleration"
            else:
                raise RecordError(f"{name}: two columns whose first rises like a time axis (step {step:g} s) and "
                                  f"dt = {dt:g} given - say columns='time-acceleration' (the file's own times) or "
                                  "columns='acceleration' (every number an acceleration at dt)")
        else:
            fmt = "acceleration"
    if fmt == "time-acceleration":
        if not two:
            n = next(n for n, v in rows if len(v) != 2)
            raise RecordError(f"{name}, line {n}: a (time, acceleration) file has two numbers on every line")
        t = first
        a = np.array([v[1] for _n, v in rows]) * f
        back = np.nonzero(np.diff(t) <= 0)[0]
        if len(back):
            raise RecordError(f"{name}, line {rows[int(back[0]) + 1][0]}: the time does not go on "
                              f"({t[back[0] + 1]:g} s after {t[back[0]]:g} s)")
        if len(t) < 2:
            raise RecordError(f"{name}: a (time, acceleration) file needs two points or more")
    else:
        step = _check_dt(dt, path) if dt is not None else None
        if step is None:
            raise RecordError(f"{name}: a file of accelerations alone needs dt")
        a = np.array([v for _n, row in rows for v in row]) * f
        t = np.arange(len(a)) * step
    if len(a) < 2:
        raise RecordError(f"{name}: a record needs at least two samples")
    out = {"path": path, "format": fmt, "times": t, "acc_g": a, "before": _summary(t, a), "after": {}, "resampled": {}}
    d = np.diff(t)
    out["regular"] = bool(len(d) == 0 or float(np.max(np.abs(d - np.median(d)))) <= 1e-6 * float(np.median(d)))
    if not out["regular"]:
        for way, step in (("median", float(np.median(d))), ("finest", float(d.min()))):
            tt = np.arange(t[0], t[-1] + 0.5 * step, step)
            aa = np.interp(tt, t, a)
            out["resampled"][way] = (tt, aa)
            out["after"][way] = {**_summary(tt, aa), "dt": step}
    return out


def read_record(path: str, dt: Optional[float] = None, units: str = "g", skip: int = 0,
                columns: Optional[str] = None, resample: Optional[str] = None, *,
                accept_peak_change: bool = False) -> GroundMotionRecord:
    """Plain text record: two columns (time, acceleration) or accelerations alone with ``dt``.
    ``units``: g | m/s2 | cm/s2 | gal.  ``columns`` says which when a file could be either
    (two columns and ``dt`` given).  A record whose time step is not constant is put on a
    constant one; changes of peak over 5 % require explicit accept_peak_change=True and a method
    (``resample``: "finest" | "median") - see :func:`inspect_record` for what each gives.
    RecordError for values that are no finite numbers, a time that does not go on, a time
    step that is not > 0 (CQ03 / P-G, 2026-12-12)."""
    import os
    path = os.fspath(path)
    if path.lower().endswith(".at2"):
        return read_peer_at2(path)
    info = inspect_record(path, dt, units, skip, columns)
    name = os.path.basename(path)
    t, a = info["times"], info["acc_g"]
    meta = {"source": path, "format": info["format"]}
    if info["regular"]:
        step = float(np.median(np.diff(t))) if len(t) > 1 else _check_dt(dt, path)
        return GroundMotionRecord(_check_dt(step, path), a, name=path, meta=meta)
    before = info["before"]
    if resample not in (None, "median", "finest"):
        raise RecordError(f"{name}: resample must be 'finest' or 'median' (not {resample!r})")
    way = resample or "median"
    after = info["after"][way]
    change = abs(after["pga"] - before["pga"]) / before["pga"] if before["pga"] > 0 else 0.0
    if change > 0.05 and (resample is None or not accept_peak_change):
        fin = info["after"]["finest"]
        after = info["after"]["median"]
        raise RecordError(
            f"{name}: the time step is not constant ({before['dt_min']:g} to {before['dt_max']:g} s, "
            f"{before['npts']} points, peak {before['pga']:g} g). On the median step {after['dt']:g} s the peak "
            f"becomes {after['pga']:g} g ({after['npts']} points); on the finest step {fin['dt']:g} s it is "
            f"{fin['pga']:g} g ({fin['npts']} points). Choose resample='finest' or resample='median' "
            "and set accept_peak_change=True after reviewing the change")
    tt, aa = info["resampled"][way]
    meta["resampled"] = {"way": way, "before": before, "after": after}
    return GroundMotionRecord(float(after["dt"]), aa, name=path, meta=meta)
