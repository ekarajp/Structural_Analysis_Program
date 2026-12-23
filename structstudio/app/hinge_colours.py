"""Colours of the hinge results: one table for the model window, Hinge Results and the
pushover window (QA H04, 21 Dec 2026 - the model window coloured by state and range mixed,
the tables by range: B0-I yellow "C" in the view, red ">CP" in the table).

Two schemes, never mixed:

* by performance - the hinge's deformation against its acceptance criteria IO, LS, CP
  (the "Range" of Hinge Results);
* by state - the point of its force-deformation curve it has passed, B, C, D, E (the
  "State").

A hinge still on A to B (elastic) has no colour and is not drawn on the deformed shape - by performance a force-controlled
one has, from IO on: it stays on A to B whatever it carries (23 Dec 2026, Codex P1-02: past its strength with its force
kept it was grey and counted as elastic).
Colours: RGB 0-255, readable on white and on dark backgrounds (no yellow)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# (label, value of the result column, colour), least to most severe
PERFORMANCE: Tuple[Tuple[str, str, Tuple[int, int, int]], ...] = (
    ("No IO/LS/CP", "", (110, 110, 110)),  # (yielded; the property gives no acceptance criteria)
    ("B to IO", "<IO", (40, 150, 60)),
    ("IO to LS", "IO to LS", (30, 100, 215)),
    ("LS to CP", "LS to CP", (205, 120, 0)),
    (">CP", ">CP", (205, 30, 30)),
)
STATE: Tuple[Tuple[str, str, Tuple[int, int, int]], ...] = (
    ("B to C", "B to C", (120, 60, 190)),
    ("C to D", "C to D", (150, 90, 30)),
    ("D to E", "D to E", (160, 20, 20)),
    (">E", ">E", (30, 30, 30)),
)
SCHEMES = {"performance": PERFORMANCE, "state": STATE}
# (21 Dec 2026) EN 1998-3 names its limit states DL, SD, NC: the legend's words when every hinge shown is
# of EN 1998-3 (the colours and the ranges are the same)
EN_WORDS = {"No IO/LS/CP": "No DL/SD/NC", "B to IO": "B to DL", "IO to LS": "DL to SD", "LS to CP": "SD to NC",
            ">CP": ">NC"}
SCHEME_NAMES = {"performance": "By performance (IO, LS, CP)", "state": "By state (B, C, D, E)",
                "off": "Off"}

MEANING = {
    "A to B": "elastic: not yielded (not drawn)",
    "No IO/LS/CP": "yielded; the hinge property gives no acceptance criteria",
    "B to IO": "yielded, deformation below IO",
    "IO to LS": "deformation between IO and LS",
    "LS to CP": "deformation between LS and CP",
    ">CP": "deformation beyond CP",
    "B to C": "yielded, before the peak C",
    "C to D": "past C: losing strength",
    "D to E": "past D: residual strength",
    ">E": "past E: failed",
}


def elastic(state: Optional[str], performance: Optional[str] = None) -> bool:
    """On A to B - and, given its performance, under IO."""
    return (state or "").strip() in ("", "A to B") and (performance or "") in ("", "<IO")


def category(scheme: str, state: Optional[str], performance: Optional[str]) -> Optional[str]:
    """The legend label of a hinge in ``scheme`` ("performance" / "state"); None while elastic
    (A to B) or when the scheme is off."""
    if scheme not in SCHEMES or elastic(state, performance if scheme == "performance" else None):
        return None
    col = (performance or "") if scheme == "performance" else (state or "").strip()
    for lab, value, _c in SCHEMES[scheme]:
        if value == col:
            return lab
    return None


def order(scheme: str) -> List[str]:
    return [lab for lab, _v, _c in SCHEMES.get(scheme, ())]


def rgb(scheme: str, label: str) -> Optional[Tuple[int, int, int]]:
    for lab, _v, c in SCHEMES.get(scheme, ()):
        if lab == label:
            return c
    return None


def rgb_of_value(scheme: str, value: str) -> Optional[Tuple[int, int, int]]:
    """The colour of a result value ("<IO", "B to C" ...) in its scheme."""
    for _lab, v, c in SCHEMES.get(scheme, ()):
        if v == value:
            return c
    return None


def counts(scheme: str, rows) -> Dict[str, int]:
    """{label: number of hinges} of result rows (dicts with State / Performance), and
    "A to B" for the elastic ones."""
    out: Dict[str, int] = {}
    for r in rows:
        if elastic(r.get("State"), r.get("Performance") if scheme == "performance" else None):
            out["A to B"] = out.get("A to B", 0) + 1
            continue
        lab = category(scheme, r.get("State"), r.get("Performance"))
        if lab is not None:
            out[lab] = out.get(lab, 0) + 1
    return out
