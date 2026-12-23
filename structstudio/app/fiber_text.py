"""Rows of fibers pasted from a spreadsheet (23 Dec 2026, Codex P2-02), read without a window: every row that is none is named
with its number and the reason, and a number that can be read two ways is not guessed."""
from __future__ import annotations

import re
import unicodedata
from typing import List, NamedTuple, Optional, Sequence, Tuple

from .numbers import parse_number

COLUMNS = ("area", "coordinate 3", "coordinate 2")
_THREE = re.compile(r"[+-]?[1-9]\d{0,2},\d{3}")  # 1,234: a thousand, or one and a bit
_COMMA = re.compile(r"[+-]?(0,\d+|\d+,(\d{1,2}|\d{4,}))([eE][+-]?\d+)?")  # a comma that can only be the decimal sign
_MINUS = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2010": "-", "\u2011": "-", "\ufeff": "", "\u200b": "", "\u200e": "", "\u200f": ""})


class Pasted(NamedTuple):
    rows: List[list]  # [coordinate 2, coordinate 3, area, material]
    problems: List[Tuple[int, str]]  # (line of the text, from 1; why it was not read)
    ambiguous: Optional[str]  # a number that can be read two ways, when nothing in the text tells which


def _cells(text: str):
    for n, line in enumerate(text.translate(_MINUS).splitlines(), 1):
        # (full-width digits and signs, spaces that do not break ... as plain ones)
        line = "\t".join(unicodedata.normalize("NFKC", c) for c in line.split("\t"))
        if "\t" in line or ";" in line:
            v = line.split("\t" if "\t" in line else ";")
        else:  # (words, or a line of values with commas between them)
            v = line.split()
            v = line.replace(",", " ").split() if len(v) < 3 or any(x.endswith(",") for x in v[:3]) else v
        v = [x.strip() for x in v]
        if any(v):
            yield n, v


def read(text: str, materials: Sequence[str], default: str = "", decimal: Optional[str] = None) -> Pasted:
    """``decimal``: "," or "." where the user has said it; else told by the numbers themselves."""
    cells = list(_cells(text))
    nums = [x for _n, v in cells for x in v[:3]]
    doubt = None
    if decimal is None:
        if not any("." in x for x in nums) and any(_COMMA.fullmatch(x) for x in nums):
            decimal = ","  # (one number shows it: then 1,234 is not a thousand)
        elif not any("." in x for x in nums):
            doubt = next((x for x in nums if _THREE.fullmatch(x)), None)
    names = {m.casefold(): m for m in materials}
    rows, bad = [], []
    for n, v in cells:
        got = []
        for what, x in zip(COLUMNS, v[:3] + [""] * (3 - len(v[:3]))):
            if not x:
                bad.append((n, f"no {what}"))
                break
            if doubt and _THREE.fullmatch(x):
                bad.append((n, f"{what} {x}: a decimal comma or a thousand?"))
                break
            try:
                got.append(parse_number(x, decimal or "."))
            except ValueError:
                bad.append((n, f"{what} {x[:20]!r} is not a number"))
                break
        if len(got) < 3:
            continue
        a, z, y = got
        mat = " ".join(v[3:]).strip() or default
        if not a > 0.0:
            bad.append((n, "the area must be over 0"))
        elif mat not in materials and mat.casefold() not in names:
            bad.append((n, f"no material {mat!r} in the model" if mat else "no material"))
        else:
            rows.append([y, z, a, mat if mat in materials else names[mat.casefold()]])
    return Pasted(rows, bad, doubt)


def told(problems: Sequence[Tuple[int, str]], most: int = 8) -> str:
    more = len(problems) - most
    return "\n".join([f"{len(problems)} row(s) not read:"] + [f"Row {n}: {why}" for n, why in problems[:most]] +
                     ([f"... and {more} more"] if more > 0 else []))


def twice(rows: Sequence[list], there: Sequence[list], digits: int = 9) -> List[int]:
    """Which of ``rows`` lie where one of ``there``, of the same material, already is."""
    key = lambda f: (float(f"{f[0]:.{digits}g}"), float(f"{f[1]:.{digits}g}"), f[3])  # noqa: E731
    old = {key(f) for f in there}
    return [i for i, f in enumerate(rows) if key(f) in old]
