"""Numbers typed into the forms: with a decimal point or a decimal comma, with or without
thousands separators - read as the person meant them, or refused when they cannot be.

``0,5`` is a half wherever it is typed (a comma followed by other than three digits is no
thousands separator); ``1,000`` is a thousand where the point is the decimal sign and one
where the comma is; ``1.234,5`` and ``1,234.5`` are both 1234.5; ``1,23,4`` is refused.
"""
from __future__ import annotations

import re

_GROUPED = re.compile(r"^[+-]?[1-9]\d{0,2}(?:%s\d{3})+$")
_PLAIN = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def decimal_sign() -> str:
    """The decimal sign of the forms' language (Qt's default locale): "." or ","."""
    try:
        from PySide6 import QtCore
        d = QtCore.QLocale().decimalPoint()
        return d if d in (".", ",") else "."
    except Exception:  # (no Qt: a point)
        return "."


def _grouped(whole: str, sep: str) -> bool:
    return bool(re.match(_GROUPED.pattern % re.escape(sep), whole))


def parse_number(text: str, decimal: str = None) -> float:
    """The number typed; ValueError when it is none or could be read two ways."""
    s = str(text).strip().replace(" ", "").replace(" ", "").replace(" ", "").replace("'", "")
    if not s:
        raise ValueError("no number")
    dec = decimal or decimal_sign()
    has_c, has_p = "," in s, "." in s
    if has_c and has_p:
        # both: the last one is the decimal sign, the other separates thousands
        d_, g_ = (",", ".") if s.rfind(",") > s.rfind(".") else (".", ",")
        whole, _, frac = s.rpartition(d_)
        if not _grouped(whole, g_) or not frac.isdigit():
            raise ValueError(f"{text!r} is not a number")
        s = whole.replace(g_, "") + "." + frac
    elif has_c or has_p:
        c = "," if has_c else "."
        mant, e = s, ""
        m = re.match(r"^(.*?)([eE][+-]?\d+)$", s)
        if m:
            mant, e = m.group(1), m.group(2)
        if mant.count(c) > 1:
            if not _grouped(mant, c):
                raise ValueError(f"{text!r} is not a number")
            s = mant.replace(c, "") + e
        else:
            whole, _, frac = mant.partition(c)
            thousands = len(frac) == 3 and frac.isdigit() and _grouped(mant, c) and not e
            if thousands and c != dec:
                s = whole + frac  # 1,000 where the point is the decimal sign: a thousand
            else:
                s = whole + "." + frac + e
    if not _PLAIN.match(s):
        raise ValueError(f"{text!r} is not a number")
    return float(s)
