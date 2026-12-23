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


# Options > Number Format: "auto" (the system's region), "point" or "comma".  The forms
# and the tables typed into use it; files written (CSV, JSON, CAD ...) always use a point.
MODES = (("auto", "Automatic (system region)"), ("point", "Decimal point: 1234.5"),
         ("comma", "Decimal comma: 1234,5"))
_STATE = {"mode": "auto"}
SETTINGS_KEY = "numbers/decimal_sign"


def set_mode(mode: str) -> None:
    _STATE["mode"] = mode if mode in dict(MODES) else "auto"


def mode() -> str:
    return _STATE["mode"]


def load_mode(settings) -> str:
    """The saved choice (QSettings), applied."""
    try:
        set_mode(str(settings.value(SETTINGS_KEY, "auto") or "auto"))
    except Exception:
        set_mode("auto")
    return mode()


def decimal_sign() -> str:
    """The decimal sign of the forms: "." or "," (Options > Number Format; automatic: the
    system region's, which the program's own number display does not change)."""
    m = _STATE["mode"]
    if m == "point":
        return "."
    if m == "comma":
        return ","
    try:
        from PySide6 import QtCore
        loc = QtCore.QLocale()  # the forms' language ...
        if loc.name() == _STATE.get("display_locale"):
            # ... unless it is the program's own number display (digits 0-9 and '.', set at
            # start whatever the region): then the system region decides
            loc = QtCore.QLocale.system()
        d = loc.decimalPoint()
        return d if d in (".", ",") else "."
    except Exception:  # (no Qt: a point)
        return "."



def _grouped(whole: str, sep: str) -> bool:
    return bool(re.match(_GROUPED.pattern % re.escape(sep), whole))


def parse_number(text: str, decimal: str = None) -> float:
    """The number typed; ValueError when it is none or could be read two ways."""
    s = str(text).strip()
    if not s:
        raise ValueError("no number")
    # a space or an apostrophe may only group the digits by three (1 000 or 1'000 000.5):
    # "1 5" and "1'5" were read as 15 (recheck UI-01) - refused, the field shown
    s = s.replace("\u00a0", " ").replace("\u202f", " ")
    for sp in (" ", "'"):
        if sp in s:
            body = s[1:] if s[:1] in "+-" else s
            whole = re.split(r"[.,eE]", body, maxsplit=1)[0]
            if sp in body[len(whole):] or not _grouped(whole, sp):
                raise ValueError(f"{text!r}: digits grouped wrongly (a space or ' must group them by three)")
    s = s.replace(" ", "").replace("'", "")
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
    x = float(s)
    if x in (float("inf"), float("-inf")):  # (23 Dec 2026: 1e999 was read as infinite)
        raise ValueError(f"{text!r} is too large a number")
    return x


def format_number(value: float, spec: str = "g") -> str:
    """``value`` written as :func:`parse_number` reads it back in the forms' language - the
    decimal sign of the locale (1,234 in German, 1.234 in English), never a thousands
    separator."""
    s = format(float(value), spec)
    return s.replace(".", ",") if decimal_sign() == "," else s


def set_number(field, value: float, spec: str = ".6g") -> None:
    """Put ``value`` in a line edit as text (rounded for the eye) and keep the value itself:
    :func:`get_number` gives it back exactly while the text is left as it was (OK on a form
    only looked at changes nothing - a survey coordinate kept to the last digit)."""
    text = format_number(value, spec)
    field.setText(text)
    field.setProperty("exact_number", (text, float(value)))


def get_number(field) -> float:
    """The number of a line edit filled by :func:`set_number`: the value it was given when
    its text is unchanged, else the number typed (ValueError: none)."""
    kept = field.property("exact_number")
    text = field.text()
    if kept is not None:
        try:
            t0, v0 = kept
            if text.strip() == str(t0).strip():
                return float(v0)
        except (TypeError, ValueError):
            pass
    return parse_number(text)
