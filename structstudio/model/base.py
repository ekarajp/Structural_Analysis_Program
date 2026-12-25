"""Shared helpers for model objects.

Model objects are plain dataclasses.  Numeric fields carry a ``quantity``
entry in their field metadata so the model can be converted between unit
systems and so the mesher knows how to convert a value to SI.
"""
from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass, field, fields
from typing import Any, Optional

from ..units import UnitSystem


def q(quantity: str, default: Any = 0.0, **kw):
    """Declare a numeric dataclass field with a physical quantity."""
    kw.setdefault("metadata", {})
    kw["metadata"] = {**kw["metadata"], "quantity": quantity}
    if callable(default) and not isinstance(default, (int, float)):
        return field(default_factory=default, **kw)
    return field(default=default, **kw)


def qlist(quantity: str, default_factory, **kw):
    kw.setdefault("metadata", {})
    kw["metadata"] = {**kw["metadata"], "quantity": quantity}
    return field(default_factory=default_factory, **kw)


class ModelError(Exception):
    """A structured model/analysis error with a machine readable code."""

    def __init__(self, code: str, message: str, path: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.path = path

    def to_dict(self) -> dict:
        d = {"code": self.code, "message": self.message}
        if self.path:
            d["path"] = self.path
        return d


class BadFileError(ModelError, ValueError):
    """A model file that cannot be read whole (25 Dec 2026): what is wrong and where; nothing of it is taken."""


# what an object may carry beside its fields: the fields of a newer version (kept and written
# back as read), and which object it is (see identity)
HIDDEN = ("_unknown_fields", "_uid")
_UIDS = itertools.count(1)


def at_most(x: float, limit: float, rel: float = 1e-9) -> bool:
    """``x <= limit`` for a limit of a code or a rule: a value that is the limit but for the last
    digits a change of units leaves (40 MPa as 39.99999999999999) is the limit - the answer
    must not change with the units of the model (QA Recheck-1853 DS01 / DS02 / DS08)."""
    return x <= limit + rel * abs(limit)


def at_least(x: float, limit: float, rel: float = 1e-9) -> bool:
    """``x >= limit``, the limit taken as in :func:`at_most`."""
    return x >= limit - rel * abs(limit)


def identity(obj) -> Optional[int]:
    """Which object this is, apart from its name: a number of its own, kept through edits,
    undo / redo and a change of units, never written to a file.  An object that was deleted
    and another one made with its name: another number (an open form of the first must not
    write into the second - 2026-12-12).  None for None."""
    if obj is None:
        return None
    uid = obj.__dict__.get("_uid")
    if uid is None:
        uid = obj.__dict__["_uid"] = next(_UIDS)
    return uid


def convert_dataclass(obj, src: UnitSystem, dst: UnitSystem):
    """Return a copy of ``obj`` with all quantity-tagged fields converted."""
    if src == dst:
        return obj
    hook = getattr(obj, "convert_units", None)
    out = hook(src, dst) if callable(hook) else convert_tagged(obj, src, dst)
    return _carry(obj, out)


def _carry(obj, out):
    """``out`` is ``obj`` in other units: what ``obj`` carries beside its fields goes with it."""
    if out is not obj and hasattr(out, "__dict__") and hasattr(obj, "__dict__"):
        for key in HIDDEN:
            if key in obj.__dict__ and key not in out.__dict__:
                out.__dict__[key] = obj.__dict__[key]
    return out


def convert_tagged(obj, src: UnitSystem, dst: UnitSystem):
    """The quantity-tagged fields (and nested dataclasses) of ``obj`` converted;
    the default of :func:`convert_dataclass`, also for ``convert_units`` hooks."""
    if src == dst:
        return obj
    changes = {}
    for f in fields(obj):
        quantity = f.metadata.get("quantity")
        value = getattr(obj, f.name)
        if quantity is None:
            if dataclasses.is_dataclass(value):
                changes[f.name] = convert_dataclass(value, src, dst)
            elif isinstance(value, list) and value and dataclasses.is_dataclass(value[0]):
                changes[f.name] = [convert_dataclass(v, src, dst) for v in value]
            elif isinstance(value, dict) and value and all(dataclasses.is_dataclass(v) for v in value.values()):
                changes[f.name] = {k: convert_dataclass(v, src, dst) for k, v in value.items()}
            continue
        if value is None:
            continue
        ratio = src.factor(quantity) / dst.factor(quantity)
        if isinstance(value, (list, tuple)):
            changes[f.name] = type(value)(None if v is None else v * ratio for v in value)
        elif isinstance(value, dict):
            changes[f.name] = {k: v * ratio for k, v in value.items()}
        else:
            changes[f.name] = value * ratio
    return _carry(obj, dataclasses.replace(obj, **changes))


def to_dict(obj) -> Any:
    """Recursively convert dataclasses to JSON compatible dicts."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        d = {"_type": type(obj).__name__}
        for f in fields(obj):
            d[f.name] = to_dict(getattr(obj, f.name))
        extra = obj.__dict__.get("_unknown_fields")  # fields of a newer version, kept as read
        if extra:
            for k, v in extra.items():
                d.setdefault(k, v)
        return d
    if isinstance(obj, dict):
        return {str(k): to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    return obj


__all__ = ["q", "qlist", "ModelError", "convert_dataclass", "convert_tagged", "to_dict", "dataclass", "field"]
