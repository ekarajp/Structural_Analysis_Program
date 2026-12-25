"""(24 Dec 2026, Codex P1-02) One line, red, over what is made of the results of a nonlinear case that did not come to its end: which
case, how far, why.  Hidden while every case shown is whole."""
from __future__ import annotations

from PySide6 import QtWidgets


def partial_words(results, names) -> str:
    """"PU: stopped early at 66.7 % of what was asked - ...": of the cases and combinations ``names`` (a name or several); "" for
    whole ones."""
    if results is None or not hasattr(results, "partial"):
        return ""
    out = {}
    for n in [names] if isinstance(names, str) else list(dict.fromkeys(names)):
        out.update(results.partial(n))
    return "; ".join(f"{c}: {t}" for c, t in sorted(out.items()))


SHORT = {"limit": "axial limit", "collapse": "collapse", "mechanism": "mechanism", "unstable": "unstable",
         "numerical": "no convergence", "undecided": "no convergence, cause not decided"}


def partial_cases(results, names=None) -> list:
    """The completion (Results.completion) of the cases among ``names`` (None: all) that did not come to their end."""
    if results is None or not hasattr(results, "partial"):
        return []
    if names is None:
        names = [n for n in results.cases]
    got = dict.fromkeys(c for n in ([names] if isinstance(names, str) else names) for c in results.partial(n))
    return [results.completion(c) for c in got]


def short_words(c: dict) -> str:
    """"PU 66.7 % (axial limit)" for the status bar."""
    from ..results import share_words
    if c["state"] == "collapsed":
        return f"{c['case']} collapsed"
    return f"{c['case']} {'at an unknown share' if c['share'] is None else share_words(c['share'])} ({SHORT.get(c['cause'], '')})"


def long_words(c: dict, model=None) -> str:
    """"PU: stopped early at 66.7 % of what was asked, 100 / 150 kN - at a member's axial limit (physical)"."""
    from ..results import share_words
    q = c["quantity"]
    if c["state"] != "stopped" or not q:
        return f"{c['case']}: {c['text']}"
    k, u = 1.0, {"angle": "rad", "time": "s"}.get(q, "")
    if not u and model is not None:
        from ..display_units import DisplayUnits
        du = DisplayUnits.of(model)
        item = "displacement" if q == "length" else q
        k, u = model.units.factor(q) / du.factor(item, q), du.label(item, q)
    share = "how far is not known" if c["share"] is None else f"at {share_words(c['share'])} of what was asked"
    return f"{c['case']}: stopped early {share}" + (f", {c['reached'] / k:.5g} / {c['asked'] / k:.5g} {u}" if u else "") + \
        (f" - {c['why']}" if c["why"] else "")


class PartialNote(QtWidgets.QLabel):
    def __init__(self, parent=None, use: str = "The results are of the part reached"):
        super().__init__(parent)
        self.use = use
        self.setWordWrap(True)
        self.setStyleSheet("color: #c0392b; font-weight: 600")
        self.hide()

    def show_for(self, results, names) -> str:
        t = partial_words(results, names)
        self.setText(f"{t}. {self.use}." if t else "")
        self.setVisible(bool(t))
        return t
