"""Plastic hinge length of a fiber P-M2-M3 hinge (22 Dec 2026): typed (0: half the depth), Paulay &
Priestley 1992 Eq. 3.60 (lp = 0.08 l + 0.022 db fy, MPa) or Priestley, Calvi & Kowalsky 2007 Eq. 4.30,
4.31 (LSP = 0.022 fye dbl; Lp = k LC + LSP >= 2 LSP; k = 0.2 (fu/fy - 1) <= 0.08) - kept apart.  The
expected values are worked by hand from the bars of the member (12 DB20, SD40: fy 390 MPa)."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_pm_hinges_20261221 import _column, app  # noqa: E402,F401

from structstudio import analyze  # noqa: E402
from structstudio.engine.nonlinear import hinges as H  # noqa: E402
from structstudio.model.base import ModelError  # noqa: E402
from structstudio.model.nonlinear import HingeProperty  # noqa: E402


def test_the_two_rules_by_hand():
    # Paulay & Priestley 1992 Example 3.3: l 4 m, D28, fy 300 MPa -> 0.505 m (p. 142)
    lp, note = H.plastic_hinge_length("PP1992", 4.0, 0.028, 300e6)
    assert lp == pytest.approx(0.08 * 4 + 0.022 * 0.028 * 300, rel=1e-12) and lp == pytest.approx(0.505, abs=1e-3)
    assert "Eq. 3.60" in note
    # PCK 2007: fu/fy 1.35 -> k 0.07; LSP 0.022 x 1.1 x 400 x 0.025 = 0.242; Lp = 0.07 x 5 + 0.242 (> 2 LSP)
    lp, note = H.plastic_hinge_length("PCK2007", 5.0, 0.025, 400e6, fu=1.35 * 400e6, fye=1.1 * 400e6)
    assert lp == pytest.approx(0.07 * 5.0 + 0.022 * 440 * 0.025, rel=1e-12) and "4.31" in note
    # k capped at 0.08 (fu/fy 1.6) and Lp >= 2 LSP (short LC)
    lp, _ = H.plastic_hinge_length("PCK2007", 3.0, 0.025, 400e6, fu=1.6 * 400e6, fye=400e6)
    assert lp == pytest.approx(0.08 * 3.0 + 0.022 * 400 * 0.025, rel=1e-12)
    lp, _ = H.plastic_hinge_length("PCK2007", 0.5, 0.025, 400e6, fu=1.25 * 400e6, fye=400e6)
    assert lp == pytest.approx(2 * 0.022 * 400 * 0.025, rel=1e-12)
    with pytest.raises(ValueError, match="fu"):
        H.plastic_hinge_length("PCK2007", 3.0, 0.025, 400e6, fu=0.0, fye=400e6)


def _lp_of(m):
    r = analyze(m, ["G", "PX"])
    return r.hinge_results("PX")[0]["HingeLength"]


def test_fiber_hinge_takes_the_rule_with_the_members_bars():
    m = _column(HingeProperty("F", "PMM", fiber_from_member=True, hinge_length_rule="PP1992", lc_ratio=1.0),
                0.0, target=0.02, n=8)
    fy = m.materials["SD40"].fy * m.units.factor("stress")
    db = m.rebar_sizes["DB20"].diameter * m.units.factor("length")
    want = 0.08 * 3.0 + 0.022 * db * fy / 1e6  # (a 3 m cantilever: LC = 1.0 x 3 m)
    assert _lp_of(m) * m.units.factor("length") == pytest.approx(want, rel=1e-9)
    mat = m.materials["SD40"]
    mat.fu = 1.25 * mat.fy
    m.hinge_properties["F"].hinge_length_rule = "PCK2007"
    m.hinge_properties["F"].fye_ratio = 1.1
    lsp = 0.022 * 1.1 * fy / 1e6 * db
    assert _lp_of(m) * m.units.factor("length") == pytest.approx(max(0.05 * 3.0 + lsp, 2 * lsp), rel=1e-9)
    # typed (0: half the depth 0.4 m)
    m.hinge_properties["F"].hinge_length_rule = ""
    assert _lp_of(m) * m.units.factor("length") == pytest.approx(0.2, rel=1e-9)


def test_rule_without_the_needed_data_is_refused():
    m = _column(HingeProperty("F", "PMM", fiber_from_member=True, hinge_length_rule="PCK2007"), 0.0, n=4)
    m.materials["SD40"].fu = None
    with pytest.raises(Exception, match="fu"):
        analyze(m, ["G", "PX"])
    m = _column(HingeProperty("F", "PMM", fiber_from_member=True, hinge_length_rule="PP1992"), 0.0, n=4)
    m.frames["C0"].rebar = None
    with pytest.raises(ModelError):
        analyze(m, ["G", "PX"])


def test_define_window_hinge_length_rule(app):  # noqa: F811
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _column(HingeProperty("F", "PMM", fiber_from_member=True), 0.0)
    d = HG.HingePropertiesDialog(Document(m))
    assert not d.fgroup.isHidden()
    d.f_rule.setCurrentIndex(d.f_rule.findData("PCK2007"))
    # (22 Dec 2026, changed on purpose - owner: no clutter; what a rule does not use is not shown, was greyed)
    assert d.f_lp.isHidden() and not d.f_fye.isHidden()
    d.f_lc.setValue(0.5)
    d.f_fye.setValue(1.1)
    d._store()
    p = d.props["F"]
    assert p.hinge_length_rule == "PCK2007" and p.lc_ratio == 0.5 and p.fye_ratio == 1.1
    d.f_rule.setCurrentIndex(d.f_rule.findData("PP1992"))
    assert d.f_fye.isHidden() and not d.f_lc.isHidden()
    d.f_rule.setCurrentIndex(d.f_rule.findData(""))
    assert not d.f_lp.isHidden() and d.f_lc.isHidden()


def test_save_open_keeps_the_rule():
    from structstudio.model.model import Model
    m = _column(HingeProperty("F", "PMM", fiber_from_member=True, hinge_length_rule="PCK2007", lc_ratio=0.5,
                              fye_ratio=1.1), 0.0)
    p = Model.from_json(m.to_json()).hinge_properties["F"]
    assert (p.hinge_length_rule, p.lc_ratio, p.fye_ratio) == ("PCK2007", 0.5, 1.1)
