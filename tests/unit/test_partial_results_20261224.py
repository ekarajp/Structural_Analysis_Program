"""24 Dec 2026 (Codex's Windows retest, P2-02): a run that did not come to its end - how far it came, why, and that whatever is made
of it says so."""
import numpy as np
import pytest

from structstudio import analyze
from structstudio.model import ModelError
from structstudio.model.loads import LoadCombination
from structstudio.provenance import provenance
from structstudio.results.nonlinear_summary import summary
from test_axial_limits_20261224 import K, bar


def _rows(r, case="PU"):
    return {n: v for _g, n, v, _u in summary(r, case)}


@pytest.mark.parametrize("share", (0.1, 0.5, 0.9, 0.995))
def test_how_far_a_load_came(share):
    """Load control on a member that takes 100 kN: 100 / share kN asked."""
    m = bar(control="Load", load=100.0 / share, n=8)
    m.add_load_combination(LoadCombination("C1").add("PU", 1.0)) if hasattr(m, "add_load_combination") else \
        m.load_combinations.update(C1=LoadCombination("C1").add("PU", 1.0))
    m.load_combinations["C2"] = LoadCombination("C2", "Envelope").add("C1", 1.0, True)
    r = analyze(m, ["PU"])
    assert r.reached("PU") == pytest.approx(share, rel=2e-3)
    assert set(r.partial("PU")) == {"PU"} and r.partial("C2") == r.partial("PU") and "stopped early at" in r.partial("PU")["PU"]
    by = _rows(r)
    assert by["Result"] == "Stopped early" and by["Kind"] == "At a member's axial limit (physical)"
    assert by["- of what was asked"] == pytest.approx(100 * share, rel=2e-3)
    assert by["Steps completed"] == int(8 * share) and by["Steps asked"] == 8 and "F0 at the tension" in by["Because"]
    assert by["Unbalance at the end"] is not None and "Displacement control" in by["What it means"]
    said = [i.text() for i in r.issues if "not for design" in i.text()]
    assert len(said) == 2 and all("PU stopped early" in t for t in said)
    info = provenance(m, r, case="C2")
    assert info["results"]["partial"] == r.partial("PU") and "partial" in provenance(m, r)["results"]
    # its results can still be looked at
    assert r.pushover_curve("PU", "UZ")[-1]["BaseForce"] == pytest.approx(100.0, rel=2e-3)


def test_a_whole_case_says_nothing():
    m = bar(control="Load", load=90.0)
    m.load_combinations["C1"] = LoadCombination("C1").add("PU", 1.0)
    r = analyze(m, ["PU"])
    assert r.partial("C1") == {} and r.reached("PU") == pytest.approx(1.0) and "partial" not in provenance(m, r, case="C1")["results"]
    assert _rows(r)["Result"] == "Complete" and not any("not for design" in i.text() for i in r.issues)


def test_a_case_does_not_go_on_from_a_part_of_another():
    m = bar(control="Load", load=150.0, back=-0.005)
    m.load_cases["PB"].control, m.load_cases["PB"].stop_on_failure = "Displacement", False
    r = analyze(m, ["PU", "PB"])
    assert "PB" not in r.cases and any("Case PB not run" in i.text() and "stopped before its end" in i.text() for i in r.issues)


def test_a_collapse_is_told_from_a_solution_that_failed():
    """A brittle column that falls: a collapse, reached to its target with no load - not a failed solution."""
    from test_hinge_solver_retest_20261223 import S
    m = S.G._model(prop=S.G._brittle(True, 0.75), dof="M3", geometric="None", target=0.2)
    m.frames["F"].hinge_no_drop = False
    r = analyze(m, ["PU"])
    by = _rows(r)
    assert by["Result"] == "Collapsed on the way" and r.partial("PU") == {"PU": "collapsed on the way"}
    assert by["- of what was asked"] == pytest.approx(100.0) and np.isfinite(by["No strength from"])


def test_nothing_of_nothing():
    r = analyze(bar(), ["PU"])
    assert r.partial("no such case") == {} and r.reached("no such case") is None and K > 0 and ModelError
