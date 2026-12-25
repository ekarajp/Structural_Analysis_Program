"""24 Dec 2026 (Codex's Windows retest of build 4b80b2517990, P1-02): a case that did not come to its end is told wherever its results are
used - tables, equilibrium, hinge results, the static curve, the column interaction check, the status line - with how far it came and
whether the structure, a member's limit or the solution stopped it.  A whole case says nothing."""
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from structstudio import analyze  # noqa: E402
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.partial_note import PartialNote, partial_words  # noqa: E402
from structstudio.model import LoadCombination  # noqa: E402
from test_axial_limits_20261224 import bar  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module", params=(150.0, 90.0), ids=("stopped", "whole"))
def doc(request, app):
    m = bar(control="Load", load=request.param, n=8)
    m.load_combinations["C1"] = LoadCombination("C1").add("PU", 1.0)
    d = Document(m)
    d.results = analyze(m, ["PU"])
    d.stopped = request.param > 100
    return d


def _notes(w):
    return [n for n in w.findChildren(PartialNote)]


def _said(doc, w):
    (n,) = _notes(w)
    if doc.stopped:
        assert not n.isHidden() and "PU: stopped early at 66.7 % of what was asked - at a member's axial limit (physical)" in n.text()
    else:
        assert n.isHidden() and n.text() == ""


def test_the_status_line(doc):
    code, text = doc.results_status()
    # (25 Dec 2026, changed on purpose - Codex B5: how far and why as well, not only which case)
    assert (code, text) == (("stopped", "Incomplete: PU 66.7 % (axial limit)") if doc.stopped else ("current", "Results: current"))


def test_tables_and_equilibrium(doc):
    from structstudio.app.equilibrium_ui import EquilibriumDialog
    from structstudio.app.panels import ResultsPanel
    p = ResultsPanel(doc)
    p.show()
    p._on_change("results")
    for case in ("PU", "C1"):
        p.case_box.setCurrentText(case)
        _said(doc, p)
        info = p.export_info()
        assert ("partial" in info["results"]) == doc.stopped
    p.close()
    e = EquilibriumDialog(doc.results)
    _said(doc, e)
    e.close()


def test_the_nonlinear_windows(doc):
    d = HG.HingeResultsDialog(doc)
    _said(doc, d)
    d.reject()
    c = HG.PerformanceCheckDialog(doc, "PU", 0)
    _said(doc, c)
    c.reject()


def test_the_static_curve(app):
    """A push that cannot reach its target: said, in red, and the curve that there is still shown."""
    m = bar(target=0.005)
    d = Document(m)
    d.results = analyze(m, ["PU"])
    d.stopped = False
    w = HG.PushoverCurveDialog(d)
    _said(d, w)
    w.reject()
    h = d.results.cases["PU"].history
    h["failed"], h["failure"] = "the end", {"cause": "iterations"}
    h["steps"] = h["steps"][:5]
    w = HG.PushoverCurveDialog(d)
    (n,) = _notes(w)
    assert not n.isHidden() and "at 50 % of what was asked - no convergence (numerical)" in n.text() and w.table.rowCount() == 6
    w.reject()


def test_the_interaction_check(doc):
    from structstudio.app.interaction_dialog import InteractionDialog
    from test_fiber_with_hinges_20261224 import column
    m = column(None, P=100.0)
    m.load_combinations["C1"] = LoadCombination("C1").add("G", 1.0)
    r = analyze(m, ["G"])
    if doc.stopped:
        r.cases["G"].history["failed"], r.cases["G"].history["failure"] = "the end", {"cause": "mechanism"}
    d = InteractionDialog(m, ["F"], results=r)
    (n,) = _notes(d)
    assert n.isHidden() is not doc.stopped and (not doc.stopped or "mechanism (physical)" in n.text() and "design" in n.text()), n.text()
    d.close()


def test_words_of_nothing():
    assert partial_words(None, "PU") == ""
