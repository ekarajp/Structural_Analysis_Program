"""24 Dec 2026 (Codex's Windows retest, C5): a fiber hinge longer than the piece of the member it is on is found the same by Assign,
Check Model, the generated hinges and the run - before, by the last two alone.

The bound is of the member's integration: the hinges' lengths and the elastic length between them add up to the piece's, so the
whole of it is the most (sections.hinge_ends)."""
import dataclasses

import numpy as np
import pytest

import test_fiber_hinge_independent_20261223 as FI
from structstudio import analyze
from structstudio.engine.nonlinear.hinge_place import conflict_issues, conflicts, generated
from structstudio.engine.solvers import Engine
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model import Model, ModelError
from structstudio.model.nonlinear import FrameHingeAssignment as At


def model(*hinges, length=6.0, target=0.01, n=5, **frame):
    """The 6 m cantilever; ``hinges``: (typed length (m), place on the clear length)."""
    m = FI._model(length=length, target=target, n=n)
    h = m.hinge_properties.pop("H")
    m.frames["F"].hinges = []
    for i, (lp, x) in enumerate(hinges):
        m.hinge_properties[f"H{i}"] = dataclasses.replace(h, name=f"H{i}", hinge_length=lp, hinge_length_rule="", curve_length_rel=0.0)
        m.frames["F"].hinges.append(At(f"H{i}", x))
    for k, v in frame.items():
        setattr(m.frames["F"], k, v)
    return m


def verdicts(m):
    """The same model by every way: {way: the message or None}; all of them must say the same."""
    am = build_analysis_model(m)
    fr = m.frames["F"]
    got = {"assign": conflicts(m, am, "F", [m.hinge_properties[h.property] for h in fr.hinges], fr.hinges),
           "check": conflict_issues(m)}
    got = {"assign": got["assign"][0]["message"] if got["assign"] else None, "check": got["check"][0][1] if got["check"] else None}
    e = Engine(m, am)
    got["generated"] = next((r["error"] for r in generated(m, e.am, e.asm) if r["error"]), None)
    try:
        r = analyze(m, ["G", "PU"])
        got["run"] = None
        assert r.cases["PU"].history["failed"] is None
    except ModelError as exc:
        assert "HINGE_LENGTH" in str(exc)
        got["run"] = str(exc).split("HINGE_LENGTH: ", 1)[-1]
    assert got["assign"] == got["check"] == got["generated"] and (got["run"] or "").startswith(got["assign"] or "")
    assert (got["run"] is None) == (got["assign"] is None)
    return got["assign"]


@pytest.mark.parametrize("lp,fits", ((0.6, True), (5.999, True), (6.0, True), (6.001, False), (7.0, False)))
@pytest.mark.parametrize("place", (0.0, 1.0))
def test_up_to_the_whole_member(lp, fits, place):
    said = verdicts(model((lp, place)))
    if fits:
        assert said is None
    else:
        assert said == (f"Frame F: FH1 (Fiber P-M2-M3, {'Start (I)' if not place else 'End (J)'}): its fiber hinges are {lp:g} m long "
                        "and the piece they are on 6 m - shorter hinges")


@pytest.mark.parametrize("a,b,fits", ((3.0, 3.0, True), (3.0, 3.1, False), (0.6, 0.6, True), (6.0, 0.1, False)))
def test_the_two_ends_together(a, b, fits):
    said = verdicts(model((a, 0.0), (b, 1.0)))
    assert (said is None) == fits
    if not fits:
        assert "FH1" in said and "FH2" in said and f"are {a + b:g} m long ({a:g} + {b:g}) and" in said


@pytest.mark.parametrize("place,lp,fits", ((0.5, 3.0, True), (0.5, 3.01, False), (0.25, 4.5, True), (0.25, 4.6, False)))
def test_within_the_member(place, lp, fits):
    """There the member has a joint: the hinge is on the longer of the two pieces."""
    said = verdicts(model((lp, place)))
    assert (said is None) == fits and (fits or f"on {6.0 * max(place, 1.0 - place):g} m - shorter hinges, or fewer joints" in said)


@pytest.mark.parametrize("lp,fits", ((5.2, True), (5.3, False)))
def test_between_rigid_ends(lp, fits):
    """Offsets of 0.5 and 0.3 m, rigid: 5.2 m left."""
    said = verdicts(model((lp, 0.0), auto_end_offsets=False, end_offset_i=0.5, end_offset_j=0.3, rigid_factor=1.0))
    assert (said is None) == fits and (fits or "on 5.2 m" in said)


def test_in_mm_too():
    for lp, fits in ((6.0, True), (6.001, False)):
        m = model((lp, 0.0))
        m2 = m.convert_units("N mm")
        got = conflict_issues(m2)
        assert (got == []) == fits and (fits or "are 6001 mm long and the piece they are on 6000 mm" in got[0][1])


def test_a_member_made_shorter_after_and_a_file_kept_and_opened():
    m = model((5.0, 0.0))
    assert verdicts(m) is None
    m.points["Z"].z = 4.0
    said = verdicts(m)
    assert "are 5 m long and the piece they are on 4 m" in said
    again = Model.from_json(m.to_json())  # (opens, to be put right; not analysed, not cut)
    assert again.hinge_properties["H0"].hinge_length == 5.0 and verdicts(again) == said


def test_the_assign_window(monkeypatch):
    """Refused at OK with both lengths, red in its Check tab; several frames of unlike lengths; undone and done again."""
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    m = model((5.0, 0.0))
    f = m.frames["F"]
    f.hinges = []
    a, b = m.add_point(5, 0, 0, restraints=[True] * 6), m.add_point(5, 0, 4.0)
    g = m.add_frame(a, b, f.section, name="SHORT")
    g.rebar = f.rebar
    doc = Document(m)
    for frames, n in ((["F", "SHORT"], 0), (["F"], 1)):
        d = HG.AssignHingesDialog(doc, frames)
        d.items = [At("H0", 0.0)]
        d._check()
        red = [d.check.item(i, 0).text() for i in range(d.check.rowCount()) if d.check.item(i, 0).toolTip()]
        d.accept()
        assert red == (["SHORT"] if n == 0 else []) and len(doc.model.frames["F"].hinges) == n
        d.deleteLater()
    assert len(said) == 1 and "Frame SHORT" in said[0] and "5 m long" in said[0] and "4 m" in said[0] and "Frame F" not in said[0]
    doc.undo()
    assert doc.model.frames["F"].hinges == []
    doc.redo()
    assert len(doc.model.frames["F"].hinges) == 1 and conflict_issues(doc.model) == [] and app


def test_the_length_it_acts_over_is_the_one_asked():
    """The whole member as one hinge: its curvature at the foot over 6 m - the tip moves by it times 6 x 6 (the section on its own)."""
    m = model((6.0, 0.0), target=0.03, n=30)
    c = analyze(m, ["G", "PU"]).pushover_curve("PU")
    u, V = np.array([q["Displacement"] for q in c]), np.array([q["BaseForce"] for q in c])
    ru, rv = FI._curve(FI.Section(400.0), 6.0, 0.0, 6.0)
    for x in (0.005, 0.015, 0.03):
        assert np.interp(x, u, V) == pytest.approx(np.interp(x, ru, rv), rel=6e-3)
