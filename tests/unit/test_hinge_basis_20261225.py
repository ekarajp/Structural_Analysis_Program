"""(25 Dec 2026, Codex 5.1, 5.3) What a generated hinge's values rest on - the standard and its row, the gravity P and V, where each is
from, what is typed over and in place of what - in the window and in its file; and the list of a property's changes."""
import csv
import os
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app import standard_marks as SM  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.mesh.mesher import build_analysis_model  # noqa: E402
from test_standard_marks_20261225 import _made, _mixed, _open, _run  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _list(m, frame="B0", at=1.0):
    m.assign_hinge(frame, "H", at)
    d = HG.GeneratedHingesDialog(m, None, Document(m))
    assert [r["error"] for r in d.rows] == [None]
    return d, {r["Item"]: r for r in d.for_file()}


def test_a_concrete_beam(app):
    """Statics: the shear of 24.192 kN of own weight, more at the end with the larger moment; V = Vg + (112.3 + 249.1) / 5.6."""
    m = _mixed()
    p = _made(m, "concrete", "Beam", 0)
    p.table["set"] = {"C": 0.02}
    d, got = _list(m)
    assert got["Values by"]["Used"] == "ASCE 41-17" and "Table 10-7 i" in got["Values by"]["Source"]
    Vg, V = got["Gravity V"], got["Shear V"]
    assert Vg["Unit"] == V["Unit"] == "kN" and 12.096 < Vg["Used"] < 13.0 and "QD + 0.25 QL + QS" in Vg["Source"]
    assert V["Used"] == pytest.approx(Vg["Used"] + (got["Force SF +"]["Used"] + got["Force SF -"]["Used"]) / 5.6, rel=1e-6)
    c = got["C, plastic, User Defined"]
    assert (c["Used"], c["Unit"], c["Source"]) == (0.02, "rad", "in place of 0.025 / 0.0238809")
    assert "Gravity P (compression +)" not in got  # (a beam's row takes none)
    words = [d.detail.item(r, 0).text() for r in range(d.detail.rowCount())]
    assert {"Values by", "Gravity V (kN)", "C, plastic, User Defined (rad)"} <= set(words) and d.detail.columnCount() == 4


def test_given_by_hand_is_said(app):
    m = _mixed()
    _made(m, "concrete", "Beam", 0).table["inputs"]["V"] = 90.0
    _d, got = _list(m)
    assert (got["Shear V"]["Used"], got["Shear V"]["Source"]) == (90.0, "User Defined") and "Gravity V" not in got


def test_no_loads_no_gravity(app):
    m = _mixed()
    _made(m, "concrete", "Beam", 0)
    m.load_patterns.pop("Dead")
    _d, got = _list(m)
    assert (got["Gravity V"]["Used"], got["Gravity V"]["Source"]) == (0.0, "no dead or live load pattern")


def test_steel_beam_and_its_sign(app):
    m = _mixed()
    _made(m, "steel", "Beam", 0)
    _d, got = _list(m, "SB")
    P = HL.gravity_P(m, build_analysis_model(m), "SB")[0]
    assert got["Gravity P (compression +)"]["Used"] == pytest.approx(P / 1e3) and got["Values by"]["Used"] == "AISC 342-22"


def test_dpt_en_and_ones_own(app):
    m = _mixed()
    p = _made(m, "concrete", "Beam", 1)
    p.points[1], p.points[2] = (0.03, 1.0), (0.03, 0.2)
    _d, got = _list(m)
    assert "Table 7.3-1" in got["Values by"]["Source"] and got["C, plastic, User Defined"]["Source"] == "in place of 0.025"
    m = _mixed()
    _made(m, "concrete", "Beam", 2).table["set"] = {"hard": 1.1}
    _d, got = _list(m)
    assert got["Values by"]["Used"] == "EN 1998-3" and (got["C / B, User Defined"]["Used"], got["C / B, User Defined"]["Source"]) == (1.1, "in place of 1")
    m = _mixed()
    _made(m, "concrete", "Beam", 3)
    assert _list(m)[1]["Values"]["Used"] == "User Defined"


def test_the_changes_of_a_property(app, tmp_path):
    m = _mixed()
    _made(m, "concrete", "Beam", 1)
    d = _open(m)
    assert d.marks.list_btn.isVisible() and not d.marks.list_btn.isEnabled() and d.marks.changes() == []
    d.acc_pos[0].setValue(0.008)
    d.hyst.setCurrentText("Pivot")
    next(d.pts.item(r, 2) for r in range(9) if d.pts.item(r, 0).text() == "C").setText("0.03")
    _run()
    assert d.marks.list_btn.isEnabled()
    rows = d.marks.changes()
    assert set(rows) == {("Immediate Occupancy, positive", "0.01", "0.008", "DPT 1303-57"), ("Hysteresis", "Takeda", "Pivot", "program default"),
                         ("C, Rotation/SF", "0.025", "0.03", "DPT 1303-57")}
    x = SM.ChangesDialog("H", rows)
    x.write(str(tmp_path / "c.csv"))
    got = list(csv.reader(open(tmp_path / "c.csv", encoding="utf-8-sig")))
    assert got[0] == ["Property", "Item", "Standard", "User Defined", "Standard from"] and len(got) == 4 and got[1][0] == "H"
    d.marks.button.click()
    _run()
    assert d.marks.changes() == [] and not d.marks.list_btn.isEnabled()


def test_every_marked_field_has_its_words(app):
    from test_hinge_window_steady_20261225_gui import KINDS, _type
    for mat, use, std in KINDS:
        m = _mixed()
        _made(m, mat, use, std)
        d = _open(m)
        for k, w in d.marks.fields.items():
            if w.isVisibleTo(d) and w.isEnabled() and k not in ("b_brittle", "b_ductile"):
                _type(w)
        _run()
        rows = d.marks.changes()
        assert rows and all(a and b != "" and c != "" and s for a, b, c, s in rows), (mat, use, std, rows)
        assert len({r[0] for r in rows}) == len(rows), rows  # (no two under one name)
        d.close()
