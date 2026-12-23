"""23 Dec 2026 (Codex's retest, P2-02): fibers pasted from a spreadsheet of any country.  What can be read two ways is asked, never
guessed; a row that is no fiber is named with its number and why; many rows are shown first; a paste is one step to undo."""
import random
import time

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets  # noqa: E402

from structstudio.app import fiber_text as FT  # noqa: E402
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from test_fiber_hinge_independent_20261223 import _model  # noqa: E402

MATS = ["C28", "SD40", "คอนกรีต ก"]


@pytest.mark.parametrize("text,want", [
    ("0.01\t0.1\t-0.2\tSD40", [-0.2, 0.1, 0.01, "SD40"]),
    ("0,01\t0,1\t-0,2\tSD40", [-0.2, 0.1, 0.01, "SD40"]),  # (a decimal comma: 0,01 can be nothing else)
    ("1.5e-3\t1E-1\t-2.0e-1\tsd40", [-0.2, 0.1, 0.0015, "SD40"]),
    ("1,5e-3\t1,0E-1\t-2,0e-1\tC28", [-0.2, 0.1, 0.0015, "C28"]),
    ("0.01\t0.1\t\u22120.2\tSD40", [-0.2, 0.1, 0.01, "SD40"]),  # (the minus sign of a document)
    ("\ufeff0.01\u00a0\t 0.1 \t-0.2\t คอนกรีต ก ", [-0.2, 0.1, 0.01, "คอนกรีต ก"]),
    ("\uff10.\uff10\uff11\t0.1\t-0.2\tC28", [-0.2, 0.1, 0.01, "C28"]),  # (full-width digits)
    ("0,01;0,1;-0,2;C28", [-0.2, 0.1, 0.01, "C28"]),
    ("0.01, 0.1, -0.2, C28", [-0.2, 0.1, 0.01, "C28"]),
    ("0.01\t0.1\t-0.2", [-0.2, 0.1, 0.01, "C28"]),  # (no material: the one given)
    ("1,250.5\t100.0\t-200.0\tC28", [-200.0, 100.0, 1250.5, "C28"]),
])
def test_one_row(text, want):
    got = FT.read(text, MATS, "C28")
    assert got.problems == [] and got.ambiguous is None
    assert got.rows[0][:3] == pytest.approx(want[:3], rel=1e-12) and got.rows[0][3] == want[3]


def test_a_number_read_two_ways_is_asked():
    text = "1,250\t100\t-200\tC28"
    got = FT.read(text, MATS, "C28")
    assert got.ambiguous == "1,250" and got.rows == [] and got.problems[0][0] == 1
    assert FT.read(text, MATS, "C28", ",").rows[0][2] == 1.25
    assert FT.read(text, MATS, "C28", ".").rows[0][2] == 1250.0
    # another row that shows the sign settles it
    assert FT.read(text + "\n0,5\t0\t0\tC28", MATS, "C28").rows[0][2] == 1.25
    assert FT.read(text + "\n0.5\t0\t0\tC28", MATS, "C28").rows[0][2] == 1250.0


@pytest.mark.parametrize("row,why", [
    ("abc\t0\t0\tC28", "area 'abc' is not a number"), ("0.1\t0", "no coordinate 2"), ("0\t0\t0\tC28", "over 0"),
    ("-1\t0\t0\tC28", "over 0"), ("0.1\t0\t0\tC99", "no material 'C99' in the model"), ("nan\t0\t0\tC28", "not a number"),
    ("inf\t0\t0\tC28", "not a number"), ("0.1\t\t0\tC28", "no coordinate 3"), ("1e999\t0\t0\tC28", "not a number")])
def test_a_row_that_is_none_is_named(row, why):
    got = FT.read("0.1\t0\t0\tC28\n\n" + row + "\n0.2\t0\t0\tC28\n", MATS, "C28")
    assert len(got.rows) == 2 and len(got.problems) == 1
    n, said = got.problems[0]
    assert n == 3 and why in said  # (the line as in the spreadsheet: the empty one counted)
    assert f"Row 3: {said}" in FT.told(got.problems)


# ------------------------------------------------------------------ the window
@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, monkeypatch):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    doc = Document(_model(typed=True, cells=4))
    d = HG.FibersDialog(doc, None, doc.model.hinge_properties["H"].fibers)
    d.said, d.doc_ = said, doc
    yield d
    d.close()


def _text(n, bad=0, seed=1):
    rnd = random.Random(seed)
    rows = [f"{rnd.uniform(1e-5, 1e-3):.9f}\t{rnd.uniform(-.2, .2):.9f}\t{rnd.uniform(-.2, .2):.9f}\t{rnd.choice(['C28', 'SD40'])}"
            for _ in range(n)]
    at = sorted(rnd.sample(range(n), bad))
    for k, i in enumerate(at):
        rows[i] = "x\t0\t0\tC28" if k % 2 else "0.001\t0\t0\tNo such"
    return "\n".join(rows), [i + 1 for i in at]


@pytest.mark.parametrize("n,bad", [(1, 0), (100, 3), (5000, 7), (10000, 12)])
def test_rows_pasted_undone_and_done_again(window, n, bad):
    d = window
    before = d.fibers()
    text, at = _text(n, bad)
    want = FT.read(text, d.materials, "C28").rows
    t0 = time.perf_counter()
    d.take(text)
    took = time.perf_counter() - t0
    after = d.fibers(strict=True)
    assert len(after) == len(before) + n - bad
    for f, w in zip(after[len(before):], want):
        assert f[:3] == pytest.approx(w[:3], rel=1e-7) and f[3] == w[3]
    if bad:
        assert f"{bad} row(s) not read:" in d.said[0] and f"Row {at[0]}: " in d.said[0]
    else:
        assert not d.said
    d.undo()
    assert d.fibers() == before
    d.redo()
    assert d.fibers() == after
    assert took < 20.0


def test_many_rows_are_shown_first(window, monkeypatch):
    d, asked = window, []
    before = d.fibers()
    text, _ = _text(300)
    QtWidgets.QApplication.clipboard().setText(text)
    for answer in (QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes):
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or answer)
        d.paste()
        assert len(d.fibers()) == len(before) + (300 if answer == QtWidgets.QMessageBox.Yes else 0)
    assert "Add 300 fibers?" in asked[0] and "Total area" in asked[0]


@pytest.mark.parametrize("pick,more", [("Skip them", 1), ("Add again", 3), (None, 0)])
def test_rows_already_there_are_asked_about(window, monkeypatch, pick, more):
    d = window
    have = d.fibers()
    text = "\n".join(f"{a!r}\t{z!r}\t{y!r}\t{m}" for y, z, a, m in have[:2]) + "\n0.001\t0.0123\t0.0321\tC28"
    QtWidgets.QApplication.clipboard().setText(text)
    asked = []

    def press(box):
        asked.append(box.text())
        b = next((b for b in box.buttons() if b.text() == pick), box.button(QtWidgets.QMessageBox.Cancel))
        QtCore.QTimer.singleShot(0, b.click)
        return real(box)
    real = QtWidgets.QMessageBox.exec
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", press)
    d.paste()
    assert asked == ["2 of 3 fibers are already in the list."]
    assert len(d.fibers()) == len(have) + more


def test_the_doubtful_number_is_asked_in_the_window(window, monkeypatch):
    d = window
    n = len(d.fibers())
    QtWidgets.QApplication.clipboard().setText("1,250\t100\t-200\tC28")
    real = QtWidgets.QMessageBox.exec

    def press(box):
        assert box.text() == "What is 1,250?"
        QtCore.QTimer.singleShot(0, next(b for b in box.buttons() if b.text() == "1.250").click)
        return real(box)
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", press)
    d.paste()
    assert d.fibers()[n][2] == 1.25


def test_a_cell_half_typed_survives_sorting_and_pasting(window):
    """It became 0 with the rest of its row."""
    d = window
    d.tab.item(0, 0).setText("0.0x")
    z = d.tab.item(0, 1).text()
    d.sort(0)
    row = next(i for i in range(d.tab.rowCount()) if d.tab.item(i, 0).text() == "0.0x")
    assert d.tab.item(row, 1).text() == z
    d.take("0.001\t0.01\t0.02\tC28")
    assert d.tab.item(row, 0).text() == "0.0x"
    d.undo(), d.undo(), d.undo()
    assert d.tab.item(0, 0).text() != "0.0x"
    d.fibers(strict=True)


def test_cancel_save_open_and_units(app, tmp_path):
    from structstudio.model import Model
    from structstudio.units import UnitSystem
    doc = Document(_model(typed=True, cells=4))
    P = doc.model.hinge_properties["H"]
    was = [list(f) for f in P.fibers]
    d = HG.FibersDialog(doc, None, P.fibers)
    d.take("0.001\t0.0123\t0.0321\tC28")
    d.reject()
    assert [list(f) for f in P.fibers] == was
    d = HG.FibersDialog(doc, None, P.fibers)
    d.take("0.001\t0.0123\t0.0321\tC28")
    P.fibers = d.fibers(strict=True)
    doc.model.to_json(str(tmp_path / "f.json"))
    m = Model.from_json(str(tmp_path / "f.json"))
    assert m.hinge_properties["H"].fibers[-1][:3] == pytest.approx([0.0321, 0.0123, 0.001])
    m = m.convert_units(UnitSystem("N", "mm"))
    assert m.hinge_properties["H"].fibers[-1][:3] == pytest.approx([32.1, 12.3, 1000.0])
    assert m.hinge_properties["H"].fibers[-1][3] == "C28"
