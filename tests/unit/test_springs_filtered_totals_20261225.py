"""25 Dec 2026 (Codex 4.2): the rows a filter leaves have totals of their own beside those of all springs - on the screen and with
what is exported."""
import json
from unittest.mock import patch

import numpy as np
import pytest
from test_springs_round2_20261224_gui import loaded

from structstudio import analyze


@pytest.fixture(scope="module")
def res():
    return analyze(loaded())


def _of_rows(rows):
    """The resultant worked out from the table itself: r x F about the origin, of rows whose axes are the global ones."""
    F = np.array([[r[f"F{k}"] for k in (1, 2, 3)] for r in rows], float)
    M = np.array([[r[f"M{k}"] for k in (1, 2, 3)] for r in rows], float)
    at = np.array([[r[c] for c in "XYZ"] for r in rows], float)
    return [*F.sum(axis=0), *(M + np.cross(at, F)).sum(axis=0)]


@pytest.mark.parametrize("case", ["P", "NL", "U"])
def test_the_rows_kept_are_added_up(res, case):
    rows = res.spring_forces(case)
    whole = res.spring_summary(case)["total"]
    n = range(len(rows))
    assert res.spring_rows_total("Spring forces", case, n) == pytest.approx(whole, abs=1e-6)
    area = [i for i in n if rows[i]["Type"] == "Area"]  # (the mat is flat, its axes the global ones)
    got = res.spring_rows_total("Spring forces", case, area)
    assert 0 < len(area) < len(rows) and got == pytest.approx(_of_rows([rows[i] for i in area]), abs=1e-6)
    assert abs(got[2]) > 1.0 and abs(got[2] - whole[2]) > 1.0  # (not the totals of all said again)
    parts = [res.spring_rows_total("Spring forces", case, [i for i in n if rows[i]["Property"] == p]) for p in {r["Property"] for r in rows}]
    assert len(parts) > 2 and np.sum(parts, axis=0) == pytest.approx(whole, abs=1e-6)
    assert res.spring_rows_total("Spring forces", case, []) == [0.0] * 6
    t = res.spring_totals(case)
    for i, r in enumerate(t):
        assert res.spring_rows_total("Spring totals", case, [i]) == pytest.approx([r[c] for c in ("FX", "FY", "FZ", "MX", "MY", "MZ")])
        mine = [k for k in n if (rows[k]["Type"], rows[k]["Object"]) == (r["Type"], r["Object"])]
        assert res.spring_rows_total("Spring forces", case, mine) == pytest.approx(
            res.spring_rows_total("Spring totals", case, [i]), abs=1e-6)


def test_an_envelope_has_no_total_of_its_rows(res):
    assert res.spring_rows_total("Spring forces", "ENV", [0, 1]) is None and res.spring_rows_total("Spring totals", "ENV", [0]) is None


def test_shown_and_exported_beside_those_of_all(res, tmp_path):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.processEvents()
    from structstudio.app.document import Document
    from structstudio.app.panels import ResultsPanel
    doc = Document(res.model)
    p = ResultsPanel(doc)
    p.show()
    doc.results = res
    doc._emit("results")
    p.table_box.setCurrentText("Spring forces")
    p.case_box.setCurrentText("NL")
    total = len(res.spring_forces("NL"))
    assert p.shown_rows.text() == f"{total} of {total} rows" and p.filtered_text.isHidden()
    every = p.spring_text.text()
    assert every.startswith("All springs totals: ")
    assert p.export_info()["springs"]["filtered_rows_totals"] == pytest.approx(p.export_info()["springs"]["all_springs_totals"], abs=1e-6)
    p.prop_box.setCurrentText("AS1")
    mine = [i for i, r in enumerate(res.spring_forces("NL")) if r["Property"] == "AS1"]
    assert p.shown_rows.text() == f"{len(mine)} of {total} rows" and not p.filtered_text.isHidden()
    assert p.filtered_text.text().startswith("Filtered rows totals: FX ") and "about the origin" in p.filtered_text.text()
    assert p.spring_text.text() == every  # (those of all stay)
    path = tmp_path / "f.csv"
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), "CSV (*.csv)")):
        p.export_table()
    got = json.loads((tmp_path / "f.csv.meta.json").read_text(encoding="utf-8"))["springs"]
    assert (got["rows_shown"], got["rows_total"], got["filter"]) == (len(mine), total, "Property AS1")
    assert list(got["all_springs_totals"].values()) == pytest.approx(res.spring_summary("NL")["total"], abs=1e-6)  # (kN, m both)
    assert list(got["filtered_rows_totals"].values()) == pytest.approx(res.spring_rows_total("Spring forces", "NL", mine), abs=1e-6)
    assert list(got["all_springs_totals"]) == ["FX [kN]", "FY [kN]", "FZ [kN]", "MX [kN-m]", "MY [kN-m]", "MZ [kN-m]"]
    p.prop_box.setCurrentIndex(0)
    assert p.filtered_text.isHidden() and p.shown_rows.text() == f"{total} of {total} rows"
    p.table_box.setCurrentText("Spring totals")  # (its rows are objects)
    p.prop_box.setCurrentText("AS1")
    assert p.filtered_text.text() and "of" in p.shown_rows.text()
    p.table_box.setCurrentText("Base reactions")
    assert "springs" not in p.export_info()
    p.deleteLater()
