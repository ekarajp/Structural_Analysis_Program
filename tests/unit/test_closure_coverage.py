"""Coverage checks for verification data. Use fresh CSV files, never edit the exports."""
import csv
from pathlib import Path

import pytest

from structstudio import verification as v


DATA = Path(__file__).resolve().parents[1] / "verification" / "data" / "etabs"
TABLE = DATA / "tables" / "Example 02.ETABS.tables.txt"
NAME = "Example02"


def _compare(tmp_path, suffix, rows):
    path = tmp_path / f"{NAME}.{suffix}.csv"
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return v.compare_example(NAME, str(TABLE), str(tmp_path))


def _refs(suffix, case):
    refs = v.read_csv(str(DATA / "results" / f"{NAME}.{suffix}.csv"))
    return [r for r in refs if r["Case"] == case]


@pytest.mark.parametrize("period", ["nan", "0.1"])
def test_out_of_range_mode_cannot_disappear_beside_a_valid_mode(tmp_path, period):
    rows = _refs("modal_periods", "Modal")
    rows[-1].update(Mode="999", Period=period)
    with pytest.raises(ValueError, match="mode 999"):
        _compare(tmp_path, "modal_periods", rows)


@pytest.mark.parametrize("suffix", ["joint_displacements", "frame_forces"])
def test_unmatched_row_reports_the_id_even_with_other_matches(tmp_path, suffix):
    refs = _refs(suffix, "I")
    refs[0].update(UniqueName="LOST", Label="LOST")
    rows = _compare(tmp_path, suffix, refs)
    issues = v.evidence_problems(rows, str(TABLE.parent), [NAME], str(tmp_path), check_cases=True)
    assert any("LOST" in s and "case I" in s for s in issues), issues
    structural = v.evidence_problems(rows, str(TABLE.parent), [NAME], str(tmp_path), structural=True)
    assert any("case I" in s for s in structural), structural


@pytest.mark.parametrize("suffix,component", [
    ("joint_displacements", "Uy"), ("frame_forces", "P"), ("base_reactions", "FY"),
])
def test_minimum_must_match_its_own_sign_and_magnitude(tmp_path, suffix, component):
    refs = _refs(suffix, "COMB1")
    for row in refs:
        if row["StepType"] == "Min":
            row[component] = str(-float(row[component]))
    result, = _compare(tmp_path, suffix, refs[::-1])
    assert result.rel > 1


@pytest.mark.parametrize("suffix", ["joint_displacements", "base_reactions"])
def test_duplicate_single_values_are_not_more_evidence(tmp_path, suffix):
    row = _refs(suffix, "I")[0]
    with pytest.raises(ValueError, match="duplicate"):
        _compare(tmp_path, suffix, [row, row])


def test_strict_reports_reference_step_that_was_not_compared(tmp_path):
    refs = _refs("frame_forces", "I")[:2]
    refs[0]["StepType"] = "Unsupported"
    rows = _compare(tmp_path, "frame_forces", refs)
    issues = v.evidence_problems(rows, str(TABLE.parent), [NAME], str(tmp_path), check_cases=True)
    assert any("Unsupported" in s for s in issues), issues


def test_strict_still_accepts_partial_exports_of_known_rows(tmp_path):
    refs = _refs("joint_displacements", "I")[:2]
    rows = _compare(tmp_path, "joint_displacements", refs)
    assert not v.evidence_problems(rows, str(TABLE.parent), [NAME], str(tmp_path), check_cases=True)
