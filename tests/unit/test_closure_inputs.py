"""Verification input provenance. Raw imports and reference results never change."""
import hashlib
from pathlib import Path

import pytest

from structstudio import analyze, verification as v
from structstudio.diagnostics import AnalysisError
from structstudio.io import import_model

DATA = Path(__file__).resolve().parents[1] / "verification" / "data" / "etabs"
TABLE = DATA / "tables" / "Example 02.ETABS.tables.txt"
SOURCE = DATA / "Example02.e2k"


def _pair(tmp_path):
    folder = tmp_path / "tables"
    folder.mkdir()
    table = folder / "trial.tables.txt"
    source = tmp_path / "paired.e2k"
    table.write_bytes(TABLE.read_bytes())
    source.write_bytes(SOURCE.read_bytes())
    return table, source


def _bind(table, source, basename=None):
    def sha(f):
        return hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    table.with_suffix(".txt.inputs.toml").write_text(
        f'load_patterns_from = "{basename or source.name}"\n'
        f'tables_sha256 = "{sha(table)}"\nsource_sha256 = "{sha(source)}"\n', encoding="utf8")


def test_qa02_bound_input_reaches_every_comparison_but_raw_import_stays_blocked():
    before = TABLE.read_bytes(), SOURCE.read_bytes()
    raw = import_model(str(TABLE))
    assert len(raw.losses) == 6
    with pytest.raises(AnalysisError) as exc:
        analyze(raw.model)
    assert exc.value.code == "IMPORT_INCOMPLETE"
    rows = v.compare_example("Example02", str(TABLE), str(DATA / "results"))
    # All original comparisons plus the combination base envelope, both extremes.
    counts = {"joint displacement": 24, "frame forces": 450, "base reaction": 3}
    expected = {(case, q): n for case in ("I", "II", "III", "A", "B", "C", "SPEC2")
                for q, n in counts.items()}
    expected.update({("COMB1", q): 2 * n for q, n in counts.items()})
    expected["Modal", "period"] = 3
    assert len(rows) == len(expected)
    assert {(r.case, r.quantity): r.n for r in rows} == expected
    assert all(r.n > 0 and r.rel < 2e-3 for r in rows)
    assert all(any("Example02.e2k" in note and "SHA-256" in note for note in r.notes) for r in rows)
    assert "Example02.e2k" in v.format_table(rows)
    assert not v.evidence_problems(rows, str(TABLE.parent), ["Example02"], str(DATA / "results"), structural=True)
    assert (TABLE.read_bytes(), SOURCE.read_bytes()) == before


def test_unbound_neighbour_never_supplies_missing_patterns(tmp_path):
    table, source = _pair(tmp_path)
    source.rename(tmp_path / "trial.e2k")
    with pytest.raises(AnalysisError) as exc:
        v.compare_example("Example02", str(table), str(DATA / "results"))
    assert exc.value.code == "IMPORT_INCOMPLETE"


@pytest.mark.parametrize("what", ["table", "source", "path", "missing", "name", "units", "factor", "geometry"])
def test_qa02_inconsistent_or_stale_pair_refused(tmp_path, what):
    table, source = _pair(tmp_path)
    for key, old, new in [
        ("name", b"ModelName=EX2", b"ModelName=EX3"),
        ("units", b"CurrUnits=kip_in_F", b"CurrUnits=N_mm_C"),
        ("factor", b"LoadName=I   LoadSF=1", b"LoadName=I   LoadSF=2"),
        ("geometry", b"X=0   Y=0   Z=432", b"X=0   Y=0   Z=433"),
    ]:
        if what == key:
            assert old in table.read_bytes()
            table.write_bytes(table.read_bytes().replace(old, new, 1))
    _bind(table, source, "../paired.e2k" if what == "path" else None)
    if what in ("table", "source"):
        f = table if what == "table" else source
        f.write_bytes(f.read_bytes() + b"\n")
    if what == "missing":
        source.rename(tmp_path / "moved.e2k")
    with pytest.raises(ValueError, match="Verification input"):
        v.compare_example("Example02", str(table), str(DATA / "results"))


def test_qa02_order_check_on_bound_tables_with_unrelated_name(tmp_path):
    table, source = _pair(tmp_path)
    _bind(table, source)
    csv = tmp_path / "audit.modal_periods.csv"
    ref = v.read_csv(str(DATA / "results/Example02.modal_periods.csv"))
    lines = ["Modal,1," + ref[0]["Period"], "Modal,3," + str(1.1 * float(ref[2]["Period"]))]
    for ordered in (lines, lines[::-1]):
        csv.write_text("Case,Mode,Period\n" + "\n".join(ordered) + "\n", encoding="utf8")
        result, = v.compare_example("audit", str(table), str(tmp_path))
        assert result.n == 2 and result.rel == pytest.approx(1/11, abs=1e-9)


@pytest.mark.parametrize("mode", ["1", "1.0", "1e0"])
def test_duplicate_modes_are_not_independent_evidence(tmp_path, etabs02_complete_tables, mode):
    path = tmp_path / "Repeated.modal_periods.csv"
    path.write_text("Case,Mode,Period\nModal,1,0.44135\nModal," + mode + ",0.44135\n", encoding="utf8")
    with pytest.raises(ValueError, match="duplicate mode"):
        v.compare_example("Repeated", str(etabs02_complete_tables), str(tmp_path))
