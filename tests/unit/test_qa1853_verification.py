"""Independent cantilever and modal comparison regressions."""
import math
from pathlib import Path

import pytest

from structstudio import verification as v

DATA = Path(__file__).resolve().parents[1] / "verification" / "data" / "etabs"
CANTILEVER = """File demo.s2k was saved on m/d/yy at h:mm:ss

TABLE:  "PROGRAM CONTROL"
   ProgramName=SAP2000   Version=24.0.0   CurrUnits="Kip, in, F"

TABLE:  "JOINT COORDINATES"
   Joint=1   CoordSys=GLOBAL   CoordType=Cartesian   XorR=0   Y=0   Z=0
   Joint=2   CoordSys=GLOBAL   CoordType=Cartesian   XorR=120   Y=0   Z=0

TABLE:  "JOINT RESTRAINT ASSIGNMENTS"
   Joint=1   U1=Yes   U2=Yes   U3=Yes   R1=Yes   R2=Yes   R3=Yes

TABLE:  "MATERIAL PROPERTIES 01 - GENERAL"
   Material=S   Type=Steel

TABLE:  "MATERIAL PROPERTIES 02 - BASIC MECHANICAL PROPERTIES"
   Material=S   UnitWeight=0   E1=29000   G12=11154   U12=0.3

TABLE:  "FRAME SECTION PROPERTIES 01 - GENERAL"
   SectionName=C   Material=S   Shape=General   Area=10   I33=100   I22=100   TorsConst=100   AS2=0   AS3=0

TABLE:  "CONNECTIVITY - FRAME"
   Frame=1   JointI=1   JointJ=2

TABLE:  "FRAME SECTION ASSIGNMENTS"
   Frame=1   AnalSect=C

TABLE:  "LOAD PATTERN DEFINITIONS"
   LoadPat=TIP   DesignType=Other   SelfWtMult=0

TABLE:  "JOINT LOADS - FORCE"
   Joint=2   LoadPat=TIP   CoordSys=GLOBAL   F1=0   F2=0   F3=-1.5   M1=0   M2=0   M3=0

END TABLE DATA
"""


def test_qa01_zero_reference_cannot_hide_cantilever_response(tmp_path):
    model = tmp_path / "tip.s2k"
    model.write_text(CANTILEVER, encoding="utf8")
    (tmp_path / "tip.base_reactions.csv").write_text(
        "Case,StepType,FX,FY,FZ\nTIP,Single Value,0,0,0\n", encoding="utf8")
    (tmp_path / "tip.joint_displacements.csv").write_text(
        "Case,StepType,UniqueName,Ux,Uy,Uz,Rx,Ry,Rz\nTIP,Single Value,2,0,0,0,0,0,0\n",
        encoding="utf8")
    rows = v.compare_example("tip", str(model), str(tmp_path))
    by_quantity = {r.quantity: r for r in rows}
    for q, answer in [("base reaction", 1.5),
                      ("joint displacement", 1.5 * 120**3 / (3 * 29000 * 100))]:
        c = by_quantity[q]
        assert c.n == 3
        assert c.max_err == pytest.approx(answer)
        assert c.rel == math.inf, (q, c)


def test_qa02_period_error_is_independent_of_row_order(tmp_path, etabs02_complete_tables):
    samples = v.read_csv(str(DATA / "results" / "Example02.modal_periods.csv"))
    modes = {int(r["Mode"]): float(r["Period"]) for r in samples}
    table = etabs02_complete_tables
    pairs = [(1, modes[1]), (3, modes[3] * 1.1)]
    ratios = []
    for i, order in enumerate((pairs, pairs[::-1])):
        name = f"trial{i}"
        (tmp_path / f"{name}.modal_periods.csv").write_text(
            "Case,Mode,Period\n" + "".join(f"Modal,{k},{p}\n" for k, p in order),
            encoding="utf8")
        rows = v.compare_example(name, str(table), str(tmp_path))
        c, = [r for r in rows if r.quantity == "period"]
        assert c.n == 2
        ratios.append(c.rel)
    assert ratios == pytest.approx([1 / 11, 1 / 11], abs=1e-9)

    assert c.max_err == pytest.approx(modes[3] / 10)
    assert "mode 3" in c.worst


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_qa01_invalid_numbers_cannot_pass(value):
    assert math.isinf(v.Comparison("X", "period", "M", max_err=value).rel)
    assert math.isinf(v.Comparison("X", "period", "M", max_abs_ref=value).rel)


def test_qa01_partial_bad_reference_fails(tmp_path):
    model = tmp_path / "tip.s2k"
    model.write_text(CANTILEVER, encoding="utf8")
    (tmp_path / "tip.base_reactions.csv").write_text(
        "Case,StepType,FX,FY,FZ\nTIP,Single Value,0,nan,1.5\n", encoding="utf8")
    with pytest.raises(ValueError, match="non-finite"):
        v.compare_example("tip", str(model), str(tmp_path))


def test_qa03_empty_and_partial_evidence():
    tables = str(DATA / "tables")
    refs = str(DATA / "results")
    assert v.evidence_problems([], tables, ["Example01"], refs, structural=True)
    partial = [v.Comparison("Example02", q, "I", n=3) for q in ("base reaction", "joint displacement")]
    issues = v.evidence_problems(partial, tables, ["Example02"], refs, structural=True)
    assert any("frame forces" in p for p in issues)
    assert any("period" in p for p in issues)


@pytest.mark.parametrize("args", [[], ["--strict"]])
def test_qa04_cli_never_passes_an_empty_run(tmp_path, args, capsys):
    assert v.main([str(tmp_path), *args]) != 0
    assert v.main([str(tmp_path), "Absent", *args]) != 0
    (tmp_path / "Invalid.tables.txt").write_text("not a model", encoding="utf8")
    assert v.main([str(tmp_path), "Invalid", *args]) != 0
    assert "NOT EVIDENCE" in capsys.readouterr().out


def test_qa04_strict_checks_case_coverage(tmp_path, capsys, etabs02_complete_tables):
    args = ["--strict", "--results", str(tmp_path), str(etabs02_complete_tables.parent), "Example02"]
    csv_path = tmp_path / "Example02.modal_periods.csv"
    assert v.main(args) != 0
    header = "Case,Mode,Period\n"
    csv_path.write_text(header, encoding="utf8")
    assert v.main(args) != 0
    csv_path.write_text(header + "Modal,1,0.441350002320937\n", encoding="utf8")
    assert v.main(args) == 0
    csv_path.write_text(header + "Modal,1,0.441350002320937\nLost,1,1\n", encoding="utf8")
    assert v.main(args) != 0
    assert "case Lost" in capsys.readouterr().out
