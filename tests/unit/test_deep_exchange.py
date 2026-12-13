"""Independent small import checks. Re-use only the untouched cantilever and column inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import threading
import zipfile

import openpyxl
import pytest

from structstudio import Model, analyze
from structstudio.diagnostics import AnalysisError
from structstudio.io import import_model
from structstudio.io.csi_import import CsiImporter
from structstudio.io.csi_tables import FieldKeys, ImportRefused, read_text_tables, read_xlsx_tables

DATA = Path(__file__).parents[1] / "data"
IMP = DATA / "fix60" / "imports"
BEAM = (IMP / "control.s2k").read_text(encoding="utf-8")
COLUMN = (DATA / "import" / "etabs_v9_column.e2k").read_text(encoding="utf-8")


def _model(tmp_path, text, ext="s2k"):
    path = tmp_path / ("problem." + ext)
    path.write_text(text, encoding="utf-8")
    return import_model(str(path), convert_native=False)


def _extra(rows):
    return BEAM.replace("END TABLE DATA", rows + "\nEND TABLE DATA")


def _blocked(res, *terms):
    m = res.model
    assert res.losses and m.import_issues == res.losses
    assert all(term in res.report for term in terms), res.report
    for c in res.counts.values():
        assert c.get("source", 0) == sum(c.get(k, 0) for k in ("read", "skipped", "rejected"))
    with pytest.raises(AnalysisError, match="IMPORT_INCOMPLETE"):
        analyze(m)


def _sheet(wb, name):
    return next(ws for ws in wb if name in ws["A1"].value)


def _book(tmp_path, wb):
    path = tmp_path / "beam.xlsx"
    wb.save(path)
    return str(path)


@pytest.mark.parametrize("left,right", [
    (("kip", -1.5), ("lb", -1500)), (("lb", -1500), ("kip", -1.5)),
    ((None, -1.5), ("lb", -1500)), (("N", -6672.33242289075), (None, -1.5)),
])
def test_xl01_block_units_follow_rows_in_both_orders(tmp_path, left, right):
    wb = openpyxl.load_workbook(IMP / "XL-base.xlsx")
    ws = _sheet(wb, "JOINT LOADS")
    for block, (unit, value) in zip((ws, wb.copy_worksheet(ws)), (left, right)):
        block["F3"] = value
        if unit:
            block.insert_rows(3)
            block["F3"] = unit
    m = import_model(_book(tmp_path, wb)).model
    # Sum and moment about base of two 1.5 kip loads at 120 in.
    r = analyze(m)
    assert r.base_reaction_envelope("TIP").max[2::2] == pytest.approx([3, -360], rel=1e-10)


def test_xl01_dictionary_rename_preserves_unit(tmp_path):
    wb = openpyxl.load_workbook(IMP / "XL-base.xlsx")
    ws = _sheet(wb, "JOINT LOADS")
    ws["F2"], ws["F3"] = "Down Axis", -1500
    ws.insert_rows(3)
    ws["F3"] = "lb"
    ts = read_xlsx_tables(_book(tmp_path, wb))
    keys = FieldKeys()
    keys.tables["jointloadsforce"] = ("JOINT LOADS - FORCE", {"downaxis": "f3"})
    assert ts.apply_field_keys(keys) == 1
    m = CsiImporter(ts).build()
    assert analyze(m).base_reactions("TIP")[2] == pytest.approx(1.5)


@pytest.mark.parametrize("xml", [
    '<c r="F3"><f t="array" ref="F3">-3/2</f></c>',
    '<c r="F3" t="e"><v>#REF!</v></c>',
    '<c r="F3"><q:f xmlns:q="http://schemas.openxmlformats.org/spreadsheetml/2006/main">-3/2</q:f></c>',
])
def test_xl02_excel_unavailable_values(tmp_path, xml):
    path = tmp_path / "problem.xlsx"
    with zipfile.ZipFile(IMP / "XL-formula.xlsx") as src, zipfile.ZipFile(path, "w") as dst:
        for item in src.infolist():
            data = src.read(item)
            if item.filename == "xl/worksheets/sheet10.xml":
                data, n = re.subn(rb'<c r="F3"[^>]*>.*?</c>', xml.encode(), data)
                assert n == 1
            dst.writestr(item, data)
    with pytest.raises(ImportRefused, match=r"JOINT LOADS.*F3"):
        import_model(str(path))


@pytest.mark.parametrize("unit", ["kip-s", "kN/C", "N-s2", "Hz", "deg", "%", "unitless", "furlong"])
def test_xl03_invalid_dimensions_even_with_unit_factor_one(tmp_path, unit):
    wb = openpyxl.load_workbook(IMP / "XL-base.xlsx")
    ws = _sheet(wb, "JOINT LOADS")
    ws.insert_rows(3)
    ws["F3"] = unit
    with pytest.raises(ImportRefused, match="F3") as err:
        import_model(_book(tmp_path, wb))
    assert unit in str(err.value)


@pytest.mark.parametrize("kind,unit,field", [
    ("Moment", "kip", "Moment"), ("Force", "kip-in", "Force"), ("Moment", "kip", "Value"),
])
def test_xl03_frame_load_dimensions(tmp_path, kind, unit, field):
    wb = openpyxl.load_workbook(IMP / "XL-base.xlsx")
    ws = wb.create_sheet()
    ws.append(["TABLE: FRAME LOADS - POINT"])
    ws.append(["Frame", "LoadPat", "Type", "Dir", "RelDist", field])
    ws.append([None] * 5 + [unit])
    ws.append(["1", "TIP", kind, "Y", 0.5, 1.5])
    with pytest.raises(ImportRefused, match="FRAME LOADS"):
        import_model(_book(tmp_path, wb))


@pytest.mark.parametrize("name", ["NONE", "Text", "Integer", "Enum"])
def test_xl04_name_is_not_unit_metadata(tmp_path, name):
    wb = openpyxl.load_workbook(IMP / "XL-base.xlsx")
    for ws in wb:
        for row in ws.iter_rows(min_row=3):
            for key, cell in zip(ws[2], row):
                if key.value in ("Joint", "JointJ") and str(cell.value) == "2":
                    cell.value = name
    ws = _sheet(wb, "RESTRAINT")
    ws.insert_rows(3)
    ws["A3"], ws["D3"] = name, "Yes"
    r = analyze(import_model(_book(tmp_path, wb)).model)
    assert r.joint_reaction(name, "TIP")[2] == pytest.approx(1.5)
    assert r.joint_displacement(name, "TIP")[2] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("angle,k1,k2", [(0, 0, 500), (90, 500, 0), (180, 0, 500), (270, 500, 0)])
def test_csx01_global_spring_in_joint_coordinates(tmp_path, angle, k1, k2):
    rows = (f'TABLE: "JOINT LOCAL AXES ASSIGNMENTS"\n Joint=2 AngleA={angle}\n'
            'TABLE: "JOINT SPRING ASSIGNMENTS"\n Joint=2 CoordSys=GLOBAL U2=500')
    m = _model(tmp_path, _extra(rows).replace("F2=0", "F2=1.5")).model
    assert m.points["2"].springs == pytest.approx([k1, k2, 0])
    # Cantilever: beam and translational spring in parallel.
    assert analyze(m).joint_displacement("2", "TIP")[1] == pytest.approx(1.5 / (500 + 3 * 29000 * 100 / 120**3))


def test_csx01_coupling_is_not_dropped(tmp_path):
    prefix = ('TABLE: "JOINT LOCAL AXES ASSIGNMENTS"\n Joint=2 AngleA=45\n'
              'TABLE: "JOINT SPRING ASSIGNMENTS"\n Joint=2 CoordSys=GLOBAL U2=500')
    _blocked(_model(tmp_path, _extra(prefix)), "Joint 2", "coupled")
    isotropic = _model(tmp_path, _extra(prefix + " U1=500")).model
    assert not getattr(isotropic, "import_issues", [])
    assert isotropic.points["2"].springs == pytest.approx([500, 500, 0])


@pytest.mark.parametrize("axis", ["X", "Y", "missing"])
def test_csx02_z_is_not_always_global(tmp_path, axis):
    cs = "" if axis == "missing" else 'TABLE: "COORDINATE SYSTEMS"\n Name=ROT About' + axis + '=30\n'
    rows = cs + 'TABLE: "FRAME LOADS - POINT"\n Frame=1 LoadPat=TIP CoordSys=ROT Type=Force Dir=Z Force=1.5'
    _blocked(_model(tmp_path, _extra(rows)), "Frame 1", "ROT", "TIP")


@pytest.mark.parametrize("table,record,key", [
    ("RESTRAINT", "Joint=LOST U3=Yes", "LOST"), ("RESTRAINT", "Joint=2 U3=Yess", "Yess"),
    ("SPRING", "Joint=2 SpringProp=UNKNOWN", "UNKNOWN"), ("SPRING", "Joint=LOST U1=500", "LOST"),
    ("SPRING", "Joint=2 CoordSys=UNKNOWN U1=500", "UNKNOWN"),
])
def test_csx03_supports_are_accounted_for(tmp_path, table, record, key):
    _blocked(_model(tmp_path, _extra(f'TABLE: "JOINT {table} ASSIGNMENTS"\n {record}')), key, table)


def test_csx04_ground_translation_and_rotation(tmp_path):
    rows = ('TABLE: "COORDINATE SYSTEMS"\n Name=ROT AboutZ=90\n'
            'TABLE: "JOINT LOADS - GROUND DISPLACEMENT"\n Joint=1 LoadPat=TIP CoordSys=ROT U1=0.125 R1=0.01')
    res = _model(tmp_path, _extra(rows))
    assert analyze(res.model).joint_displacement("1", "TIP") == pytest.approx([0, .125, 0, 0, .01, 0])
    _blocked(_model(tmp_path, _extra(rows.replace("CoordSys=ROT", "CoordSys=LOST"))), "LOST", "TIP")


@pytest.mark.parametrize("text", ['"-1500 lb"', "-1500 lb", '"12 junk"', "-1..5", "-1,000", "1e-500", "1e500", "NaN"])
def test_csx05_unreadable_force_blocks_even_after_reopening(tmp_path, text):
    res = _model(tmp_path, BEAM.replace("F3=-1.5", "F3=" + text))
    _blocked(res, "JOINT LOADS - FORCE", "F3", text.strip('"'))
    assert not res.model.points["2"].loads
    res.model.to_json(str(tmp_path / "saved.json"))
    with pytest.raises(AnalysisError, match="IMPORT_INCOMPLETE"):
        analyze(Model.from_json(str(tmp_path / "saved.json")))


def test_csx05_two_parallel_imports_do_not_mix_errors(monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    report = CsiImporter._report_numbers

    def overlap(self):
        barrier.wait()
        report(self)

    monkeypatch.setattr(CsiImporter, "_report_numbers", overlap)

    def run(text):
        importer = CsiImporter(read_text_tables(BEAM.replace("F3=-1.5", "F3=" + text)))
        importer.build()
        return "\n".join(importer.warnings)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(run, ("BAD-A", "BAD-B"))
    assert "BAD-A" in a and "BAD-B" not in a
    assert "BAD-B" in b and "BAD-A" not in b


def test_ex01_unknown_direction_never_becomes_gravity(tmp_path):
    text = COLUMN.replace("$ LOADING COMBINATIONS", '$ FRAME OBJECT LOADS\n'
                          '  LINELOAD "C1" "STORY1" TYPE "UNIFF" LC "LATX" DIR "BAD" FVAL 2\n$ LOADING COMBINATIONS')
    res = _model(tmp_path, text, "e2k")
    _blocked(res, "BAD", "C1", "LATX")
    assert not res.model.frames["C1@STORY1"].loads


def test_incomplete_static_case_never_becomes_a_partial_load(tmp_path):
    res = _model(tmp_path, _extra('TABLE: "CASE - STATIC 1 - LOAD ASSIGNMENTS"\n Case=S LoadName=TIP LoadSF=1\n'
                                  ' Case=S LoadName=MISSING LoadSF=1'))
    _blocked(res, "Case S", "MISSING")
    assert "S" not in res.model.load_cases
    with pytest.raises(AnalysisError, match="MISSING") as error:
        analyze(res.model, ["S"])
    assert error.value.code == "IMPORT_INCOMPLETE"


@pytest.mark.parametrize("ext", ["e2k", "s2k"])
def test_reject_incomplete_combinations_including_parents(tmp_path, ext):
    if ext == "e2k":
        text = COLUMN.replace('LOAD "LATX"', 'LOAD "HIST"').replace(
            "$ END OF MODEL FILE", '  COMBO "PARENT" COMBO "COMB1" SF 1.2\n$ END OF MODEL FILE')
    else:
        text = _extra('TABLE: "LOAD COMBINATION DEFINITIONS"\n Name=PARENT LoadName=COMB1 SF=1.2\n'
                      ' Name=COMB1 LoadName=TIP SF=1.4\n Name=COMB1 LoadName=HIST SF=1')
    res = _model(tmp_path, text, ext)
    _blocked(res, "COMB1", "HIST", "PARENT")
    assert not res.model.load_combinations


@pytest.mark.parametrize("value", ["NaN", "1e650", "1e-500", '"-1500 lb"', "-1500 lb", "10 garbage", "-1..5"])
def test_ex01_point_force_numeric_error_names_location(tmp_path, value):
    res = _model(tmp_path, COLUMN.replace("FX 10", "FX " + value), "e2k")
    _blocked(res, "STORY1", "LATX", "FX")
    assert not res.model.points["1@STORY1"].loads


def test_csx05_valid_cardinal_descriptions_are_still_enums(tmp_path):
    res = _model(tmp_path, _extra('TABLE: "FRAME INSERTION POINT ASSIGNMENTS"\n Frame=1 CardinalPt="8 (Top Center)"'))
    assert not res.losses
    assert not any("Number not read" in warning for warning in res.warnings)
    assert res.model.frames["1"].cardinal_point == 8


@pytest.mark.parametrize("ext", ["s2k", "e2k"])
def test_bad_model_units_are_not_assumed_to_be_kn_m(tmp_path, ext):
    text = (BEAM.replace("Kip, in, F", "UNKNOWN, in, F") if ext == "s2k"
            else COLUMN.replace('"KN"  "M"', '"UNKNOWN"  "M"'))
    with pytest.raises(ImportRefused, match="UNKNOWN"):
        _model(tmp_path, text, ext)


def test_unknown_joint_coordinate_system_is_not_global(tmp_path):
    with pytest.raises(ImportRefused, match="MISSING"):
        _model(tmp_path, BEAM.replace("CoordSys=GLOBAL", "CoordSys=MISSING", 1))


def test_negative_direction_is_not_silently_reversed(tmp_path):
    rows = 'TABLE: "FRAME LOADS - POINT"\n Frame=1 LoadPat=TIP Type=Force Dir=-X Force=1.5'
    _blocked(_model(tmp_path, _extra(rows)), "Frame 1", "-X")


def test_conflicting_program_controls_are_refused(tmp_path):
    with pytest.raises(ImportRefused, match="PROGRAM CONTROL"):
        _model(tmp_path, _extra('TABLE: "PROGRAM CONTROL"\n CurrUnits="kN, m, C"'))


def test_bad_e2k_restraint_is_not_released(tmp_path):
    res = _model(tmp_path, COLUMN.replace("UX UY UZ", "UX UY U22"), "e2k")
    _blocked(res, "U22", "BASE")
