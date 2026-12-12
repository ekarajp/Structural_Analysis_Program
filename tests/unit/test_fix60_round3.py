"""The 60-item list of 12 Dec 2026, third round: what is read from files, units and bars
(group 3) and the state of results (P-D).

The files under tests/data/fix60/imports are the reviewer's, unchanged.  Independent answers
are in each test (statics by hand, the control file of the same case).
"""
import io
import json
import math
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from structstudio import Model, analyze
try:
    from structstudio.io.csi_tables import ImportRefused
except ImportError:  # (the code before this round: the tests then fail one by one, not all at once)
    ImportRefused = ValueError
from structstudio.io.importers import import_model
from structstudio.model import FIXED, FrameSection, ModelError

DATA = Path(__file__).parents[1] / "data" / "fix60"
IMP = DATA / "imports"


def base_of(res_or_model, case="TIP"):
    m = getattr(res_or_model, "model", res_or_model)
    return [float(v) for v in analyze(m).base_reaction_envelope(case).max]


# ------------------------------------------------------------------ CI01
def _with_cell(tmp_path, name, cell_xml):
    """XL-formula.xlsx with its formula cell (F3 of the joint loads) written as ``cell_xml``."""
    out = tmp_path / name
    with zipfile.ZipFile(IMP / "XL-formula.xlsx") as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet10.xml":
                text = data.decode("utf-8")
                cell = re.search(r'<c r="F3"[^>]*>.*?</c>', text).group(0)
                assert "<f>" in cell
                data = text.replace(cell, cell_xml).encode("utf-8")
            zout.writestr(item, data)
    return out


def test_ci01_a_formula_without_its_result_stops_the_import():
    """XL-formula.xlsx: F3 of the joint load is =-3/2 with no stored result (the file was not
    saved by Excel).  It was read as empty: base reaction 0 instead of 1.5 kip, without a word.
    Now the import stops and names the sheet, the table, the cell and the formula."""
    assert base_of(import_model(str(IMP / "XL-base.xlsx")))[2::2] == pytest.approx([1.5, -180.0])  # (control)
    with pytest.raises(ImportRefused) as exc:
        import_model(str(IMP / "XL-formula.xlsx"))
    text = str(exc.value)
    assert "JOINT LOADS - FORCE" in text and "cell F3" in text and "=-3/2" in text and "no stored result" in text
    assert "nothing was imported" in text


def test_ci01_a_formula_with_its_result_is_read_and_one_in_error_is_not(tmp_path):
    """The same cell with the result Excel stores beside the formula: read as the value -
    1.5 kip and -180 kip in, as the file with the number typed; a stored result of 0 is 0; a
    formula in error (#DIV/0!) stops the import.  The formula itself is never worked out."""
    stored = _with_cell(tmp_path, "stored.xlsx", '<c r="F3"><f>-3/2</f><v>-1.5</v></c>')
    assert base_of(import_model(str(stored)))[2::2] == pytest.approx([1.5, -180.0])
    zero = _with_cell(tmp_path, "zero.xlsx", '<c r="F3"><f>1-1</f><v>0</v></c>')
    assert base_of(import_model(str(zero))) == pytest.approx([0.0] * 6, abs=1e-12)
    const = _with_cell(tmp_path, "const.xlsx", '<c r="F3"><v>0</v></c>')
    assert base_of(import_model(str(const))) == pytest.approx([0.0] * 6, abs=1e-12)
    err = _with_cell(tmp_path, "err.xlsx", '<c r="F3" t="e"><f>1/0</f><v>#DIV/0!</v></c>')
    with pytest.raises(ImportRefused) as exc:
        import_model(str(err))
    assert "cell F3" in str(exc.value) and "#DIV/0!" in str(exc.value)


# ------------------------------------------------------------------ CI02
@pytest.mark.parametrize("name", ["XL-text0.xlsx", "XL-text1.xlsx", "XL-text2.xlsx"])
def test_ci02_the_first_support_of_a_table_is_a_record_not_units(name):
    """LEFT fixed and RIGHT held in U3, in either order, with or without an empty row after
    the field names: both supports are read - RIGHT does not move in Z and takes the 1.5 kip
    (with its support lost it moved 0.297931 in and LEFT took the load)."""
    res = import_model(str(IMP / name))
    m = res.model
    assert m.points["LEFT"].restraints == (True,) * 6
    assert m.points["RIGHT"].restraints == (False, False, True, False, False, False)
    assert not [w for w in res.warnings if "Unit not understood" in w]
    r = analyze(m)
    assert float(r.joint_displacement("RIGHT", "TIP")[2]) == pytest.approx(0.0, abs=1e-12)
    assert float(r.joint_reaction("RIGHT", "TIP")[2]) == pytest.approx(1.5, rel=1e-9)
    assert float(r.joint_reaction("LEFT", "TIP")[2]) == pytest.approx(0.0, abs=1e-9)


def _sheet(wb, title, fields, rows):
    ws = wb.create_sheet()
    ws.append([f"TABLE: {title}"])
    ws.append(list(fields))
    for r in rows:
        ws.append(list(r))


def _text_workbook(path, units_row=None, load_unit=None):
    """A cantilever whose names are all letters that are also units (m, k, t, n, in): M - N,
    section T of material K, load pattern IN, 1.5 kip down at N."""
    import openpyxl
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _sheet(wb, "PROGRAM CONTROL", ("ProgramName", "Version", "CurrUnits"), [("SAP2000", "24.0.0", "Kip, in, F")])
    rows = [("M", "GLOBAL", "Cartesian", 0, 0, 0), ("N", "GLOBAL", "Cartesian", 120, 0, 0)]
    _sheet(wb, "JOINT COORDINATES", ("Joint", "CoordSys", "CoordType", "XorR", "Y", "Z"),
           ([units_row] if units_row else []) + rows)
    _sheet(wb, "JOINT RESTRAINT ASSIGNMENTS", ("Joint", "U1", "U2", "U3", "R1", "R2", "R3"), [("M",) + ("Yes",) * 6])
    _sheet(wb, "MATERIAL PROPERTIES 01 - GENERAL", ("Material", "Type"), [("K", "Steel")])
    _sheet(wb, "MATERIAL PROPERTIES 02 - BASIC MECHANICAL PROPERTIES", ("Material", "UnitWeight", "E1", "G12", "U12"),
           [("K", 0, 29000, 11154, 0.3)])
    _sheet(wb, "FRAME SECTION PROPERTIES 01 - GENERAL",
           ("SectionName", "Material", "Shape", "Area", "I33", "I22", "TorsConst", "AS2", "AS3"),
           [("T", "K", "General", 10, 100, 100, 100, 0, 0)])
    _sheet(wb, "CONNECTIVITY - FRAME", ("Frame", "JointI", "JointJ"), [("T", "M", "N")])
    _sheet(wb, "FRAME SECTION ASSIGNMENTS", ("Frame", "AnalSect"), [("T", "T")])
    _sheet(wb, "LOAD PATTERN DEFINITIONS", ("LoadPat", "DesignType", "SelfWtMult"), [("IN", "Other", 0)])
    lrows = [("N", "IN", "GLOBAL", 0, 0, -1.5 if load_unit is None else load_unit[1], 0, 0, 0)]
    if load_unit is not None:
        lrows.insert(0, (None, None, None, None, None, load_unit[0], None, None, None))
    _sheet(wb, "JOINT LOADS - FORCE", ("Joint", "LoadPat", "CoordSys", "F1", "F2", "F3", "M1", "M2", "M3"), lrows)
    wb.save(path)
    return path


def test_ci02_tables_whose_names_are_all_letters(tmp_path):
    """Connectivity, section assignment and load pattern rows of letters only (names that are
    also unit words) and no units row anywhere: every row is a record."""
    res = import_model(str(_text_workbook(tmp_path / "letters.xlsx")))
    m = res.model
    assert sorted(m.points) == ["M", "N"] and list(m.frames) == ["T"] and m.frames["T"].section == "T"
    assert list(m.load_patterns) == ["IN"] and m.points["M"].restraints == (True,) * 6
    assert base_of(m, "IN")[2::2] == pytest.approx([1.5, -180.0])
    # control: a real units row (nothing under the name column) is still one
    res = import_model(str(_text_workbook(tmp_path / "units.xlsx", units_row=(None, None, None, "ft", "ft", "ft"))))
    assert res.model.points["N"].x == pytest.approx(1440.0) and sorted(res.model.points) == ["M", "N"]


# ------------------------------------------------------------------ CI03
@pytest.mark.parametrize("name, unit, kind", [("XL-torque.xlsx", "kN-m", "a moment"), ("XL-wrong.xlsx", "kip-in", "a moment")])
def test_ci03_a_unit_of_another_kind_stops_the_import(name, unit, kind):
    """F3 (a force) labelled kN-m: it was multiplied by the factor of moments - 59.055118 kip
    instead of 1.5 - and labelled kip-in in a kip-in file (factor 1) it went through unseen.
    Both stop the import and name the sheet, the column, the unit and what it measures."""
    with pytest.raises(ImportRefused) as exc:
        import_model(str(IMP / name))
    text = str(exc.value)
    assert "JOINT LOADS - FORCE" in text and "column F3 is a force" in text and repr(unit) in text and kind in text


@pytest.mark.parametrize("unit, value", [("kN", -6.67233242289075), ("lb", -1500.0), ("lbf", -1500.0), ("lbs", -1500.0),
                                         ("kip", -1.5), ("Kip", -1.5), ("N", -6672.33242289075)])
def test_ci03_control_force_units_are_converted(tmp_path, unit, value):
    assert base_of(import_model(str(IMP / "XL-kN.xlsx")))[2] == pytest.approx(1.5, rel=1e-12)
    m = import_model(str(_text_workbook(tmp_path / "u.xlsx", load_unit=(unit, value)))).model
    assert base_of(m, "IN")[2::2] == pytest.approx([1.5, -180.0], rel=1e-9)


@pytest.mark.parametrize("sheet, column, unit, want", [
    ("JOINT LOADS - FORCE", "M1", "kip", "a moment"),
    ("JOINT COORDINATES", "XORR", "kip", "a length"),
    ("FRAME SECTION PROPERTIES 01 - GENERAL", "I33", "in2", "a length to the fourth power"),
    ("FRAME SECTION PROPERTIES 01 - GENERAL", "AREA", "in", "an area"),
    ("MATERIAL PROPERTIES 02 - BASIC MECHANICAL PROPERTIES", "E1", "kip/in", "a force per area"),
])
def test_ci03_other_columns(tmp_path, sheet, column, unit, want):
    import openpyxl
    path = _text_workbook(tmp_path / "swap.xlsx")
    wb = openpyxl.load_workbook(path)
    ws = next(w for w in wb.worksheets if w["A1"].value == f"TABLE: {sheet}")
    fields = [c.value for c in ws[2]]
    ws.insert_rows(3)
    ws.cell(3, [f.upper() for f in fields].index(column) + 1, unit)
    wb.save(path)
    with pytest.raises(ImportRefused) as exc:
        import_model(str(path))
    assert f"column {column} is {want}" in str(exc.value) and repr(unit) in str(exc.value)


# ------------------------------------------------------------------ CI04
def _s2k(tmp_path, name, source, *changes):
    text = (IMP / source).read_text(encoding="utf-8")
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


@pytest.mark.parametrize("name", ["POINTglobalY.s2k", "POINTrotated-joint.s2k", "DISTRIBUTEDrotated.s2k"])
def test_ci04_x_of_a_system_turned_90_degrees_is_global_y(name):
    """1.5 kip at the middle of (or spread over) a 120 in cantilever along X, given as X of
    ROT90 (turned 90 degrees about Z): that is global +Y - base FX 0, FY -1.5 kip,
    MZ = -(60 in x 1.5 kip) = -90 kip in, as the file that says Global Y.  (It was taken as
    global X: FX -1.5, MZ 0.)"""
    res = import_model(str(IMP / name))
    assert not res.losses
    b = base_of(res)
    assert b == pytest.approx([0.0, -1.5, 0.0, 0.0, 0.0, -90.0], abs=1e-9)


def test_ci04_other_turns_directions_and_moments(tmp_path):
    src = "POINTrotated-joint.s2k"
    line = "Frame=1   LoadPat=TIP   CoordSys=ROT90   Type=Force   Dir=X"
    # -90 degrees: X of the system is global -Y
    m = import_model(str(_s2k(tmp_path, "m90.s2k", src, ("Name=ROT90   X=0   Y=0   Z=0   AboutZ=90", "Name=ROT90   X=0   Y=0   Z=0   AboutZ=-90"),
                              ("XorR=0   Y=-120", "XorR=0   Y=120")))).model
    assert base_of(m) == pytest.approx([0.0, 1.5, 0.0, 0.0, 0.0, 90.0], abs=1e-9)
    # Y of ROT90 is global -X (along the member)
    m = import_model(str(_s2k(tmp_path, "y.s2k", src, (line, line.replace("Dir=X", "Dir=Y"))))).model
    assert base_of(m) == pytest.approx([1.5, 0.0, 0.0, 0.0, 0.0, 0.0], abs=1e-9)
    # Z and Gravity do not turn with a system turned about Z
    m = import_model(str(_s2k(tmp_path, "z.s2k", src, (line, line.replace("Dir=X", "Dir=Z"))))).model
    assert base_of(m) == pytest.approx([0.0, 0.0, -1.5, 0.0, 90.0, 0.0], abs=1e-9)
    m = import_model(str(_s2k(tmp_path, "g.s2k", src, (line, line.replace("Dir=X", "Dir=Gravity"))))).model
    assert base_of(m) == pytest.approx([0.0, 0.0, 1.5, 0.0, -90.0, 0.0], abs=1e-9)
    # 30 degrees: both global components (cos 30, sin 30)
    m = import_model(str(_s2k(tmp_path, "r30.s2k", "POINTglobalY.s2k",
                              ("END TABLE DATA", 'TABLE:  "COORDINATE SYSTEMS"\n   Name=R30   X=0   Y=0   Z=0   AboutZ=30   AboutY=0   AboutX=0\n\nEND TABLE DATA'),
                              ("CoordSys=GLOBAL   Type=Force   Dir=Y", "CoordSys=R30   Type=Force   Dir=X")))).model
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    assert base_of(m) == pytest.approx([-1.5 * c, -1.5 * s, 0.0, 0.0, 0.0, -90.0 * s], abs=1e-9)
    # a moment about X of ROT90 is a moment about global Y
    m = import_model(str(_s2k(tmp_path, "mom.s2k", src, (line + "   DistType=RelDist   RelDist=0.5   Force=1.5",
                                                          line.replace("Type=Force", "Type=Moment") + "   DistType=RelDist   RelDist=0.5   Moment=1.5")))).model
    assert base_of(m) == pytest.approx([0.0, 0.0, 0.0, 0.0, -1.5, 0.0], abs=1e-9)


def test_ci04_a_joint_load_in_a_turned_system(tmp_path):
    p = _s2k(tmp_path, "joint.s2k", "present.s2k",
             ("END TABLE DATA", 'TABLE:  "COORDINATE SYSTEMS"\n   Name=ROT90   X=0   Y=0   Z=0   AboutZ=90   AboutY=0   AboutX=0\n\nEND TABLE DATA'),
             ("CoordSys=GLOBAL   F1=0   F2=0   F3=-1.5", "CoordSys=ROT90   F1=1.5   F2=0   F3=0"))
    res = import_model(str(p))
    assert not res.losses
    assert base_of(res) == pytest.approx([0.0, -1.5, 0.0, 0.0, 0.0, -180.0], abs=1e-9)  # (+Y at x = 120 in)


@pytest.mark.parametrize("what", ["system that is not in the file", "system turned about Y", "direction Unlisted"])
def test_ci04_what_is_not_converted_is_said_and_the_model_is_not_analysed(tmp_path, what):
    """A coordinate system that is not defined, one turned about another axis than Z, a
    direction the program does not know: the load is not turned into something else (it was
    global X, or Gravity) - it is listed with its frame, table, system / direction and
    pattern, and the model is not analysed until the list is accepted."""
    src, line = "POINTrotated-joint.s2k", "CoordSys=ROT90   Type=Force   Dir=X"
    if what == "system that is not in the file":
        p = _s2k(tmp_path, "u.s2k", src, (line, line.replace("ROT90", "NOSUCH")))
        words = ("NOSUCH", "Frame 1")
    elif what == "system turned about Y":
        p = _s2k(tmp_path, "u.s2k", src, ("AboutZ=90   AboutY=0", "AboutZ=90   AboutY=20"), ("XorR=0   Y=-120", "XorR=120   Y=0"),
                 ("Joint=2   CoordSys=ROT90", "Joint=2   CoordSys=GLOBAL"))
        words = ("ROT90", "Frame 1")
    else:
        p = _s2k(tmp_path, "u.s2k", src, (line, "CoordSys=GLOBAL   Type=Force   Dir=Unlisted"))
        words = ("'Unlisted'", "Frame 1")
    res = import_model(str(p))
    assert len(res.losses) == 1 and all(w in res.losses[0] for w in words)
    assert "FRAME LOADS - POINT" in res.losses[0] and "pattern TIP" in res.losses[0]
    assert res.counts["Frame loads"] == {"source": 1, "read": 0, "rejected": 1}
    assert not any(f.loads for f in res.model.frames.values())  # (no load made up in its place)
    with pytest.raises(Exception) as exc:
        analyze(res.model)
    assert "IMPORT_INCOMPLETE" in str(exc.value)


# ------------------------------------------------------------------ CI05
@pytest.mark.parametrize("name, who, table", [("orphan.s2k", "Joint 12345", "JOINT LOADS - FORCE"),
                                              ("POINT-orphan.s2k", "Frame 404", "FRAME LOADS - POINT"),
                                              ("DISTRIBUTED-orphan.s2k", "Frame 404", "FRAME LOADS - DISTRIBUTED")])
def test_ci05_a_load_on_an_object_that_is_not_there_is_counted_and_blocks(name, who, table, tmp_path):
    """The load of the file names a joint / frame that is not in it: the model came in
    without the load and gave a base reaction of zero as a finished job.  Now: the row is
    counted (1 in the file, 0 read, 1 skipped), listed with the object, the table and the
    load pattern, said in the report - and the model is not analysed until the user accepts
    the list; the list is kept with the model through Save / Open."""
    assert base_of(import_model(str(IMP / "present.s2k")))[2] == pytest.approx(1.5)  # (control)
    res = import_model(str(IMP / name))
    kind = who.split()[0] + " loads"
    assert res.counts[kind] == {"source": 1, "skipped": 1}
    assert len(res.losses) == 1 and who in res.losses[0] and table in res.losses[0] and "pattern TIP" in res.losses[0]
    assert "Not imported:" in res.report and who in res.report and f"{kind}: 1 in the file, 0 read, 1 skipped" in res.report
    m = res.model
    errs = [e for e in m.validate() if e.code == "IMPORT_INCOMPLETE"]
    assert len(errs) == 1 and who in errs[0].message
    with pytest.raises(Exception) as exc:
        analyze(m)
    assert "IMPORT_INCOMPLETE" in str(exc.value)
    path = tmp_path / "kept.ssj.json"
    m.to_json(str(path))
    again = Model.from_json(str(path))
    assert again.import_issues == m.import_issues and [e.code for e in again.validate() if e.code == "IMPORT_INCOMPLETE"]
    assert again.accept_import_issues() == res.losses and not again.import_issues
    assert base_of(again) == pytest.approx([0.0] * 6, abs=1e-12)  # (accepted: the model as it is)
    again.to_json(str(path))
    assert "import_issues" not in path.read_text(encoding="utf-8")


def test_ci05_counts_add_up_and_names_with_zeros_or_other_letters_are_found(tmp_path):
    """Three joint loads - on joint 2, on joint 007 (not there) and on a pattern that is not
    defined - and names with leading zeros / Thai letters that ARE there: read + skipped +
    rejected = rows in the file, per kind."""
    p = _s2k(tmp_path, "mix.s2k", "present.s2k",
             ("Joint=2   CoordSys=GLOBAL   CoordType=Cartesian", "Joint=002   CoordSys=GLOBAL   CoordType=Cartesian"),
             ("JointJ=2", "JointJ=002"),
             ("Joint=2   LoadPat=TIP   CoordSys=GLOBAL   F1=0   F2=0   F3=-1.5   M1=0   M2=0   M3=0",
              "Joint=002   LoadPat=TIP   CoordSys=GLOBAL   F1=0   F2=0   F3=-1.5   M1=0   M2=0   M3=0\n"
              "   Joint=2   LoadPat=TIP   CoordSys=GLOBAL   F1=0   F2=0   F3=-1.5   M1=0   M2=0   M3=0\n"
              "   Joint=002   LoadPat=NONE   CoordSys=GLOBAL   F1=0   F2=0   F3=-9   M1=0   M2=0   M3=0"))
    res = import_model(str(p))
    c = res.counts["Joint loads"]
    assert c["source"] == 3 and c["read"] == 1 and c["skipped"] == 2 and c["source"] == c["read"] + c["skipped"] + c.get("rejected", 0)
    assert any("Joint 2 is not in the model" in x for x in res.losses)  # ("2" is not "002")
    assert any("load pattern NONE is not defined" in x for x in res.losses)
    assert res.counts["Joints"] == {"source": 2, "read": 2, "skipped": 0}
    assert res.counts["Frames"]["read"] == 1 and res.counts["Load patterns"]["read"] == 1
    res.model.accept_import_issues()
    assert base_of(res.model)[2] == pytest.approx(1.5)  # (the load on 002 is there)
    thai = _s2k(tmp_path, "thai.s2k", "present.s2k", ("Joint=2 ", "Joint=ปลาย "), ("JointJ=2", "JointJ=ปลาย"))
    res = import_model(str(thai))
    assert not res.losses and "ปลาย" in res.model.points and base_of(res)[2] == pytest.approx(1.5)


# ------------------------------------------------------------------ CD03 / CD04 / CD06 (bar sizes)
DETAIL = DATA / "detail"


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _number_mode():
    yield
    try:
        from structstudio.app import numbers
        numbers.set_mode("auto")
    except ImportError:
        pass


def _two_storey():
    from structstudio.app.document import Document
    d = Document()
    d.open(str(DETAIL / "input-two-storey.ssj.json"))
    return d


def _bars_of(m):
    """(the bar of beam B0, of column C0) as (diameter mm, area mm2) - whatever its name is."""
    out = []
    for key in (m.frames["B0"].rebar.corner_top, m.frames["C0"].rebar.bar_size):
        s = m.rebar_sizes[key]
        out.append((round(s.diameter * 1000, 6), round(s.area * 1e6, 3)))
    return out


def _rename(d, operations):
    from structstudio.app.rebar_manager import RebarSizesDialog
    w = RebarSizesDialog(d)
    for old, new in operations:
        w.table.item(list(w.sizes).index(old), 0).setText(new)
    names = dict(w.renames)
    w._ok()
    return names


@pytest.mark.parametrize("operations", [
    [("DB20", "TEMP"), ("DB16", "DB20"), ("TEMP", "DB16")],
    [("DB16", "TEMP"), ("DB20", "DB16"), ("TEMP", "DB20")],
])
def test_cd03_names_exchanged_through_a_temporary_one_keep_every_bar(app, operations, tmp_path):
    """Beam B0 has 16 mm bars (DB16), column C0 20 mm (DB20: 314.159 mm2).  The two names are
    exchanged through TEMP, in either order: each member keeps its bar - the column's is
    still 20 mm, now called DB16 (it became the 16 mm bar: 201.062 mm2, 36 % less).  Undo,
    Redo and Save / Open agree; the bars of the 3D picture too."""
    from structstudio.app.rebar_3d import model_bars
    d = _two_storey()
    before = _bars_of(d.model)
    assert before == [(16.0, 201.062), (20.0, 314.159)]
    names = _rename(d, operations)
    assert names == {"DB20": "DB16", "DB16": "DB20"}
    m = d.model
    assert _bars_of(m) == before
    assert (m.frames["B0"].rebar.corner_top, m.frames["C0"].rebar.bar_size) == ("DB20", "DB16")
    assert m.rebar_sizes["DB16"].diameter == pytest.approx(0.020) and m.rebar_sizes["DB20"].diameter == pytest.approx(0.016)
    shown = {o: sorted({round(db * 1000, 4) for _p, db, n, _k in model_bars(m, [o]).long if n == o}) for o in ("C0", "B0")}
    assert shown == {"C0": [20.0], "B0": [16.0]}
    assert d.undo() and _bars_of(d.model) == before and d.model.frames["C0"].rebar.bar_size == "DB20"
    assert d.redo() and _bars_of(d.model) == before and d.model.frames["C0"].rebar.bar_size == "DB16"
    path = tmp_path / "cycle.ssj.json"
    d.save(str(path))
    assert _bars_of(Model.from_json(str(path))) == before


def test_cd03_one_name_changed_and_lengths_given_by_hand(app, tmp_path):
    from structstudio.model.project_settings import settings
    from structstudio.model.reinforcement import rename_rebar_sizes
    d = _two_storey()
    before = _bars_of(d.model)
    _rename(d, [("DB16", "Beam16")])
    assert _bars_of(d.model) == before and d.model.frames["B0"].rebar.corner_top == "Beam16"
    assert d.undo() and d.model.frames["B0"].rebar.corner_top == "DB16" and d.redo()
    # every place a size is named: the lengths typed per size go with their sizes, exchanged too
    m = _two_storey().model
    own = settings(m).detailing_own
    own.clear()
    own.update({"DB16": {"lap": 0.5}, "DB20": {"lap": 0.9}})
    m.design.project = settings(m)
    n = rename_rebar_sizes(m.design, {"DB20": "DB16", "DB16": "DB20"}, m.frames)
    assert n > 0 and m.design.project.detailing_own == {"DB20": {"lap": 0.5}, "DB16": {"lap": 0.9}}


# ------------------------------------------------------------------ CD04
def _eleven(d):
    """Define > Reinforcing Bar Sizes with ASTM #11 (1.41 in) added, sizes shown in inches."""
    from structstudio.app.rebar_manager import RebarSizesDialog
    from structstudio.catalog import rebar_catalog
    d.model.display_units.update(section_dim="in", section_area="in^2")
    w = RebarSizesDialog(d)
    w.add_entries([next(v for v in rebar_catalog()["ASTM A615"] if v.name == "#11")])
    return w, list(w.sizes).index("#11")


@pytest.mark.parametrize("mode, typed", [("point", "1.408"), ("comma", "1,408")])
def test_cd04_the_table_shows_numbers_as_it_reads_them(app, mode, typed, tmp_path):
    """Options > Number Format: with a decimal comma the diameter of #11 is shown 1,409 (it
    was 1.409 - and 1.408 typed over it was read as 1408 in: a bar of 35 763.2 mm).  The last
    digit changed in the sign that is shown: 1.408 in = 35.7632 mm in both modes, also after
    Save / Open; the area follows (pi d2 / 4) and is shown in the same sign."""
    from structstudio.app import numbers
    numbers.set_mode(mode)
    d = _two_storey()
    w, i = _eleven(d)
    sign = "," if mode == "comma" else "."
    assert w.table.item(i, 2).text() == f"1{sign}409" and sign in w.table.item(i, 3).text()
    assert all(("." if mode == "comma" else ",") not in w.table.item(r, c).text()
               for r in range(w.table.rowCount()) for c in (2, 3, 4))
    w.table.item(i, 2).setText(typed)
    assert w.error.text() == "" and w.sizes["#11"].diameter * 1000 == pytest.approx(35.7632, rel=1e-12)
    assert w.table.item(i, 2).text() == typed
    w._ok()
    path = tmp_path / f"{mode}.ssj.json"
    d.save(str(path))
    s = Model.from_json(str(path)).rebar_sizes["#11"]
    assert s.diameter * 1000 == pytest.approx(35.7632, rel=1e-12)
    assert s.area * 1e6 == pytest.approx(math.pi * 35.7632 ** 2 / 4, rel=1e-12)


@pytest.mark.parametrize("mode, typed, a, b", [("comma", "1.408", "1408", "1,408"), ("point", "1,408", "1408", "1.408")])
def test_cd04_a_number_that_reads_two_ways_is_asked_not_guessed(app, mode, typed, a, b):
    """The other sign and three digits (1.408 with a decimal comma): 1408 as the forms read
    thousands, 1.408 as it was probably meant - neither is taken: the cell says so with both
    spellings, the size keeps its diameter."""
    from structstudio.app import numbers
    numbers.set_mode(mode)
    w, i = _eleven(_two_storey())
    was = w.sizes["#11"].diameter
    w.table.item(i, 2).setText(typed)
    assert "two ways" in w.error.text() and a in w.error.text() and b in w.error.text()
    assert w.sizes["#11"].diameter == was and w.table.item(i, 2).text() == typed  # (left to be put right)
    w.table.item(i, 3).setText(typed)  # (the area column: the same reader)
    assert "two ways" in w.error.text()
    for ok, mm in (("0,5" if mode == "comma" else "0.5", 12.7), ("1408", 35763.2)):  # (not ambiguous: taken as typed)
        w.table.item(i, 2).setText(ok)
        assert w.error.text() == "" and w.sizes["#11"].diameter * 1000 == pytest.approx(mm)


def test_cd04_grid_lines_are_shown_as_they_are_read(app):
    """The same fault in Edit Grid: ordinates shown with a point were read with a comma."""
    from PySide6 import QtWidgets
    from structstudio.app import numbers
    from structstudio.app.dialogs import GridStoriesDialog
    numbers.set_mode("comma")
    t = QtWidgets.QTableWidget(0, 2)
    GridStoriesDialog._add_row(t, ("A", 1.408))
    assert t.item(0, 1).text() == "1,408" and numbers.parse_number(t.item(0, 1).text()) == pytest.approx(1.408)


# ------------------------------------------------------------------ CD06
def test_cd06_a_csv_with_a_negative_area_brings_nothing_in(app, tmp_path):
    """CD06-supplier.csv: Valid16 (201.1 mm2) and Bad16 with an area of -200 mm2.  The bad row
    is named with its line and field and nothing is imported (it came in and was exported as
    -1.57 kg/m); the form refuses the same value typed by hand."""
    from PySide6 import QtWidgets
    from structstudio.app.rebar_manager import RebarSizesDialog
    from structstudio.catalog import CatalogError, read_rebar, rebar_csv
    text = (DETAIL / "CD06-supplier.csv").read_text(encoding="utf-8-sig")
    with pytest.raises(CatalogError) as exc:
        read_rebar(text)
    msg = str(exc.value)
    assert "line 3 (Bad16)" in msg and "area must be a finite number > 0 (not -200)" in msg and "nothing was imported" in msg
    d = _two_storey()
    w = RebarSizesDialog(d)
    names = set(w.sizes)
    with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(DETAIL / "CD06-supplier.csv"), "")), \
            patch.object(QtWidgets.QMessageBox, "warning", return_value=None) as said:
        w.import_file()
    assert said.called and "Bad16" in said.call_args[0][2] and set(w.sizes) == names  # (not Valid16 either)
    assert "-" not in rebar_csv(list(w.sizes.values()), d.model.units).split("\n", 1)[1]
    good = read_rebar("standard,name,diameter,area,mass\nQA,Valid16,16,201.1,1.579\n")
    assert [(e.name, e.diameter, e.area) for e in good] == [("Valid16", 16.0, 201.1)]


@pytest.mark.parametrize("row, word", [
    ("QA,Z,16,0,", "area must be a finite number > 0 (not 0)"),
    ("QA,Z,16,nan,", "area must be a finite number > 0 (not nan)"),
    ("QA,Z,16,inf,", "area must be a finite number > 0"),
    ("QA,Z,-16,,", "diameter must be a finite number > 0"),
    ("QA,Z,0,,", "diameter must be a finite number > 0"),
    ("QA,Z,,,", "diameter is missing"),
    ("QA,Z,16,201,-1.5", "mass must be a finite number > 0"),
    ("QA,Z,abc,,", "is not a number"),
    ("QA,,16,,", "has no name"),
    ("QA,Valid16,16,,", "in the file twice"),
])
def test_cd06_every_field_is_checked_and_a_good_row_does_not_come_in_alone(row, word):
    from structstudio.catalog import CatalogError, read_rebar
    with pytest.raises(CatalogError) as exc:
        read_rebar("standard,name,diameter,area,mass\nQA,Valid16,16,201.1,1.579\n" + row + "\n")
    assert word in str(exc.value) and "line 3" in str(exc.value)


def test_cd06_an_empty_area_is_worked_out_and_an_old_file_with_a_bad_size_is_said(tmp_path):
    from structstudio.catalog import read_rebar
    e = read_rebar("name,diameter\nD25,25\n")[0]
    assert e.area == pytest.approx(math.pi * 25 ** 2 / 4)
    m = Model.from_json(str(DETAIL / "input-two-storey.ssj.json"))
    assert not [x for x in m.validate() if x.code == "REBAR_SIZE"]
    m.rebar_sizes["DB16"].area = -200e-6  # (as a file written before the import was checked)
    path = tmp_path / "old.ssj.json"
    m.to_json(str(path))
    errs = [x for x in Model.from_json(str(path)).validate() if x.code == "REBAR_SIZE"]
    assert len(errs) == 1 and "DB16" in errs[0].message and "area" in errs[0].message


# ------------------------------------------------------------------ P04
LEGACY = DATA / "project" / "legacy-resaved.ssj.json"


def _strict(path):
    """Read as a reader that keeps to the JSON standard does (Infinity / NaN refused)."""
    def refuse(c):
        raise ValueError(f"not JSON: {c}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=refuse)


def test_p04_infinity_of_an_old_file_is_taken_out_said_and_not_written_back(tmp_path):
    """legacy-resaved.ssj.json holds "lap": Infinity for DB20 (typed before the form checked
    it).  Opened: that one length is taken out - the code's is used - and it is said; Save As
    gives a file a strict JSON reader takes, with everything else as it was.  (Save As wrote
    Infinity back.)"""
    from structstudio.app.document import Document
    from structstudio.model.project_settings import settings
    assert "Infinity" in LEGACY.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        _strict(LEGACY)
    d = Document()
    d.open(str(LEGACY))
    notes = [n[1] for n in d.notes if n[0] == "warning"]
    assert any("DB20 lap = inf" in t and "taken out" in t for t in notes)
    assert "DB20" not in settings(d.model).detailing_own
    assert not [e for e in d.model.validate() if e.code == "NONFINITE_VALUE"]
    out = tmp_path / "resaved.ssj.json"
    d.save(str(out))
    data = _strict(out)  # (no Infinity, no NaN)
    assert "Infinity" not in out.read_text(encoding="utf-8")
    # everything else is as the old file has it (read leniently for the comparison)
    old = json.loads(LEGACY.read_text(encoding="utf-8"))
    for key in ("units", "points", "frames", "areas", "materials", "frame_sections", "load_patterns"):
        assert data.get(key) == old.get(key), key


def test_p04_a_file_is_never_written_with_a_value_that_is_not_a_number(tmp_path):
    """Whatever puts an infinite value into a model, Save refuses it and names the value; the
    file that was there is as it was, the model stays (unsaved)."""
    from structstudio.app.document import Document
    path = tmp_path / "m.ssj.json"
    m = Model("m", "kN m")
    m.add_material("S", E=200e6, nu=0.3, weight_density=0, type="Steel")
    m.to_json(str(path))
    before = path.read_bytes()
    d = Document()
    d.open(str(path))
    d.edit(lambda mm: setattr(mm.materials["S"], "E", float("inf")))
    with pytest.raises(ModelError) as exc:
        d.save()
    assert exc.value.code == "NONFINITE_VALUE" and "materials.S.E" in exc.value.message and "Not saved" in exc.value.message
    assert path.read_bytes() == before and d.dirty
    assert "Infinity" in d.model.to_json()  # (as text, for the program itself: nothing is hidden)
    d.edit(lambda mm: setattr(mm.materials["S"], "E", 200e6))
    d.save()
    _strict(path)


def _own_lengths_form(app, own):
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    from structstudio.model.project_settings import settings
    d = Document()
    d.open(str(DETAIL / "input-two-storey.ssj.json"))
    s = settings(d.model)
    s.detailing_own = own
    d.model.design.project = s
    d.model.display_units.update(section_dim="mm")
    w = ProjectSettingsDialog(d)
    w._fill_detail()
    row = next(i for i, r in enumerate(w._rows) if r["size"] == "DB20")
    from structstudio.model.project_settings import DETAIL_KEYS
    col = 2 + [k for k, _t in DETAIL_KEYS].index("lap")
    return w, row, col


@pytest.mark.parametrize("typed", ["1e-400", "1e-30", "nan", "inf", "1e309", "-5", "abc", "8,5,0"])
def test_p04_a_slip_of_the_hand_does_not_clear_a_length_given_before(app, typed):
    """DB20 lap = 850 mm given by hand.  1e-400 typed over it is 0.0 to the computer - and 0
    meant "the code's": the 850 mm was thrown away.  What is not a length is refused and said
    (which bar, which length, what was typed); the 850 mm stays."""
    w, row, col = _own_lengths_form(app, {"DB20": {"lap": 0.85}})
    assert w.detail.item(row, col).text() == "850"
    w.detail.item(row, col).setText(typed)
    app.processEvents()
    assert w.own == {"DB20": {"lap": 0.85}}
    msg = w.detail_error.text()
    assert not w.detail_error.isHidden() and "DB20" in msg and "Lap B" in msg and repr(typed) in msg
    assert w.detail.item(row, col).text() == "850"


@pytest.mark.parametrize("typed, kept", [("", None), ("-", None), ("0", None), ("0.0", None), ("0,00", None),
                                         ("900", 0.9), ("850,4", 0.8504), ("850.4", 0.8504)])
def test_p04_control_empty_or_zero_is_the_codes_and_a_length_is_taken(app, typed, kept):
    w, row, col = _own_lengths_form(app, {"DB20": {"lap": 0.85}})
    w.detail.item(row, col).setText(typed)
    app.processEvents()
    assert w.detail_error.isHidden()
    if kept is None:
        assert w.own == {}
    else:
        assert w.own["DB20"]["lap"] == pytest.approx(kept, rel=1e-12)


def test_p04_a_length_given_by_hand_is_shown_as_it_was_given(app):
    """850.4 mm by hand is shown 850.4 (the code's lengths are whole millimetres; 850 would
    hide what was typed), 1 234.567 mm as 1234.567."""
    w, row, col = _own_lengths_form(app, {"DB20": {"lap": 0.8504, "ld": 1.234567}})
    from structstudio.model.project_settings import DETAIL_KEYS
    assert w.detail.item(row, col).text() == "850.4"
    assert w.detail.item(row, 2 + [k for k, _t in DETAIL_KEYS].index("ld")).text() == "1234.567"
    other = next(i for i, r in enumerate(w._rows) if r["size"] != "DB20")
    assert "." not in w.detail.item(other, col).text()  # (the code's: whole millimetres, as before)


# ------------------------------------------------------------------ I02
def _legacy_names(tmp_path, encoding="cp874"):
    """present.s2k with joint 2 named in Thai, written in a Windows code page (no mark)."""
    text = (IMP / "present.s2k").read_text(encoding="utf-8")
    text = text.replace("Joint=2 ", "Joint=Pข ").replace("JointJ=2", "JointJ=Pข").replace("Joint=1 ", "Joint=Pก ").replace("JointI=1", "JointI=Pก")
    p = tmp_path / f"names-{encoding}.s2k"
    p.write_bytes(text.encode(encoding))
    return p


@pytest.mark.parametrize("computer", ["cp874", "cp1252"])
def test_i02_the_code_page_chosen_gives_the_same_names_on_every_computer(tmp_path, computer):
    """A file written on a Thai computer (cp874, joints Pก and Pข), read on a Thai and on a
    Western one: with the code page chosen (Thai) the joints are Pก and Pข on both - the same
    IDs - with 2 joints, 1 frame and 1.5 kip at the base, also after Save / Open.  Left to the
    computer, the Western one reads P¡ and P¢ (and Save keeps them): that is still said."""
    import locale
    from structstudio.io.importers import encoding_choices
    path = _legacy_names(tmp_path)
    with patch.object(locale, "getpreferredencoding", lambda *a: computer):
        guess, choices = encoding_choices(str(path))
        assert guess == computer
        by = {enc: names for enc, _label, names in choices}
        assert by["cp874"][:2] == ["Pก", "Pข"] and by["cp1252"][:2] == ["P¡", "P¢"]  # (what the form shows)
        res = import_model(str(path), encoding="cp874")
        assert sorted(res.model.points) == ["Pก", "Pข"] and len(res.model.frames) == 1
        assert any("Read as cp874 (the code page chosen" in w for w in res.warnings)
        assert base_of(res)[2] == pytest.approx(1.5)
        out = tmp_path / f"saved-{computer}.ssj.json"
        res.model.to_json(str(out))
        again = Model.from_json(str(out))
        assert sorted(again.points) == ["Pก", "Pข"] and base_of(again)[2] == pytest.approx(1.5)
        left = import_model(str(path))  # (nothing chosen: this computer's code page, and said)
        want = ["Pก", "Pข"] if computer == "cp874" else ["P¡", "P¢"]
        assert sorted(left.model.points) == want and len(left.model.frames) == 1 and base_of(left)[2] == pytest.approx(1.5)
        assert any(f"read as {computer}" in w for w in left.warnings)


def test_i02_nothing_is_asked_of_a_file_that_says_its_encoding(tmp_path):
    from structstudio.io.importers import encoding_choices
    assert encoding_choices(str(IMP / "present.s2k")) is None  # (ASCII: UTF-8)
    assert encoding_choices(str(IMP / "XL-base.xlsx")) is None
    utf8 = tmp_path / "utf8.s2k"
    utf8.write_bytes(_legacy_names(tmp_path).read_bytes().decode("cp874").encode("utf-8"))
    assert encoding_choices(str(utf8)) is None
    res = import_model(str(utf8), encoding="cp1252")  # (a choice left over is not used on it)
    assert sorted(res.model.points) == ["Pก", "Pข"]
    bom = tmp_path / "bom.s2k"
    bom.write_bytes(_legacy_names(tmp_path).read_bytes().decode("cp874").encode("utf-16"))
    assert encoding_choices(str(bom)) is None and sorted(import_model(str(bom), encoding="cp1252").model.points) == ["Pก", "Pข"]


def test_i02_the_form_shows_the_names_and_starts_at_this_computers(app, tmp_path):
    from structstudio.app.encoding_dialog import EncodingDialog
    from structstudio.io.importers import encoding_choices
    guess, choices = encoding_choices(str(_legacy_names(tmp_path)))
    d = EncodingDialog("names.s2k", "cp1252", choices)
    assert d.encoding() == "cp1252" and "P¡, P¢" in d.list.currentItem().text()
    rows = [d.list.item(i).text() for i in range(d.list.count())]
    thai = next(i for i, t in enumerate(rows) if t.startswith("Thai (cp874)"))
    assert "Pก, Pข" in rows[thai]
    d.list.setCurrentRow(thai)
    assert d.encoding() == "cp874"


# ------------------------------------------------------------------ P-C
def test_pc_the_import_report_counts_what_was_read(tmp_path):
    """Per kind of thing: rows in the file, read, skipped, rejected - and they add up."""
    res = import_model(str(IMP / "present.s2k"))
    assert res.counts["Joints"] == {"source": 2, "read": 2, "skipped": 0}
    assert res.counts["Frames"] == {"source": 1, "read": 1, "skipped": 0}
    assert res.counts["Materials"]["read"] == 1 and res.counts["Load patterns"]["read"] == 1
    assert res.counts["Joint loads"] == {"source": 1, "read": 1}
    for line in ("Joints: 2 in the file, 2 read, 0 skipped, 0 rejected", "Frames: 1 in the file, 1 read",
                 "Joint loads: 1 in the file, 1 read, 0 skipped, 0 rejected", "Materials: 1 in the file, 1 read",
                 "Load patterns: 1 in the file, 1 read"):
        assert line in res.report, line
    for name in ("orphan.s2k", "POINT-orphan.s2k", "POINTrotated-joint.s2k", "XL-base.xlsx", "XL-text1.xlsx"):
        r = import_model(str(IMP / name))
        for cat, c in r.counts.items():
            assert c.get("source", 0) == c.get("read", 0) + c.get("skipped", 0) + c.get("rejected", 0), (name, cat, c)


def _plan_file(folder, length_mm):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_references import dxf, line
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "plan.dxf"
    p.write_text(dxf(line(0, 0, length_mm, 0), insunits=4), encoding="ascii")
    return p


def test_pc_two_drawings_of_one_name_are_told_apart(app, tmp_path):
    """project-A/plan.dxf (4 m) and project-B/plan.dxf (14 m): the reference says which file
    it reads - the whole path, its size on disk, a check code of its contents, its unit and
    its size in the model - and Choose File shows both and takes the other one only when it
    is confirmed."""
    from PySide6 import QtWidgets
    from structstudio.app import cadref, ref_ui
    from structstudio.app.document import Document
    a, b = _plan_file(tmp_path / "project-A", 4000), _plan_file(tmp_path / "project-B", 14000)
    d = Document()
    name = cadref.add_reference(d, str(a))
    ref = d.model.references[name]
    now = cadref.source_info(ref, d.model, d.path)
    fa, fb = cadref.file_fingerprint(str(a)), cadref.file_fingerprint(str(b))
    assert now["kind"] == "file" and now["path"] == str(a) and now["sha"] == fa["sha"] != fb["sha"]
    assert now["unit"] == "mm" and now["size"][0] == pytest.approx(4.0)
    text = cadref.source_text(now, "m")
    assert str(a) in text and f"check {fa['sha']}" in text and "unit mm" in text and "4 x 0 m" in text
    reading = cadref.relink_check(d, name, str(b), d.path)
    seen = {}

    def run(box):
        seen["text"] = box.informativeText()
        seen["hit"] = next((x for x in box.buttons() if x.text() == seen.get("press")), None)
        return 0
    B = QtWidgets.QMessageBox
    with patch.object(B, "exec", run), patch.object(B, "clickedButton", lambda box: seen.get("hit")):
        assert ref_ui.confirm_source(None, name, now, str(b), reading, "m") is False  # (Cancel: not taken)
        assert str(a) in seen["text"] and str(b) in seen["text"] and fa["sha"] in seen["text"] and fb["sha"] in seen["text"]
        assert "4 x 0 m" in seen["text"] and "14 x 0 m" in seen["text"]
        seen["press"] = "Use This File"
        assert ref_ui.confirm_source(None, name, now, str(b), reading, "m") is True
    with patch.object(B, "exec", side_effect=AssertionError("not asked")):
        assert ref_ui.confirm_source(None, name, now, str(a), reading, "m") is True  # (the same file: a reload)
    gone = cadref.source_info(ref, d.model, d.path)
    a.unlink()
    cadref._CACHE.clear()
    assert cadref.source_text(cadref.source_info(ref, d.model, d.path), "m") == "file not found" and gone["sha"]
