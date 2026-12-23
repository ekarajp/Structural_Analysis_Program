"""The 60-item list of 12 Dec 2026, round 7: what was still "in part" after round 6 - the
shells of a time history at every step (R02), the import summary of every text importer and
of masses (P-C), the screen that checks a ground-motion record (P-G), joint details in the
3-D window (P-I), the trace of any joint and of contours (P-F), the support bundle (P-N),
experimental commands (P-M), the installation check (P-L), the acceptance record (P-O).

Independent answers are in each test.
"""
import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.io.importers import import_model
from structstudio.model import FIXED, FrameSection, ModelError

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

DATA = Path(__file__).parents[1] / "data" / "fix60"
ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ------------------------------------------------------------------ P-C
E2K = """$ PROGRAM INFORMATION
  PROGRAM  "ETABS"  VERSION "21.0.0"
$ CONTROLS
  UNITS  "KN"  "M"  "C"
$ STORIES - IN SEQUENCE FROM TOP
  STORY "S1"  HEIGHT 3
  STORY "Base"  ELEV 0
$ MATERIAL PROPERTIES
  MATERIAL  "C30"    TYPE "Concrete"  WEIGHTPERVOLUME 24
  MATERIAL  "C30"    SYMTYPE "Isotropic"  E 27000000  U 0.2  A 0.00001
$ FRAME SECTIONS
  FRAMESECTION  "C40"  MATERIAL "C30"  SHAPE "Concrete Rectangular"  D 0.4  B 0.4
$ POINT COORDINATES
  POINT "1"  0 0
  POINT "2"  5 0
$ LINE CONNECTIVITIES
  LINE  "C1"  COLUMN  "1"  "1"  1
  LINE  "C2"  COLUMN  "2"  "2"  1
  LINE  "B1"  BEAM  "1"  "2"  0
$ POINT ASSIGNS
  POINTASSIGN  "1"  "Base"  RESTRAINT "UX UY UZ RX RY RZ"
  POINTASSIGN  "2"  "Base"  RESTRAINT "UX UY UZ RX RY RZ"
  POINTASSIGN  "2"  "S1"  MASSUXUY 1.5
$ LINE ASSIGNS
  LINEASSIGN  "C1"  "S1"  SECTION "C40"
  LINEASSIGN  "C2"  "S1"  SECTION "C40"
  LINEASSIGN  "B1"  "S1"  SECTION "NOSUCH"
$ LOAD PATTERNS
  LOADPATTERN "Dead"  TYPE  "Dead"  SELFWEIGHT  1
  LOADPATTERN "Live"  TYPE  "Live"  SELFWEIGHT  0
$ POINT OBJECT LOADS
  POINTLOAD  "1"  "S1"  TYPE "FORCE"  LC "Live"  FX 10
  POINTLOAD  "2"  "S1"  TYPE "FORCE"  LC "Wind"  FX 5
$ FRAME OBJECT LOADS
  LINELOAD  "B1"  "S1"  TYPE "UNIFF"  DIR "GRAV"  LC "Live"  FVAL 8
"""


def _adds_up(counts):
    for kind, c in counts.items():
        assert c.get("source", 0) == c.get("read", 0) + c.get("skipped", 0) + c.get("rejected", 0), (kind, c)


def test_pc_an_e2k_file_is_summed_up_and_what_is_lost_is_listed(tmp_path):
    """Written by hand: 3 frames (one with a section that is not defined), 2 joint loads (one
    of a pattern that is not defined), 1 frame load (on the frame that was lost), 1 joint
    mass, 1 material, 2 load patterns.  Read + skipped = in the file, for every kind."""
    path = tmp_path / "two.e2k"
    path.write_text(E2K)
    res = import_model(str(path))
    c = res.counts
    assert c["Frames"] == {"source": 3, "read": 2, "skipped": 1}
    assert c["Joint loads"] == {"source": 2, "read": 1, "skipped": 1}
    assert c["Frame loads"] == {"source": 1, "skipped": 1}
    assert c["Joint masses"] == {"source": 1, "read": 1}
    assert c["Materials"] == {"source": 1, "read": 1} and c["Load patterns"] == {"source": 2, "read": 2}
    _adds_up(c)
    assert len(res.losses) == 3 and len(res.model.frames) == 2
    assert any("Frame B1 S1" in x and "NOSUCH" in x for x in res.losses)
    assert any("Joint load 2 S1" in x and "Wind" in x for x in res.losses)
    assert any("Frame load B1 S1" in x and "unknown frame" in x for x in res.losses)
    for line in ("Frames: 3 in the file, 2 read, 1 skipped, 0 rejected", "Joint masses: 1 in the file, 1 read",
                 "Not imported:"):
        assert line in res.report, line
    m = res.model
    assert m.points["2@S1"].mass[:2] == (1.5, 1.5)
    assert c["Plan joints"] == {"source": 2, "read": 2}
    # what is lost stops the analysis until it is accepted (as for table files)
    assert any(i.code == "IMPORT_INCOMPLETE" for i in m.validate())
    with pytest.raises(ModelError):
        analyze(m)
    assert len(m.accept_import_issues()) == 3
    m.add_linear_static_case("Live", {"Live": 1.0})  # (the file defines no load case)
    r = analyze(m, ["Live"])
    assert r.base_reaction_envelope("Live").max[0] == pytest.approx(-10.0, abs=1e-8)  # (the one load read: 10 kN)


def test_pc_lines_with_no_section_of_a_real_file_are_listed_not_dropped_in_silence():
    """Example12.e2k of the verification set has four lines of section NONE (one per story):
    they are not members - and are now named, with the counts adding up."""
    res = import_model(str(ROOT / "tests" / "verification" / "data" / "etabs" / "Example12.e2k"))
    c = res.counts["Frames"]
    assert c["skipped"] == 4 and c["source"] == c["read"] + 4 and len(res.model.frames) == c["read"]
    frames = [x for x in res.losses if x.startswith("Frame ")]
    assert len(frames) == 4 and all("no section (NONE)" in x and x.startswith("Frame L1 ") for x in frames)
    # This file also defines COMB1 solely from unsupported history HIST1.
    assert len(res.losses) == 5 and any("COMB1" in x and "HIST1" in x for x in res.losses)
    assert "COMB1" not in res.model.load_combinations
    _adds_up(res.counts)
    assert any(i.code == "IMPORT_INCOMPLETE" for i in res.model.validate())


LEGACY = """; SAP2000 v7 input file
SYSTEM
  DOF=UX,UY,UZ,RX,RY,RZ  LENGTH=M  FORCE=KN

JOINT
  1  X=0  Y=0  Z=0
  2  X=3  Y=0  Z=0

RESTRAINT
  ADD=1  DOF=U1,U2,U3,R1,R2,R3

MASS
  ADD=2  U1=2  U2=2  U3=2

MATERIAL
  NAME=STEEL  IDES=S  M=7.85  W=0
    E=200000000  U=0.3  A=1.2E-05

FRAME SECTION
  NAME=FSEC1  MAT=STEEL  A=0.01  J=0.0001  I=0.0002,0.0001  AS=0,0

FRAME
  1  J=1,2  SEC=FSEC1  ANG=0
  2  J=2,9  SEC=FSEC1  ANG=0

LOAD
  NAME=TIP
    TYPE=FORCE
      ADD=2  UZ=-10
      ADD=7  UZ=-99
  NAME=UDL
    TYPE=DISTRIBUTED SPAN
      ADD=1,2,1  RD=0,1  UZ=-4,-4

END
"""


def test_pc_a_legacy_s2k_file_is_summed_up_too(tmp_path):
    """Frame 2 ends at joint 9 and a load is on joint 7 - neither joint is in the file; the
    distributed load is on frames 1 and 2.  Lost: 1 frame, 1 joint load, 1 frame load."""
    path = tmp_path / "old.s2k"
    path.write_text(LEGACY)
    res = import_model(str(path))
    assert res.kind == "s2k_legacy"
    c = res.counts
    assert c["Joints"] == {"source": 2, "read": 2} and c["Frames"] == {"source": 2, "read": 1, "skipped": 1}
    assert c["Joint loads"] == {"source": 2, "read": 1, "skipped": 1}
    assert c["Frame loads"] == {"source": 2, "read": 1, "skipped": 1}
    assert c["Joint masses"] == {"source": 1, "read": 1} and c["Materials"] == {"source": 1, "read": 1}
    assert c["Load patterns"] == {"source": 2, "read": 2}
    _adds_up(c)
    assert sorted(res.losses) == sorted([
        "Frame 2: a joint or its section 'FSEC1' is not defined (FRAME)",
        "Joint 7 is not in the model: its load is lost (LOAD, pattern TIP)",
        "Frame 2 is not in the model: its load is lost (LOAD, pattern UDL)"])
    assert "Frames: 2 in the file, 1 read, 1 skipped, 0 rejected" in res.report and "Not imported:" in res.report
    m = res.model
    assert m.points["2"].mass == (2.0, 2.0, 2.0)
    assert any(i.code == "IMPORT_INCOMPLETE" for i in m.validate())
    m.accept_import_issues()
    r = analyze(m, ["TIP", "UDL"])
    assert r.base_reaction_envelope("TIP").max[2] == pytest.approx(10.0, abs=1e-8)  # (statics: the 10 kN read)
    assert r.base_reaction_envelope("UDL").max[2] == pytest.approx(4.0 * 3.0, abs=1e-8)  # (4 kN/m over 3 m)


def test_pc_masses_of_a_table_file_are_counted_and_a_mass_on_no_joint_is_told(tmp_path):
    """The reviewer's present.s2k with a table of joint masses added: one on joint 2 and one
    on a joint that is not there."""
    text = (DATA / "imports" / "present.s2k").read_text()
    table = ('TABLE:  "JOINT ADDED MASS ASSIGNMENTS"\n'
             '   Joint=2   CoordSys=GLOBAL   Mass1=1.5   Mass2=1.5   Mass3=0\n'
             '   Joint=77   CoordSys=GLOBAL   Mass1=9   Mass2=9   Mass3=0\n \n')
    marker = "END TABLE DATA"
    assert marker in text
    path = tmp_path / "mass.s2k"
    path.write_text(text.replace(marker, table + marker))
    res = import_model(str(path))
    assert res.counts["Joint masses"] == {"source": 2, "read": 1, "skipped": 1}
    _adds_up(res.counts)
    assert res.model.points["2"].mass[:2] == (1.5, 1.5)
    assert any("Joint 77 is not in the model: its mass is lost" in x for x in res.losses)
    assert "Joint masses: 2 in the file, 1 read, 1 skipped, 0 rejected" in res.report


def test_pc_two_pdf_sheets_of_one_name_are_told_apart(app, tmp_path):
    """Two different PDF sheets both called plan.pdf in two folders: the reference names the
    file it reads (whole path, check code, size) and another one is taken only when confirmed."""
    pytest.importorskip("pypdf")
    from structstudio.app import cadref, ref_ui
    from structstudio.app.document import Document
    src = Path(__file__).parent / "data" / "cad_review"
    a, b = tmp_path / "A" / "plan.pdf", tmp_path / "B" / "plan.pdf"
    for dst, name in ((a, "mixed-scales.pdf"), (b, "cropped-page.pdf")):
        dst.parent.mkdir()
        shutil.copyfile(src / name, dst)
    d = Document()
    name = cadref.add_reference(d, str(a))
    ref = d.model.references[name]
    now = cadref.source_info(ref, d.model, d.path)
    fa, fb = cadref.file_fingerprint(str(a)), cadref.file_fingerprint(str(b))
    assert now["path"] == str(a) and now["sha"] == fa["sha"] != fb["sha"]
    text = cadref.source_text(now, "m")
    assert str(a) in text and f"check {fa['sha']}" in text
    reading = cadref.relink_check(d, name, str(b), d.path)
    seen = {}

    def run(box):
        seen["text"] = box.informativeText()
        return 0
    B = QtWidgets.QMessageBox
    with patch.object(B, "exec", run), patch.object(B, "clickedButton", lambda box: None):
        assert ref_ui.confirm_source(None, name, now, str(b), reading, "m") is False  # (not confirmed: not taken)
    assert str(a) in seen["text"] and str(b) in seen["text"] and fa["sha"] in seen["text"] and fb["sha"] in seen["text"]


# ------------------------------------------------------------------ P-G
def _doc():
    from structstudio.app.document import Document
    return Document()


def test_pg_the_record_screen_shows_the_file_before_and_after_the_choice(app, tmp_path):
    """irregular.txt (8 points by hand: steps 0.001 to 0.01 s, one sample of 0.8 g).  The
    screen says how it was read, 8 points / 0.05 s / 0.8 g, and for each way what goes into
    the model: finest 51 points at 0.001 s, peak 0.8 g; median 6 points, peak 0.01 g
    (-98.75 %).  Nothing is in the model until Add Function."""
    from structstudio.app.record_dialog import RecordDialog
    doc = _doc()
    d = RecordDialog(doc)
    assert d.table.rowCount() == 0 and not d.add_btn.isEnabled()
    d.set_file(str(DATA / "dynamics" / "irregular.txt"))
    v = d.view
    assert v["format"] == "time, acceleration" and not v["regular"] and d.way.isEnabled() and d.add_btn.isEnabled()
    assert (v["before"]["npts"], v["before"]["pga"]) == (8, 0.8) and v["before"]["duration"] == pytest.approx(0.05)
    assert v["after"]["npts"] == 51 and v["after"]["pga"] == pytest.approx(0.8) and v["change"] == pytest.approx(0.0)
    text = d.info.text()
    for part in ("Read as: time, acceleration", "In the file: 8 points, step 0.001 to 0.01 s, 0.05 s, peak 0.8 g",
                 "Resampled (finest step): 51 points, step 0.001 s, 0.05 s, peak 0.8 g", "Peak change: +0.00 %"):
        assert part in text, (part, text)
    assert len(d.plot.raw[0]) == 8 and len(d.plot.used[0]) == 51  # (both drawn: the file's and those used)
    d.way.setCurrentIndex(1)  # median
    v = d.view
    assert v["after"]["npts"] == 6 and v["after"]["pga"] == pytest.approx(0.01)
    assert v["change"] == pytest.approx((0.01 - 0.8) / 0.8)
    assert "Resampled (median step): 6 points" in d.info.text() and "Peak change: -98.75 %" in d.info.text()
    assert not doc.model.functions and not doc.dirty  # (looked at only)
    d.way.setCurrentIndex(0)
    d.name.setText("EQ1")
    d._add()
    f = doc.model.functions["EQ1"]
    assert len(f.times) == 51 and max(abs(x) for x in f.values) == pytest.approx(0.8)
    assert f.times[0] == 0.0 and f.times[-1] == pytest.approx(0.05)
    assert d.table.rowCount() == 1 and [d.table.item(0, c).text() for c in range(4)] == ["EQ1", "51", "0.05", "0.8"]
    doc.undo()
    assert "EQ1" not in doc.model.functions  # (one undo step)


def test_pg_a_file_that_reads_two_ways_is_chosen_on_the_screen(app, tmp_path):
    """Two columns whose first rises like a time axis (step 0.02 s), with a time step of
    0.01 s typed: the screen says it cannot tell and takes nothing; each choice then gives
    its own numbers - 5 points over 0.08 s, or 10 accelerations over 0.09 s."""
    from structstudio.app.record_dialog import RecordDialog
    p = tmp_path / "two.txt"
    p.write_text("0.00 0.01\n0.02 0.02\n0.04 -0.03\n0.06 0.01\n0.08 0.00\n", encoding="utf-8")
    d = RecordDialog(_doc())
    d.set_file(str(p))
    assert d.view["before"]["npts"] == 5 and d.view["regular"] and not d.way.isEnabled()
    d.dt.setText("0.01")
    d.refresh()
    assert "error" in d.view and "columns=" in d.info.text() and not d.add_btn.isEnabled()
    assert d.plot.raw is None
    d.columns.setCurrentIndex(1)  # time, acceleration
    assert d.view["before"]["npts"] == 5 and d.view["before"]["duration"] == pytest.approx(0.08)
    assert d.view["before"]["pga"] == pytest.approx(0.03) and d.add_btn.isEnabled()
    d.columns.setCurrentIndex(2)  # acceleration only
    assert d.view["before"]["npts"] == 10 and d.view["before"]["duration"] == pytest.approx(0.09)
    assert d.view["before"]["pga"] == pytest.approx(0.08)  # (the "times" read as accelerations: 0.08 the largest)
    d.units.setCurrentIndex(UNITS_CM)
    assert d.view["before"]["pga"] == pytest.approx(0.08 * 0.01 / 9.80665, rel=1e-6)


UNITS_CM = 2  # cm/s2


def test_pg_a_function_in_use_is_not_deleted(app):
    from structstudio.app.record_dialog import RecordDialog
    doc = _doc()
    m = doc.model
    m.add_time_history_function("EQ", [0, 0.01, 0.02], [0, 0.1, 0])
    m.add_time_history_function("Spare", [0, 0.01], [0, 0.2])
    m.add_time_history_case("TH", [("accel", "UX", "EQ", 9.81)])
    d = RecordDialog(doc)
    assert d.table.rowCount() == 2
    with patch.object(QtWidgets.QMessageBox, "warning") as said:
        d.table.selectRow(0)
        d._delete()
    assert "EQ" in m.functions and "used by TH" in said.call_args[0][2]
    d.table.selectRow(1)
    d._delete()
    assert "Spare" not in m.functions and d.table.rowCount() == 1


def test_pg_the_command_is_in_the_menu_and_no_longer_planned(app):
    from structstudio.app.menu_commands import MenuCommandsMixin
    src = (ROOT / "structstudio" / "app" / "menu_commands.py").read_text(encoding="utf-8")
    assert '"define.th_functions": self.define_th_functions' in src
    assert hasattr(MenuCommandsMixin, "define_th_functions")
    status = (ROOT / "docs" / "FEATURE-STATUS.md").read_text(encoding="utf-8")
    planned = status.split("## Planned", 1)[1].split("\n## ", 1)[0]
    assert "Functions > Time History" not in planned and "Functions > Response Spectrum" in planned


# ------------------------------------------------------------------ P-N
def _beam():
    from structstudio.model import Material
    m = Model("Tower-A", units="kN-m")
    m.materials["S"] = Material("S", E=2.0e8, nu=0.3)
    m.frame_sections["F"] = FrameSection("F", material="S", A=0.01, I33=2e-4, I22=2e-4, J=1e-4)
    m.add_point(0, 0, 0, name="1").restraints = FIXED
    m.add_point(2, 0, 0, name="2")
    m.add_frame("1", "2", "F", name="B1")
    m.add_load_pattern("P")
    m.add_point_load("2", "P", (0.0, 0.0, -10.0))
    m.add_linear_static_case("P", {"P": 1.0})
    return m


def test_pn_the_support_bundle_hides_the_customer_and_still_repeats_the_result(tmp_path):
    """A model with project information, a reference drawing and data of another program:
    the bundle (customer data hidden) holds none of it - not in the model, not in the texts -
    says what was left out, and the model in it gives the same answer (statics: 10 kN)."""
    from structstudio import support
    from structstudio.model.references import CadReference
    from structstudio.provenance import build_id, model_hash
    m = _beam()
    m.info.name, m.info.engineer, m.info.company, m.info.owner = "Tower-A", "Somchai P.", "ACME Design", "Mr Owner"
    m.references["plan.dxf"] = CadReference(name="plan.dxf", path=r"C:\Jobs\ACME\Tower-A\plan.dxf")
    r = analyze(m)
    m.unknown_data = {"vendor_block": {"client": "ACME"}}  # (kept with the file; such a model is not analysed)
    project = str(tmp_path / "ACME Tower-A" / "tower-a.ssj.json")
    log = tmp_path / "app.log"
    log.write_text(f"[t] opened {project}\n[t] start\n", encoding="utf-8")
    out = support.write_bundle(str(tmp_path / "b.zip"), m, r, project_path=project, status="current",
                               log_path=str(log), note=f"see {project}", checks=[])
    with zipfile.ZipFile(out["path"]) as z:
        names = sorted(z.namelist())
        texts = {n: z.read(n).decode("utf-8") for n in names}
    assert names == ["README.txt", "check.txt", "log.txt", "machine.json", "model.ssj.json", "note.txt", "provenance.json"]
    for word in ("ACME", "Somchai", "Mr Owner", "tower-a", "Tower-A", "plan.dxf", "vendor_block"):
        for n, t in texts.items():
            assert word not in t, (word, n)
    prov = json.loads(texts["provenance.json"])
    assert prov["build"] == build_id()["build"] and prov["model"] == {"sha256": model_hash(m), "customer_data": "hidden"}
    assert prov["results"]["status"] == "current" and prov["units"]["force"] == "kN"
    assert "<project file>" in texts["log.txt"] and "<project file>" in texts["note.txt"]
    readme = texts["README.txt"]
    for part in ("project information: company, engineer, name, owner", "1 reference drawing(s)",
                 "data of another program kept with the file: 1 block(s)", "Nothing was sent anywhere"):
        assert part in readme, part
    back = Model.from_dict(json.loads(texts["model.ssj.json"]))
    assert back.info.name == "(hidden)" and not back.references and set(back.frames) == {"B1"}
    assert analyze(back).base_reaction_envelope("P").max[2] == pytest.approx(10.0, abs=1e-9)
    # asked for with the customer's data: it is all there, and the README says so
    full = support.write_bundle(str(tmp_path / "full.zip"), m, r, project_path=project, hide_customer=False, checks=[])
    with zipfile.ZipFile(full["path"]) as z:
        text = z.read("model.ssj.json").decode("utf-8")
        assert "ACME Design" in text and "plan.dxf" in text and "Customer data is IN this bundle" in z.read("README.txt").decode()
    assert json.loads(zipfile.ZipFile(full["path"]).read("provenance.json"))["model"]["file"] == "tower-a.ssj.json"
    assert m.info.company == "ACME Design" and "plan.dxf" in m.references  # (the model itself is not touched)


def test_pn_bar_sizes_and_pictures_carry_what_they_are_traced_back_by(app, tmp_path):
    """The CSV of bar sizes stays as it was (it is read back by Import) with a file beside
    it; a picture saved from a window with a model gets one too - build, model, units and
    the SHA-256 of the file they belong to."""
    import hashlib
    from PySide6 import QtGui
    from structstudio.app import capture
    from structstudio.app.rebar_manager import RebarSizesDialog
    from structstudio.provenance import build_id, model_hash
    m = _beam()
    doc = _doc()
    doc.model = m
    d = RebarSizesDialog(doc)
    path = tmp_path / "sizes.csv"
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
        d.export_file()
    side = json.loads((tmp_path / "sizes.csv.meta.json").read_text(encoding="utf-8"))
    assert side["build"] == build_id()["build"] and side["table"] == "Rebar sizes"
    assert side["file"] == {"name": "sizes.csv", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert path.read_text(encoding="utf-8").splitlines()[0] == "standard,name,diameter,area,mass,mass_source"  # (the CSV is the import format still)

    class Win(QtWidgets.QWidget):
        pass
    w = Win()
    w.doc = doc
    pm = QtGui.QPixmap(8, 8)
    pm.fill(QtGui.QColor("white"))
    pic = tmp_path / "view.png"
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(pic), "")), \
            patch("structstudio.app.file_guard.refuse", return_value=False):
        assert capture.save_picture(w, pm, "Capture Current Window", "view.png") == str(pic)
    side = json.loads((tmp_path / "view.png.meta.json").read_text(encoding="utf-8"))
    assert side["model"]["sha256"] == model_hash(m) and side["table"] == "Capture Current Window"
    assert side["file"]["sha256"] == hashlib.sha256(pic.read_bytes()).hexdigest() and side["units"]["length"] == "m"


# ------------------------------------------------------------------ P-M
def test_pm_experimental_is_what_the_code_calls_beta_and_nothing_else():
    """The one reader the program marks "beta" - in its own text and in the warning it gives -
    is listed as experimental with that reason; the list is not kept by hand: it is the
    importers' table, and a model read by that reader says the same."""
    from structstudio.app import feature_status as fs
    from structstudio.io import importers, s2k_legacy
    parts = fs.experimental()
    assert [p["kind"] for p in parts] == list(importers.BETA) == ["s2k_legacy"]
    assert "beta" in parts[0]["reason"] and ".s2k" in parts[0]["what"]
    assert "beta" in (s2k_legacy.__doc__ or "").lower()
    res = import_model(str(ROOT / "tests" / "data" / "import" / "sap2000_v7_cantilever.s2k"))
    assert res.kind in importers.BETA and any("beta reader" in w for w in res.warnings)
    # only the command it is reached by carries the note
    assert fs._note("File > Import > X Model (.e2k .s2k)...") and not fs._note("File > Export > Y (.s2k)...")
    assert not fs._note("File > Import > AutoCAD Floor Plan (.dxf .dwg)...")
    doc = (ROOT / "docs" / "FEATURE-STATUS.md").read_text(encoding="utf-8")
    assert "## Experimental (1)" in doc and parts[0]["what"] in doc and "no command is classed so yet" not in doc


# ------------------------------------------------------------------ P-L
def test_pl_the_installation_check_passes_here_and_names_what_it_looked_at():
    from structstudio import selfcheck
    rows = selfcheck.run_checks()
    by = {r["name"]: r for r in rows}
    assert not selfcheck.failed(rows), selfcheck.as_text(rows)
    for name in ("Python", "numpy", "scipy", "PySide6", "vtk", "openpyxl", "pypdf", "Program", "Program files",
                 "Program folder", "Recovery folder", "Temporary folder", "Solver (default)",
                 "Solver (fallback, SciPy)", "PDF sheets"):
        assert by[name]["ok"] is True, by[name]
    assert "1 page, 4 lines, 155.222 mm" in by["PDF sheets"]["detail"]  # (160 x 60 pt: 440 pt = 155.222 mm)
    assert by["Kind of copy"]["ok"] is None or by["Kind of copy"]["ok"] is True
    text = selfcheck.as_text(rows)
    assert "Nothing failed on this machine" in text and "not the test of a clean installation" in text


def test_pl_a_missing_library_is_a_failure_with_the_way_to_repair_it():
    """pypdf taken away (as on the machine of the report): the check fails on two rows, says
    what is lost and the command that repairs it - and never passes by leaving the row out."""
    import builtins
    from structstudio import selfcheck
    real = builtins.__import__

    def no_pypdf(name, *a, **k):
        if name == "pypdf" or name.startswith("pypdf."):
            raise ModuleNotFoundError("No module named 'pypdf'")
        return real(name, *a, **k)
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "pypdf" or k.startswith("pypdf.")}
    try:
        with patch.object(builtins, "__import__", no_pypdf), \
                patch("importlib.import_module", lambda n: no_pypdf(n) if n == "pypdf" else real(n)):
            libs = {r["name"]: r for r in selfcheck.check_libraries()}
            pdf = selfcheck.check_pdf()
    finally:
        sys.modules.update(saved)
    assert libs["pypdf"]["ok"] is False and "PDF sheets cannot be placed" in libs["pypdf"]["detail"]
    assert 'pip install "pypdf>=3.9"' in libs["pypdf"]["fix"]
    assert pdf[0]["ok"] is False and "pypdf" in pdf[0]["detail"] and 'pip install "pypdf>=3.9"' in pdf[0]["fix"]
    text = selfcheck.as_text([libs["pypdf"]] + pdf)
    assert "FAILED pypdf" in text and "To repair:" in text and text.splitlines()[-2] == "2 failed"


def test_pl_the_check_runs_without_a_window_and_its_exit_code_tells(tmp_path):
    """python -m structstudio.app --check: the rows on standard output, exit code 0; with a
    recovery folder that cannot be made, exit code 1 and the row FAILED."""
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "STRUCTSTUDIO_RECOVERY_DIR": str(tmp_path / "rec")}
    run = subprocess.run([sys.executable, "-m", "structstudio.app", "--check"], cwd=str(ROOT), env=env,
                         capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stdout[-800:]
    assert "OK     Solver (default)" in run.stdout and "OK     PDF sheets" in run.stdout
    blocker = tmp_path / "file"
    blocker.write_text("x")
    env["STRUCTSTUDIO_RECOVERY_DIR"] = str(blocker / "rec")  # (a folder under a file: cannot be made)
    run = subprocess.run([sys.executable, "-m", "structstudio.app", "--check"], cwd=str(ROOT), env=env,
                         capture_output=True, text=True, timeout=180)
    assert run.returncode == 1 and "FAILED Recovery folder" in run.stdout and "1 failed" in run.stdout


# ------------------------------------------------------------------ P-B
CRASH_CHILD = r"""
import os, sys, json
sys.path.insert(0, {root!r}); sys.path.insert(0, {tests!r})
from PySide6 import QtCore, QtWidgets
app = QtWidgets.QApplication([])
from structstudio.app.document import Document
from structstudio.app.mainwindow import MainWindow
from test_fix60_round2_window import small
path = {path!r}
small('Version A').to_json(path)
s = QtCore.QSettings({ini!r}, QtCore.QSettings.IniFormat)
s.setValue('recovery/minutes', 0.2)            # 12 s: the program's own 30 s timer then writes at its first tick
w = MainWindow(Document(), s)                  # (never shown)
w.doc.ask_unlock = lambda: True
w.doc.open(path)
w.doc.edit(lambda m: setattr(m.info, 'name', 'Version B')); w.doc.save()
w.doc.edit(lambda m: (setattr(m.info, 'name', 'Version C'), m.add_point(9.0, 9.0, 0.0, name='C1')))
assert w._recovery_timer.isActive() and w._recovery_timer.interval() == 30000
folder = os.environ['STRUCTSTUDIO_RECOVERY_DIR']
def look():
    if any(n.endswith('.meta.json') for n in (os.listdir(folder) if os.path.isdir(folder) else [])):
        if not os.path.exists({ready!r}):
            with open({ready!r} + '.writing', 'w') as f:
                f.write(str(os.getpid()))
            os.replace({ready!r} + '.writing', {ready!r})
t = QtCore.QTimer(); t.timeout.connect(look); t.start(250)
app.exec()                                     # (runs until it is killed)
"""


def test_pb_the_programs_own_timer_writes_the_point_and_a_killed_program_leaves_it(tmp_path):
    """The whole path, with nothing called by hand: a window with unsaved work C (main file
    B, backup A), its own 30 s timer, the time between points from the settings (12 s) - the
    point appears at the first tick; then the process is KILLED (no clean-up of any kind).
    Another program finds the point: Version C with its 3 joints, and B and A as they were."""
    import hashlib
    import signal
    import time
    from structstudio.app import recovery
    folder, path, ready = tmp_path / "rec", tmp_path / "job.ssj.json", tmp_path / "ready"
    env = dict(os.environ, STRUCTSTUDIO_RECOVERY_DIR=str(folder),
               QT_QPA_PLATFORM="windows" if sys.platform == "win32" else "offscreen",
               HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path))
    env.pop("STRUCTSTUDIO_GUI_CHILD", None)
    code = CRASH_CHILD.format(root=str(ROOT), tests=str(Path(__file__).parent), path=str(path),
                              ini=str(tmp_path / "s.ini"), ready=str(ready))
    proc = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.monotonic()
        while not ready.exists():
            assert proc.poll() is None, f"the program ended by itself (code {proc.returncode})"
            assert time.monotonic() - t0 < 120, "no recovery point after 120 s"
            time.sleep(0.25)
        waited = time.monotonic() - t0
        assert recovery.found(str(folder)) == []  # (the program still runs: the point is its own)
        if sys.platform == "win32":
            # A Windows venv can launch a redirector. Kill our test interpreter,
            # which wrote the ready marker, so it cannot keep running detached.
            os.kill(int(ready.read_text()), signal.SIGTERM)
        else:
            proc.send_signal(signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
        proc.wait(30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode != 0 and waited > 12.0  # (killed; and not before the time set)
    entries = recovery.found(str(folder))
    assert len(entries) == 1 and entries[0]["name"] == "Version C" and not entries[0]["damaged"]
    assert entries[0]["project"] == str(path) and "3 joints" in recovery.preview(entries[0])
    back = recovery.recover(entries[0])
    assert back.info.name == "Version C" and "C1" in back.points
    assert Model.from_json(str(path)).info.name == "Version B"
    assert Model.from_json(str(path) + ".bak").info.name == "Version A"


# ------------------------------------------------------------------ P-O
def test_po_the_acceptance_record_counts_a_run_and_claims_nothing(tmp_path):
    """A junit file written by hand: 3 passed, 1 failed, 2 skipped (two reasons) in three
    folders.  The record gives those counts by folder and by verification file, names the
    failure and the reasons for skipping, names the build - and leaves the review, the clean
    installation and the rights "Pending" with no statement of fitness."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import acceptance_record as ar
    from structstudio.provenance import build_id
    xml = tmp_path / "run.xml"
    xml.write_text(
        '<testsuites><testsuite>'
        '<testcase classname="tests.unit.test_a" name="t1" time="0.5"/>'
        '<testcase classname="tests.unit.test_a" name="t2" time="0.5"><failure message="boom">x</failure></testcase>'
        '<testcase classname="tests.unit.test_b" name="t3" time="1"><skipped type="pytest.skip" message="needs a display"/></testcase>'
        '<testcase classname="tests.verification.test_csi_examples" name="t4" time="58"/>'
        '<testcase classname="tests.verification.test_csi_examples" name="t5" time="0"><skipped message="no file"/></testcase>'
        '<testcase classname="tests.xcheck.test_opensees_xcheck" name="t6" time="0"/>'
        '</testsuite></testsuites>', encoding="utf-8")
    j = ar.read_junit(str(xml))
    assert dict(j["total"]) == {"passed": 3, "failed": 1, "skipped": 2}
    assert dict(j["folders"]["tests/unit"]) == {"passed": 1, "failed": 1, "skipped": 1}
    assert dict(j["files"]["tests/verification/test_csi_examples.py"]) == {"passed": 1, "skipped": 1}
    assert j["failed"] == ["tests.unit.test_a::t2"] and dict(j["skips"]) == {"needs a display": 1, "no file": 1}
    text = ar.record(str(xml))
    for part in (f"build `{build_id()['build']}`", "3 passed, 1 failed, 2 skipped (6 in all, 1.0 min of test time)",
                 "| `tests/unit` | 1 | 1 | 1 |", "| `tests/xcheck` | 1 | 0 | 0 |",
                 "- `tests.unit.test_a::t2`", "- 1 x needs a display",
                 "| `tests/verification/test_csi_examples.py` | Acceptance tests against",
                 "Experimental parts (1):", "Nothing failed on this machine"):
        assert part in text, part
    assert text.count("**Pending**") == 3 and "not a certificate" in text
    low = text.lower()
    assert "certified" not in low and "fit for design" not in low and "approved" not in low
    assert "**Pending**" in ar.record("")  # (no run given: said, not passed over)


# ------------------------------------------------------------------ P-F
def _tip(P=10.0, L=3.0):
    from structstudio.model import Material
    m = Model("tip", units="kN-m")
    m.materials["S"] = Material("S", E=2.0e8, nu=0.3)
    m.frame_sections["F"] = FrameSection("F", material="S", A=0.01, I33=2e-4, I22=2e-4, J=1e-4)
    m.add_point(0, 0, 0, name="A").restraints = FIXED
    m.add_point(L, 0, 0, name="B")
    m.add_point(0, 2, 0, name="C").restraints = FIXED
    m.add_point(L / 2, 2, 0, name="D")
    m.add_frame("A", "B", "F", name="Long")
    m.add_frame("C", "D", "F", name="Short")
    m.add_load_pattern("P")
    m.add_point_load("B", "P", (0.0, 0.0, -P))
    m.add_point_load("D", "P", (0.0, 0.0, -P))
    m.add_linear_static_case("P", {"P": 1.0})
    return m


def test_pf_the_largest_value_of_a_frame_diagram_is_traced_to_its_member_place_and_item():
    """Two cantilevers with 10 kN at the tip, 3 m and 1.5 m long: M3 is largest at the fixed
    end of the long one, 10 x 3 = 30 kN-m (statics); V2 is 10 kN.  In an envelope of the
    case x 1 and x -2 the largest is 60 kN-m and comes from the second item (scale -2)."""
    from structstudio.app import scene
    m = _tip()
    m.add_linear_static_case("Q", {"P": -2.0})
    m.add_combination("Env", {"P": 1.0, "Q": 1.0}, type="Envelope")
    r = analyze(m)
    t = r.frame_trace("P", "M3")
    assert t["frame"] == "Long" and t["station"] == pytest.approx(0.0) and abs(t["value"]) == pytest.approx(30.0, abs=1e-9)
    assert t["kind"] == "load case" and t["chain"] == ["P"] and t["quantity"] == "moment" and not t["two"]
    assert abs(r.frame_trace("P", "V2")["value"]) == pytest.approx(10.0, abs=1e-9)
    only = r.frame_trace("P", "M3", ["Short"])  # (of the members asked for)
    assert only["frame"] == "Short" and abs(only["value"]) == pytest.approx(15.0, abs=1e-9)
    e = r.frame_trace("Env", "M3")
    assert abs(e["value"]) == pytest.approx(60.0, abs=1e-9) and e["chain"] == ["Env", "Q"] and e["two"]
    assert e["kind"].startswith("envelope") and e["value"] == pytest.approx(-2.0 * t["value"], abs=1e-9)  # (its sign kept)
    lines = scene.value_trace_lines(m, e)
    assert lines[0] == f"M3 {e['value']:+.4g} kN-m at Long at 0 m from Start" and lines[1] == "Env > Q"
    assert lines[0][3] in "+-"  # (the sign is in the figures)
    mm = m.convert_units("N-mm")
    t2 = analyze(mm).frame_trace("P", "M3")
    assert abs(t2["value"]) == pytest.approx(30.0e6, rel=1e-9) and t2["frame"] == "Long"  # (N-mm: the same moment)


@pytest.mark.parametrize("every", [1, 20])
def test_pf_the_largest_value_of_a_shell_contour_is_the_one_of_the_table(every):
    """The time history of R02 (peak M11 14.891959 kN-m/m, the reviewer's number): the place
    the contour is largest at carries that value - the same as the largest of the Shell
    forces table - and says it is the largest over every step, 40 of them, whatever is saved."""
    from structstudio.app import scene
    m = Model.from_json(str(DATA / "outputs" / f"history-every-{every}.ssj.json"))
    r = analyze(m)
    t = r.shell_trace("TH", "M11", average=False)
    assert abs(t["value"]) == pytest.approx(14.891959, abs=1e-6) and t["two"]
    tab = r.shell_forces_table("TH")
    cols = [c for c in tab.columns() if c.startswith("M11")]
    peak = max(abs(tab.value(k, c)) for k in range(len(tab)) for c in cols)
    assert abs(t["value"]) == pytest.approx(peak, rel=1e-12)
    assert t["area"] in m.areas and t["kind"] == "time history: the largest over time"
    assert t["steps"]["extremes"] in ("all", 41, 40) and t["quantity"] == "moment"
    lines = scene.value_trace_lines(m, t)
    assert lines[0].startswith(f"M11 {t['value']:+.4g} kN-m/m at {t['area']}, mesh node at (")
    assert "of its maximum and minimum, the one of larger size" in lines
    m.add_combination("E", {"TH": 1.5}, type="Envelope") if "E" not in m.load_combinations else None
    e = r.in_units(m).shell_trace("E", "M11", average=False)
    assert abs(e["value"]) == pytest.approx(1.5 * 14.891959, abs=2e-6) and e["chain"] == ["E", "TH"] and e["scale"] == 1.5


def test_pf_a_case_that_keeps_no_shell_results_says_so_not_zero():
    r = analyze(_tip())
    with pytest.raises(ModelError) as exc:
        r.shell_trace("P", "M11")
    assert exc.value.code == "NOT_AVAILABLE"


# ------------------------------------------------------------------ P-I
def test_pi_the_joint_for_the_3d_picture_and_room_in_a_frame_that_is_not_special():
    """Codex's 8-below-4-above columns (CD02): 4 bars in line and 4 alone below, each at
    the floor level; in metres whatever the units.  A frame that is not special: the room is
    the clear height above, said as the storey itself - no clause is named for it."""
    from structstudio.app.rebar_3d import column_joint, joint_marks
    from structstudio.model.column_rebar import splice_detail_lines, splice_details
    sys.path.insert(0, str(Path(__file__).parent))
    from test_fix60_round5 import _no14_columns, two_storey
    m = _no14_columns(3, 2)
    j = column_joint(m, "C0", "U0")
    d = joint_marks(m, "C0", "U0")
    assert len(d["in_line"]) == len(j["pairs"]) and len(d["lower_alone"]) == len(j["lower_only"]) > 0
    assert len(d["in_line"]) + len(d["lower_alone"]) == len(j["lower"])
    top = max(m.points[m.frames["C0"].point_i].z, m.points[m.frames["C0"].point_j].z)
    assert np.allclose(np.vstack([d["in_line"], d["lower_alone"]])[:, 2], top)  # (at the floor)
    assert d["text"] == (f"Joint C0 / U0: {len(j['pairs'])} bars in line; alone below {len(j['lower_only'])}, "
                         f"above {len(j['upper_only'])} (red)")
    mm = m.convert_units("N-mm")
    assert np.allclose(joint_marks(mm, "C0", "U0")["in_line"], d["in_line"] * 1000.0)  # (the model's own units)
    assert joint_marks(m, "C0", "nothing") is None
    s = two_storey()
    special = splice_details(s, "C0", "U0")
    assert special["room"] == pytest.approx(1.2) and "18.7.4.4" in special["room_rule"]
    from structstudio.model import seismic
    with patch.object(seismic, "frame_kind", lambda _m: "ordinary"):
        d2 = splice_details(s, "C0", "U0")
    assert d2["room"] == pytest.approx(2.4) and "no code limit" in d2["room_rule"] and "18.7" not in d2["room_rule"]
    assert any(line.startswith("room 2400 mm: the clear height above") for line in splice_detail_lines(d2))


def test_dy06_peak_change_requires_user_confirmation(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from structstudio.app.record_dialog import RecordDialog
    path = tmp_path / "spike.txt"
    path.write_text("0 0\n.01 0\n.025 1\n.04 0\n.05 0\n")
    doc = _doc()
    dlg = RecordDialog(doc)
    dlg.set_file(str(path))
    assert dlg.view["change"] == pytest.approx(-1 / 3)
    prompts = []
    answers = iter([QMessageBox.No, QMessageBox.Yes])

    def ask(parent, title, body, options, default):
        assert default == QMessageBox.No
        prompts.append(body)
        return next(answers)

    monkeypatch.setattr(QMessageBox, "question", ask)
    dlg._add()
    assert not doc.model.functions
    dlg._add()
    assert "spike" in doc.model.functions
    assert len(prompts) == 2 and all("-33.33 %" in s and "0.05 s" in s for s in prompts)
    dlg.close()
