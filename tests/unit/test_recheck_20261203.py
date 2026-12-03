"""Recheck of 2026-12-03 (version 29e92d9): the cases still wrong after the whole-program round.

* CIV-02 a "shells" panel over 1 m2 of a 16 m2 membrane floor: 800 kN to the beams (the whole
  floor), Applied 50 / Carried 800;
* CIV-01 a pressure varying with height on a membrane ramp: its mean over the floor;
  a triangular panel: Applied 217.3 (a 40 x 40 sample) for 213.3 carried, a false 1.8 % warning;
* RC-ST-01 a P-Delta case with a slack (capped) brace passed its axial stiffness on through
  stiffness_from: the increment 59 % and the period 36 % too low;
* RC-ST-02 a capped member with a temperature load: 678 kN (6 + EA alpha dT) for a 6 kN cap;
* survey coordinates: a model in m at Y = 1 432 110 m saved in N-mm (1.43e9 mm) could not be
  opened again (the 1e9 limit was a plain number);
* UI-01 "1 5" / "1'5" read as 15; OK on an untouched factor form rounded 1.23456789012345 and
  asked to unlock; DF02 deleting the clashing combination turned a case reference into a
  combination one; UI-04 an open problems list of the same project kept locating and saving
  fixed problems; UI-05 the mode box took the largest number of modes of all cases."""
import json
import math
import os
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.engine.kernel import SciPyKernel
from structstudio.model import FIXED, FrameSection, ShellSection
from structstudio.model.base import ModelError
from structstudio.model.objects import FrameLoad, PanelLoad, PanelLoadCase

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


def base(r, case):
    U = r.U
    f = np.array([U.factor("force")] * 3 + [U.factor("moment")] * 3) / 1000.0
    env = r.base_reaction_envelope(case)
    return np.asarray(env.max) * f


# --------------------------------------------------------------------------- CIV-01 / CIV-02
def membrane_floor(model_type="Membrane", ramp=False, n=2):
    m = Model("M", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=0)
    m.add_frame_section(FrameSection("B", "C", A=.1, I22=5.2e-4, I33=1.33e-3, J=1.27e-3, As2=.083, As3=.083))
    m.add_shell_section(ShellSection("A", "C", thickness=.2, model_type=model_type))
    xyz = [(0, 0, 0), (4, 0, 0), (4, 4, 4), (0, 4, 4)] if ramp else [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)]
    pts = [m.add_point(*p, restraints=FIXED) for p in xyz]
    for i in range(4):
        m.add_frame(pts[i], pts[(i + 1) % 4], "B", auto_end_offsets=False)
    a = m.add_area(xyz, "A", name="A", type="Ramp" if ramp else "Floor")
    a.mesh_divisions = (n, n)
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    return m


def no_panel_warning(r):
    return not [w for w in r.am.warnings if "of the load is not applied" in w]


def saved_and_opened(m, tmp_path, tag):
    m.to_json(str(tmp_path / f"{tag}.ssj.json"))
    return Model.from_json(str(tmp_path / f"{tag}.ssj.json"))


# Criterion (agreed with the reviewer, 2026-12-04): a membrane floor gives its loads to the
# nearest beams by tributary area, so its base moments follow the beams that carry the load.
# A membrane is checked by the force (each axis), Applied = Carried and no false warning;
# the moments at the real place of the load are checked on ShellThick.
@core
@pytest.mark.parametrize("model_type", ["Membrane", "ShellThick"])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_civ02_a_patch_on_a_membrane_floor_carries_its_own_load(model_type, n, tmp_path):
    m = membrane_floor(model_type, n=n)
    m.panel_loads["PL1"] = PanelLoad("PL1", [(0, 1, 0), (.5, 1, 0), (.5, 3, 0), (0, 3, 0)], "shells", None,
                                     [PanelLoadCase("P", 50.0)])
    for mm in (m, saved_and_opened(m, tmp_path, "p")):  # live and after Save / Open
        r = analyze(mm, cases=["P"], kernel=SciPyKernel())
        R = base(r, "P")
        assert R[:3] == pytest.approx([0.0, 0.0, 50.0], abs=1e-6)  # (membrane: Rz was 800)
        assert r.am.panel_report["PL1"]["P"] == pytest.approx((50.0, 50.0))  # (was 50 / 800)
        assert no_panel_warning(r)  # (was -1500 %)
        if model_type == "ShellThick":  # the moments at the place of the load
            assert (R[3], R[4]) == pytest.approx((100.0, -12.5))


@core
def test_civ01_a_pressure_varying_with_height_on_a_membrane_ramp(tmp_path):
    """Ramp y = z, 4 x 4 m (5.657 m along), 40 -> 0 kPa normal to it: 452.5 kN, Rx 0,
    Ry +320, Rz -320 for both models; the moment Mx -853.3 kN m checked on ShellThick.  The
    membrane gives the pressure to its nearest beams: Mx -784.443 is kept fixed as a
    regression value of that distribution (not as the exact moment)."""
    for mt in ("Membrane", "ShellThick"):
        m = membrane_floor(mt, ramp=True, n=1 if mt == "Membrane" else 4)
        m.add_area_panel("A", [PanelLoadCase("P", 20.0, "Normal", True, 40.0, 0.0)])
        for mm in (m, saved_and_opened(m, tmp_path, mt)):
            r = analyze(mm, cases=["P"], kernel=SciPyKernel())
            R = base(r, "P")
            assert R[:3] == pytest.approx([0.0, 320.0, -320.0], abs=1e-6)
            rep = next(iter(r.am.panel_report.values()))["P"]
            assert rep == pytest.approx((160 * math.sqrt(8), 160 * math.sqrt(8)))
            assert no_panel_warning(r)
            if mt == "ShellThick":  # the moment at the real place of the load (criterion)
                assert R[3] == pytest.approx(-853.333, abs=1e-3)
            else:  # not a correctness criterion: locks the tributary distribution itself, so a
                # change of it (or the old mean-pressure bug, -1280) shows up here.  -785.360 with 11
                # line-load stations per beam and a 64 x 64 grid; -784.443 with 41 / 128 (2026-12-04)
                assert R[3] == pytest.approx(-784.443, abs=1e-3)


@core
@pytest.mark.parametrize("model_type", ["Membrane", "ShellThick"])
def test_civ02_a_panel_half_off_the_floor_still_warns(model_type, tmp_path):
    """Control: 80 kN of which only the half over the floor is carried -> 40 kN and a 50 % warning."""
    m = membrane_floor(model_type)
    m.panel_loads["PL1"] = PanelLoad("PL1", [(2, 0, 0), (6, 0, 0), (6, 2, 0), (2, 2, 0)], "shells", None,
                                     [PanelLoadCase("P", 10.0)])
    for mm in (m, saved_and_opened(m, tmp_path, "h")):
        r = analyze(mm, cases=["P"], kernel=SciPyKernel())
        assert r.am.panel_report["PL1"]["P"] == pytest.approx((80.0, 40.0))
        assert base(r, "P")[2] == pytest.approx(40.0)
        w = [w for w in r.am.warnings if "of the load is not applied" in w]
        assert len(w) == 1 and "50.0%" in w[0]


@core
def test_civ01_applied_of_a_varying_panel_is_integrated_as_the_carried_part():
    m = Model("T", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=0)
    m.add_shell_section(ShellSection("W", "C", thickness=.2))
    a = m.add_area([(0, 0, 0), (4, 0, 0), (4, 0, 4), (0, 0, 4)], "W", name="W", type="Wall")
    a.mesh_divisions = (4, 4)
    for p in m.points.values():
        if p.z == 0:
            p.restraints = FIXED
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    m.panel_loads["PL1"] = PanelLoad("PL1", [(0, 0, 0), (4, 0, 0), (0, 0, 4)], "shells", None,
                                     [PanelLoadCase("P", 20.0, "Normal", True, 40.0, 0.0)])
    r = analyze(m, cases=["P"], kernel=SciPyKernel())
    assert r.am.panel_report["PL1"]["P"] == pytest.approx((640 / 3, 640 / 3), rel=1e-9)  # (applied was 217.3)
    R = base(r, "P")
    assert (abs(R[1]), abs(R[3]), abs(R[5])) == pytest.approx((640 / 3, 640 / 3, 320.0), rel=1e-6)


# --------------------------------------------------------------------------- RC-ST-01
E, A, I = 200e6, .028, .00018


def steel():
    m = Model("S", "kN m")
    m.add_material("S", E=E, nu=.3, weight_density=0, type="Steel", alpha=1.2e-5)
    m.add_frame_section(FrameSection("Eq", "S", A=A, I22=I, I33=I, J=.00028, As2=0, As3=0))
    return m


def scaffold(load, single=False, caps=True, step=0.02):
    m = steel()
    bl, br = m.add_point(0, 0, 0, restraints=FIXED), m.add_point(4, 0, 0, restraints=FIXED)
    tl = m.add_point(0, 0, 3, restraints=(0, 1, 0, 1, 1, 1), mass=(1.3, 0, 0))
    tr = m.add_point(4, 0, 3, restraints=(0, 1, 0, 1, 1, 1))
    rel = (0, 0, 0, 0, 1, 1)
    slack = "B" if load > 0 else "A"
    for i, j, n in ((bl, tl, "PostL"), (br, tr, "PostR"), (tl, tr, "Ledger"), (bl, tr, "A"), (br, tl, "B")):
        if single and n == slack:
            continue
        f = m.add_frame(i, j, "Eq", name=n, auto_end_offsets=False, releases_i=rel, releases_j=rel)
        f.mesh_at_intersections = False
        if n in ("A", "B") and caps:
            f.compression_limit = 0.0
    m.add_load_pattern("Hold", "Other")
    m.add_point_load(tl, "Hold", force=(load, 0, 0))
    m.add_pdelta_case("PD", {"Hold": 1})
    m.add_load_pattern("Inc", "Other")
    m.add_point_load(tl, "Inc", force=(step, 0, 0))
    m.add_linear_static_case("dU", {"Inc": 1}, stiffness_from="PD")
    m.add_modal_case("Modes", max_modes=1, stiffness_from="PD")
    return m, tl.name


def _state(m, node):
    r = analyze(m, cases=["PD", "dU", "Modes"], kernel=SciPyKernel())
    return r, r.joint_displacement(node, "PD")[0], r.joint_displacement(node, "dU")[0], \
        r.modal_periods("Modes")[0]["Period"]


@core
@pytest.mark.parametrize("load", [20.0, -20.0])
def test_rc_st01_a_slack_brace_stays_slack_in_the_cases_after(load):
    m, node = scaffold(load)
    r, u0, du, T = _state(m, node)
    m1, _ = scaffold(load + 0.02)  # the increment by running the P-Delta case again
    u1 = analyze(m1, cases=["PD"], kernel=SciPyKernel()).joint_displacement(node, "PD")[0]
    ms, _ = scaffold(load, single=True)  # the slack brace taken out
    _, _, du_s, T_s = _state(ms, node)
    assert du == pytest.approx(u1 - u0, rel=1e-4)  # (was 0.41 / 0.59 of it)
    assert du == pytest.approx(du_s, rel=1e-9) and T == pytest.approx(T_s, rel=1e-9)  # (T was 0.64 / 0.77)
    slack = "B" if load > 0 else "A"
    assert abs(r.frame_forces_at(slack, "dU", [2.5]).forces[0, 0]) < 1e-12  # no force increment


@core
def test_rc_st01_braces_all_in_tension_keep_their_stiffness():
    """No member capped: the stiffness passed on is the P-Delta one (nothing taken twice)."""
    m, node = scaffold(20.0, caps=False)
    _, u0, du, _ = _state(m, node)
    m1, _ = scaffold(20.02, caps=False)
    u1 = analyze(m1, cases=["PD"], kernel=SciPyKernel()).joint_displacement(node, "PD")[0]
    assert du == pytest.approx(u1 - u0, rel=1e-4)


# --------------------------------------------------------------------------- RC-ST-02
def rods(temp, cap, locked, path):
    m = steel()
    L = 2.0
    a = m.add_point(0, 0, 0, restraints=FIXED)
    b = m.add_point(L, 0, 0, restraints=FIXED if locked else (0, 1, 1, 1, 1, 1))
    c = m.add_point(2 * L, 0, 0, restraints=(0, 1, 1, 1, 1, 1) if locked else FIXED)
    h = m.add_frame(a, b, "Eq", name="Heated", auto_end_offsets=False)
    m.add_frame(b, c, "Eq", name="Tie", auto_end_offsets=False)
    if cap is not None:
        if temp > 0:
            h.compression_limit = cap
        else:
            h.tension_limit = cap
    m.add_load_pattern("T", "Temperature")
    h.loads.append(FrameLoad("T", "temperature", "1", "Temperature", 0, 1, False, temp, temp))
    if path == "Legacy":
        m.add_linear_static_case("X", {"T": 1}, nonlinear=True)
    elif path == "PD":
        m.add_pdelta_case("X", {"T": 1})
    else:
        m.add_nonlinear_static_case("X", {"T": 1}, geometric_nonlinearity="None", n_steps=8)
    return m, (a, b) if locked else (a, c), b


def _kernels():
    out = [SciPyKernel]
    try:
        from structstudio.engine.kernel_pardiso import PardisoKernel
        PardisoKernel()
        out.append(PardisoKernel)
    except Exception:
        pass
    return out


@core
@pytest.mark.parametrize("kernel", _kernels(), ids=lambda k: k.__name__)
@pytest.mark.parametrize("path", ["Legacy", "PD", "NL"])
@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("temp", [10.0, -10.0])
@pytest.mark.parametrize("cap", [None, 0.0, 6.0])
def test_rc_st02_a_capped_member_with_a_temperature_load(kernel, path, locked, temp, cap):
    alpha = 1.2e-5
    m, sup, mid = rods(temp, cap, locked, path)
    N = -E * A * alpha * temp / (1 if locked else 2)  # 672 kN locked
    if cap is not None:
        N = max(-cap, min(cap, N))
    u = 0.0 if locked else -N * 2.0 / (E * A)
    r = analyze(m, cases=["X"], kernel=kernel())
    got = [float(r.frame_forces_at(f, "X", [1.0]).forces[0, 0]) for f in ("Heated", "Tie")]
    assert got[0] == pytest.approx(N, abs=1e-6)  # (Legacy / PD: -678 for a 6 kN cap)
    if not locked:
        assert got[1] == pytest.approx(N, abs=1e-6)
        assert r.joint_displacement(mid.name, "X")[0] == pytest.approx(u, abs=1e-12)
    rx = [float(r.joint_reaction(p.name, "X")[0]) for p in sup]
    assert rx[0] == pytest.approx(-N, abs=1e-6)  # the wall takes the member's force, no more
    assert sum(rx) == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- survey coordinates
def _survey(tmp_path):
    m = Model("Survey", "kN m")
    m.add_material("C", E=25e6, nu=.2, weight_density=0)
    m.add_shell_section(ShellSection("S", "C", thickness=.2))
    x0, y0 = 512345.6789, 1432109.8765
    a = m.add_area([(x0, y0, 0), (x0 + 4, y0, 0), (x0 + 4, y0 + 4, 0), (x0, y0 + 4, 0)], "S", name="A")
    a.mesh_divisions = (2, 2)
    for p in m.points.values():
        p.restraints = FIXED
    m.add_load_pattern("P", "Other")
    m.add_area_load("A", "P", 5.0)
    m.add_linear_static_case("P")
    path = tmp_path / "survey-m.ssj.json"
    m.to_json(str(path))
    return path, y0


@core
@pytest.mark.parametrize("units", ["N mm", "kN mm", "kip ft", "lb in", "kN m"])
@pytest.mark.parametrize("save_as", [False, True])
def test_survey_coordinates_save_and_open_in_any_units(tmp_path, units, save_as):
    from structstudio.app.document import Document
    src, y0 = _survey(tmp_path)
    work = tmp_path / "copy.ssj.json"
    shutil.copy(src, work)  # (a copy: the file saved over)
    doc = Document()
    doc.open(str(work))
    doc.change_units(units)
    out = tmp_path / "as.ssj.json" if save_as else work
    doc.save(str(out) if save_as else None)
    m2 = Model.from_json(str(out))  # (in mm: was refused, 1.43e9 > 1e9)
    assert min(p.y for p in m2.points.values()) * m2.units.factor("length") == pytest.approx(y0, abs=1e-6)
    r = analyze(m2, cases=["P"], kernel=SciPyKernel())
    assert base(r, "P")[2] == pytest.approx(80.0)


@core
def test_a_model_that_could_not_be_opened_again_is_not_written(tmp_path):
    from structstudio.app.document import Document
    src, _ = _survey(tmp_path)
    doc = Document()
    doc.open(str(src))
    before = src.read_bytes()
    doc.model.points[next(iter(doc.model.points))].y = 2e9  # 2 million km
    with pytest.raises(ModelError, match="Not saved"):
        doc.save()
    assert src.read_bytes() == before


# --------------------------------------------------------------------------- UI-01 numbers
@core
@pytest.mark.parametrize("text, ok", [("1 5", None), ("1'5", None), ("1 000 5", None), ("1 0000", None),
                                      ("1,5", 1.5), ("1.5", 1.5), ("1 000", 1000.0), ("1'000'000.25", 1000000.25)])
def test_ui01_digits_grouped_wrongly_are_refused(text, ok):
    from structstudio.app import numbers as N
    for mode in ("point", "comma"):
        N.set_mode(mode)
        try:
            if ok is None:
                with pytest.raises(ValueError, match="grouped"):
                    N.parse_number(text)
            else:
                assert N.parse_number(text) == ok
        finally:
            N.set_mode("auto")


# --------------------------------------------------------------------------- the forms (GUI)
@core
def test_gui_in_subprocess():
    pytest.importorskip("PySide6.QtWidgets")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), \
        "\n".join(lines[-60:])


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _close_forms():
    yield
    try:
        from PySide6 import QtWidgets
    except ImportError:
        return
    qa = QtWidgets.QApplication.instance()
    if qa is None:
        return
    for w in qa.topLevelWidgets():
        if isinstance(w, QtWidgets.QDialog):
            w.close()
            w.deleteLater()
    qa.processEvents()


def cantilever():
    m = Model("C", "kN m")
    m.add_material("S", E=200e6, nu=.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection("Eq", "S", A=.01, I22=1e-4, I33=1e-4, J=1e-4, As2=0, As3=0))
    a, b = m.add_point(0, 0, 0, restraints=FIXED), m.add_point(3, 0, 0)
    m.add_frame(a, b, "Eq", name="B1")
    for p, f in (("D", 50.0), ("Live", 100.0)):
        m.add_load_pattern(p, "Other")
        m.add_point_load(b.name, p, force=(0, 0, -f))
        m.add_linear_static_case(p, {p: 1})
    return m


@gui
@pytest.mark.parametrize("attr", ["load_cases", "load_combinations"])
def test_ui01_ui02_ok_on_an_untouched_form_changes_nothing(app, attr):
    from PySide6 import QtWidgets
    from structstudio.app.dialogs import DefineDialog, combo_factory, static_case_factory
    from structstudio.app.document import Document
    m = cantilever()
    m.load_cases["D"].loads = {"D": 1.23456789012345}
    m.add_combination("C1", {"D": 1.23456789012345, "Live": 1.6})
    doc = Document(m)
    doc.set_results(analyze(m, kernel=SciPyKernel()))
    assert doc.locked
    before = doc.model.to_json()
    dlg = DefineDialog(doc, attr, attr, combo_factory if attr == "load_combinations" else static_case_factory)
    for i in range(dlg.list.count()):  # every definition looked at
        dlg.list.setCurrentRow(i)
    asked = []
    with patch.object(QtWidgets.QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.No), \
            patch.object(QtWidgets.QMessageBox, "warning", lambda *a, **k: asked.append(a[2])):
        dlg.accept()
    assert not asked and doc.locked and doc.results is not None  # (asked to unlock, results cleared)
    assert doc.model.to_json() == before
    assert doc.model.load_cases["D"].loads["D"] == 1.23456789012345  # (was 1.23456789)


@gui
def test_df02_deleting_the_clashing_combination_keeps_the_case_references(app, tmp_path):
    from structstudio.app.dialogs import DefineDialog, combo_factory
    from structstudio.app.document import Document
    from PySide6 import QtCore, QtWidgets
    m = cantilever()
    m.add_combination("1.2D+1.6L", {"D": 1.2, "Live": 1.6})
    m.add_combination("Combo0", {"D": 1.0})
    d = m.to_dict()
    d["load_combinations"]["Live"] = {"_type": "LoadCombination", "name": "Live", "type": "LinearAdd",
                                      "items": [{"_type": "ComboItem", "name": "D", "scale": 1.0}]}  # an old file
    path = tmp_path / "legacy.ssj.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    doc = Document()
    doc.open(str(path))
    assert [i.is_combo for i in doc.model.load_combinations["1.2D+1.6L"].items] == [False, False]
    dlg = DefineDialog(doc, "load_combinations", "load_combinations", combo_factory)

    def pick(n):
        dlg.list.setCurrentItem(dlg.list.findItems(n, QtCore.Qt.MatchExactly)[0])
    pick("1.2D+1.6L")
    pick("Live")  # look at the clash, then delete it
    dlg.delete()
    msgs = []
    with patch.object(QtWidgets.QMessageBox, "warning", lambda *a, **k: msgs.append(a[2])):
        dlg.accept()  # (was refused: "unknown combination 'Live'")
    assert not msgs
    c = doc.model.load_combinations["1.2D+1.6L"]
    assert [(i.name, i.is_combo) for i in c.items] == [("D", False), ("Live", False)]
    assert "Live" not in doc.model.load_combinations
    p = tmp_path / "repaired.ssj.json"
    doc.model.to_json(str(p))
    r = analyze(Model.from_json(str(p)), kernel=SciPyKernel())
    assert base(r, "Live")[2] == pytest.approx(100.0) and base(r, "1.2D+1.6L")[2] == pytest.approx(220.0)
    # (Live 100 kN, D 50 kN: 1.2 x 50 + 1.6 x 100 = 220 kN)


@pytest.fixture
def win(app, tmp_path):
    from PySide6 import QtCore
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document(cantilever()), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1300, 850)
    w.show()
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


@gui
def test_ui04_a_problems_list_goes_out_of_date_when_its_project_changes(win, app, tmp_path):
    from PySide6 import QtWidgets
    win.doc.edit(lambda m: setattr(m.frames["B1"], "section", "NOPE"))
    issues = win.validate_model()
    dlg = win._issues_dlg
    assert issues and dlg is not None and not dlg.stale
    win.doc.edit(lambda m: setattr(m.frames["B1"], "section", "Eq"))  # fixed in the same project
    app.processEvents()
    assert dlg.stale and "out of date" in dlg.windowTitle()
    located, asked = [], []
    dlg._locate = lambda *a: located.append(a)
    with patch.object(QtWidgets.QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.Cancel), \
            patch.object(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "x.txt"), "")):
        dlg.table.setCurrentItem(dlg.table.topLevelItem(0))
        dlg._go(dlg.table.currentItem())
        dlg._save()
    assert len(asked) == 2 and not located and not (tmp_path / "x.txt").exists()  # (was: located, exported)
    assert win.validate_model() == [] and win._issues_dlg is None  # checked again: clean, the list closed


@gui
def test_ui05_the_mode_box_follows_the_modal_case(win, app):
    from structstudio.app import menu_commands
    m = win.doc.model
    for p in m.points.values():
        if not any(p.restraints):
            p.mass = (1.0, 1.0, 1.0)
    m.add_modal_case("One", max_modes=1)
    m.add_modal_case("Many", max_modes=5)
    res = analyze(m, kernel=SciPyKernel())
    win.doc.set_results(res)
    app.processEvents()
    n_many = res.cases["Many"].modal.n_modes
    assert n_many >= 2 and res.cases["One"].modal.n_modes == 1
    seen = {}

    def fake_exec(d):
        d.case_box.setCurrentText("Many")
        seen["Many"] = d.mode_spin.maximum()
        d.mode_spin.setValue(n_many)
        d.case_box.setCurrentText("One")
        seen["One"] = d.mode_spin.maximum()
        seen["value"] = d.mode_spin.value()
        return 1
    with patch.object(menu_commands.QtWidgets.QDialog, "exec", fake_exec):
        win.display_mode_shape()
    assert seen == {"Many": n_many, "One": 1, "value": 1}  # (was 1 - the largest for every case)
    assert win.case_box.currentText() == "One" and win.mode_box.value() == 1
