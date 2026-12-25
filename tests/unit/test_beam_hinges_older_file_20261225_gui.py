"""(25 Dec 2026, Codex V-3) Files with hinges of concrete beams saved by the program's own code of before the gravity shear was in V
(build 97d2b5858cf7, schema 2.23: tests/data/hinges_old, beside what that code answered) - not a new file with an older number put in:
said to need the analysis again, nothing of the user's changed, today's values once analysed, and quiet once saved."""
import json
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from structstudio import analyze  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.mesh.mesher import build_analysis_model  # noqa: E402
from structstudio.model import Model  # noqa: E402

OLD = os.path.join(os.path.dirname(HERE), "data", "hinges_old")
CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")
KINDS = ("table", "typed")


def _path(kind):
    return os.path.join(OLD, f"beam-hinge-schema-2.23-{kind}.ssj.json")


def _then():
    with open(os.path.join(OLD, "answers-2.23.json"), encoding="utf-8") as f:
        return json.load(f)


def _now(m):
    am = build_analysis_model(m)
    return {e: HL.member_curve(m, am, "B0", m.hinge_properties["H"], "M3", e) for e in "IJ"}


@core
def test_gui_in_subprocess():
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


@core
def test_the_files_are_of_that_version():
    a = _then()
    assert (a["schema"], a["build"]) == ("2.23", "0.1.0 build 97d2b5858cf7")
    for k in KINDS:
        with open(_path(k), encoding="utf-8") as f:
            assert json.load(f)["schema_version"] == "2.23"
    # what was wrong then: V without the gravity shear, end J by the bars of end I
    assert a["table"]["I"]["V"] == a["table"]["J"]["V"] and a["table"]["I"]["V"] < 80e3


@core
def test_today_s_values_by_hand():
    """95 kN/m and the beam's weight over the clear 5.6 m: 24 x 0.3 x 0.6 x 5.6 + 95 x 5.6 = 556.192 kN at the two ends together, and
    (Mn+ + Mn-) / 5.6 on top at each (the larger Mn of the two ends, each way): V over Vn, so Table 10-7 condition ii, a 0.003 - where the earlier version had 0.025."""
    d, a = _now(Model.from_json(_path("table"))), _then()["table"]
    assert d["I"]["used"]["Vg"] + d["J"]["used"]["Vg"] == pytest.approx(556192.0, rel=1e-6)
    sway = (max(d[e]["pos"]["My"] for e in "IJ") + max(d[e]["neg"]["My"] for e in "IJ")) / 5.6
    for e in "IJ":
        got = d[e]
        assert got["used"]["V"] == pytest.approx(got["used"]["Vg"] + sway, rel=1e-9)
        assert got["pos"]["points"][1][0] == pytest.approx(0.003) and a[e]["pos"][1][0] > 0.02
        assert got["used"]["beam_condition"] == "ii"
    assert d["J"]["neg"]["My"] > 1.3 * d["I"]["neg"]["My"]  # (4-DB20 on top at J, 3-DB20 at I)


@core
def test_what_the_user_typed_is_kept():
    m = Model.from_json(_path("typed"))
    p = m.hinge_properties["H"]
    assert p.table["set"] == {"C": 0.011, "io": 0.004} and p.table["inputs"] == {"V": 120.0}
    d, a = _now(m), _then()["typed"]
    for e in "IJ":
        assert d[e]["used"]["V"] == pytest.approx(120e3) and d[e]["pos"]["points"][1][0] == pytest.approx(0.011) == a[e]["pos"][1][0]
        assert d[e]["pos"]["acceptance"][0] == pytest.approx(0.004)


@core
@pytest.mark.parametrize("kind", KINDS)
def test_nothing_is_changed_but_the_version(tmp_path, kind):
    with open(_path(kind), encoding="utf-8") as f:
        was = json.load(f)
    m = Model.from_json(_path(kind))
    f = str(tmp_path / "b.ssj.json")
    m.to_json(f)
    with open(f, encoding="utf-8") as fh:
        now = json.load(fh)
    a, b = Model.from_dict(was).to_dict(), Model.from_dict(now).to_dict()
    assert {k: v for k, v in a.items() if k != "schema_version"} == {k: v for k, v in b.items() if k != "schema_version"}


    def held(x, y, where=""):
        """All the older file holds - what it left out as its defaults too - is in ``y`` as it was."""
        if isinstance(x, dict):
            for k, v in {**was["defaults"].get(x.get("_type"), {}), **x}.items():
                held(v, y[k], f"{where}.{k}")
        elif isinstance(x, list):
            assert len(x) == len(y), where
            for i, (v, z) in enumerate(zip(x, y)):
                held(v, z, f"{where}[{i}]")
        else:
            assert x == y, (where, x, y)
    for table in ("points", "frames", "hinge_properties", "materials", "frame_sections", "load_cases", "load_patterns"):
        held(was[table], b[table], table)


@gui
@pytest.mark.parametrize("kind", KINDS)
def test_opened_said_analysed_saved_opened(tmp_path, kind):
    from structstudio.app.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    f = shutil.copy(_path(kind), str(tmp_path / "older.ssj.json"))
    before = open(f, "rb").read()
    w = MainWindow(Document(Model()), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.show()
    # results of another model there: none of them is shown for the file opened
    w.doc.set_new(Model.from_json(_path(kind)))
    w._analysis_done(analyze(w.doc.model, ["G"]))
    w.doc.dirty = False
    app.processEvents()
    assert w.doc.results is not None and w._open(f, asked=True) == f
    for _k in range(5):
        app.processEvents()
    told = w._note_box.text()
    assert w._note_box.isVisible()
    w._note_box.close()
    w._note_box = None
    assert "gravity shear" in told and "end J" in told and "run the analysis again" in told and ": H" in told
    assert w.doc.results is None and w.case_box.count() == 0 and not w.doc.locked and not w.doc.dirty
    assert open(f, "rb").read() == before
    # analysed again: today's values, as the hinge list tells them
    r = analyze(w.doc.model, ["G", "PU"])
    w._analysis_done(r)
    from structstudio.engine.nonlinear.hinge_place import generated
    from structstudio.engine.solvers import Engine
    am = build_analysis_model(w.doc.model)
    rows = generated(w.doc.model, am, Engine(w.doc.model, am).asm)
    want = {"table": 0.003, "typed": 0.011}[kind]
    assert [x["used"]["points"][1][0] for x in rows] == pytest.approx([want, want])
    # saved under another name and opened: no word of the earlier version any more
    g = str(tmp_path / "now.ssj.json")
    w.doc.save(g)
    assert w._open(g, asked=True) == g and open(f, "rb").read() == before
    for _k in range(5):
        app.processEvents()
    assert w._note_box is None
    assert _now(w.doc.model)["J"]["pos"]["points"][1][0] == pytest.approx(want)
    w.doc.dirty = False
    w.close()
    w.deleteLater()
    app.processEvents()
