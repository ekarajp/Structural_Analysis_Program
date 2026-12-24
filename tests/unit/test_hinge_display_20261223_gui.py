"""23 Dec 2026 (Codex's retest, P1-02): the hinge colours, the legend and a pushover's step in the model window itself.  Changed
alone - same case, same step - nothing was drawn again: a hinge over CP kept the look of the other scheme, or was not there."""
import os
import re
import shutil
import subprocess
import sys

import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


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
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _results(kind):
    import test_hinge_surfaces_independent_20261223 as S
    import test_time_history_independent_20261223 as T
    from structstudio import analyze
    if kind == "one":  # Codex's capkeep-75-P500: over its strength, still carrying
        return S._push(S.G._brittle(False, 0.75), 0.0, 500.0, target=0.2, n=20)
    m, top = T._frame(2, 2, 0.0)
    m.add_load_pattern("PUSH", "Other", 0.0)
    m.add_point_load(top, "PUSH", force=(1.0, 0.0, 0.0))
    for h in m.hinge_properties.values():
        h.acceptance = (0.004, 0.012, 0.02)
    for name, a in (("PU", 0.06), ("PV", -0.12)):
        m.add_nonlinear_static_case(name, {"PUSH": 1.0}, control="Displacement", monitored_point=top, monitored_dof="UX",
                                    target_displacement=a, n_steps=12, geometric_nonlinearity="None")
    return analyze(m, ["PU", "PV"])


@pytest.fixture(scope="module")
def results():
    kept = {}

    def get(kind):
        if kind not in kept:
            kept[kind] = _results(kind)
        return kept[kind]
    return get


@pytest.fixture
def win(app, tmp_path, results):
    from PySide6 import QtCore
    from structstudio.app import scene
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    was = dict(scene.DISPLAY)
    scene.DISPLAY.update(hinges="performance", nl_step={})
    made = []

    def make(kind):
        r = results(kind)
        w = MainWindow(Document(r.model), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
        made.append(w)  # (its windows finalized whatever fails after this)
        w.resize(1500, 950)
        w.show()
        w.doc.set_results(r)
        w.views.show_windows(2)
        w.views.set_active(next(v for v in w.views.visible_viewports() if v.config.kind == "3d"))
        app.processEvents()
        return w
    yield make
    for w in made:
        w.doc.dirty = False
        w.views.finalize()
        w.close()
        w.deleteLater()
    app.processEvents()
    scene.DISPLAY.clear()
    scene.DISPLAY.update(was)


def _choose(win, monkeypatch, case, scheme, step=0):
    """Display > Deformed Shape, answered."""
    from structstudio.app import hinge_colours as HC
    monkeypatch.setattr(win, "_pick_case", lambda title, extra=(): {"case": case, "hinges": HC.SCHEME_NAMES[scheme], "nl_step": step})
    win.display_deformed()


def _seen(vp):
    """(legend lines, colours of the dots) in the window: what its renderer holds."""
    from structstudio.app import vtk_lite as vtk
    lines, dots = [], []
    held = vp.renderer.GetViewProps()
    for a in vp._overlay_actors:
        assert held.IsItemPresent(a)
        if isinstance(a, vtk.vtkTextActor):
            lines.append(a.GetInput())
        elif isinstance(a, vtk.vtkActor) and a.GetProperty().GetRenderPointsAsSpheres() and a.GetProperty().GetPointSize() == 11:
            dots.append(tuple(round(255 * c) for c in a.GetProperty().GetColor()))
    return lines, dots


def _told(r, case, scheme, step):
    """The same, from the results: {label: number of hinges}."""
    from structstudio.app import hinge_colours as HC
    return HC.counts(scheme, r.hinge_results(case, step))


def _legend(lines):
    out = {}
    for ln in lines[1:]:
        k = re.match(r"(\S.*?)   (\d+)(  \(|$)", ln)
        if k is None:  # (24 Dec 2026, Codex P2-03: words on several hinges at a place, no label of the scheme)
            assert re.fullmatch(r"\d+ yielded hinges at \d+ places?: one dot per place, the most severe", ln), ln
            continue
        out[k[1]] = int(k[2])
    return out


@gui
@pytest.mark.parametrize("first", ["state", "performance"])
def test_the_colours_changed_alone(win, monkeypatch, first):
    """Twenty times there and back at the same case and step, either first."""
    from structstudio.app import hinge_colours as HC
    w = win("one")
    order = [first, "performance" if first == "state" else "state"]
    red = tuple(HC.rgb("performance", ">CP"))
    for i in range(40):
        s = order[i % 2]
        _choose(w, monkeypatch, "PU", s, 20)
        lines, dots = _seen(w.viewport)
        if s == "performance":
            assert dots == [red] and _legend(lines) == {">CP": 1} and lines[0].startswith("Hinge status"), i
        else:  # (state A to B: not drawn, counted)
            assert dots == [] and _legend(lines) == {"A to B": 1} and lines[0].startswith("Hinge state"), i
        assert "step 20 of" in lines[0]


@gui
def test_many_hinges_every_step_and_case(win, results, monkeypatch):
    """Case, step and colours, each changed alone: the dots and the numbers are those of the results."""
    from structstudio.app import hinge_colours as HC
    w, r = win("many"), results("many")
    kinds = set()
    for case in ("PU", "PV"):
        for step in (3, 7, 7, 12, 0):
            for s in ("state", "performance"):
                _choose(w, monkeypatch, case, s, step)
                lines, dots = _seen(w.viewport)
                want = _told(r, case, s, step - 1 if step else -1)
                assert _legend(lines) == want, (case, step, s)
                drawn = {k for k in want if k != "A to B"}
                assert set(dots) <= {tuple(HC.rgb(s, k)) for k in drawn} and bool(dots) == bool(drawn)
                kinds |= drawn
    assert len(kinds) >= 3
    w.act_deformed.setChecked(False)
    w._display_changed()
    assert _seen(w.viewport) == ([], [])
    _choose(w, monkeypatch, "PU", "performance", 0)
    n = _seen(w.viewport)
    w.viewport.renderer.GetActiveCamera().Azimuth(40)
    w.viewport.render()
    assert _seen(w.viewport) == n and n[1]


@gui
def test_nothing_is_drawn_again_for_nothing(win, monkeypatch):
    w = win("one")
    _choose(w, monkeypatch, "PU", "state", 5)
    n = []
    real = w.viewport.update_overlays
    monkeypatch.setattr(w.viewport, "update_overlays", lambda: (n.append(1), real()))
    _choose(w, monkeypatch, "PU", "state", 5)
    assert not n
    _choose(w, monkeypatch, "PU", "performance", 5)
    assert len(n) == 1


@gui
def test_the_step_changed_alone_moves_the_shape_and_what_is_said(win, results, monkeypatch):
    w, r = win("one"), results("one")
    _choose(w, monkeypatch, "PU", "performance", 5)
    a = w.displacement_trace_text()
    _choose(w, monkeypatch, "PU", "performance", 20)
    b = w.displacement_trace_text()
    assert "PU step 5" in a and "PU step 20" in b and a.split()[0] != b.split()[0]
    D = r.cases["PU"].history["displacements"][4]
    assert r.displacement_trace("PU", step=4)["value"] == pytest.approx(((D[:, :3] ** 2).sum(axis=1) ** 0.5).max(), rel=1e-12)
    # with a diagram the forces are the end's: so is the shape
    w.diagram_box.setCurrentText("M3")
    assert "step" not in w.displacement_trace_text().split("|")[2]
    lines, _dots = _seen(w.viewport)
    assert lines[0].endswith("step 20 of 20")


@gui
def test_each_window_keeps_its_own(app, win, monkeypatch):
    """Another window made the active one: its own colours and step, the first's left as they are, also when drawn again."""
    w = win("one")
    a = w.viewport
    _choose(w, monkeypatch, "PU", "state", 5)
    b = next(v for v in w.views.visible_viewports() if v is not a)
    b.config.kind = "3d"
    w.views.set_active(b)
    app.processEvents()
    b = w.viewport
    assert b is not a
    _choose(w, monkeypatch, "PU", "performance", 20)
    a.update_overlays()
    assert _seen(a)[0][0] == "Hinge state (B, C, D, E): number of hinges, step 5 of 20"
    assert _seen(b)[0][0] == "Hinge status (IO, LS, CP): number of hinges, step 20 of 20"


@gui
def test_the_hinge_results_window_drives_the_model(app, win, monkeypatch):
    from structstudio.app import hinge_colours as HC
    w = win("one")
    w.display_hinge_results()
    d = w._hinge_results_window
    app.processEvents()
    for i in range(6):
        s = ("state", "performance")[i % 2]
        d.colours.setCurrentIndex(d.colours.findData(s))
        assert _legend(_seen(w.viewport)[0]) == ({"A to B": 1} if s == "state" else {">CP": 1})
        assert len(_seen(w.viewport)[1]) == i % 2
    rows = d.export_list()
    assert [(x["State"], x["Status"], x["Strength"]) for x in rows] == [("A to B", ">CP", "Exceeded, carries")]
    assert HC.counts("performance", d.doc.results.hinge_results("PU", d.step_index())) == {">CP": 1}
    d.close()
