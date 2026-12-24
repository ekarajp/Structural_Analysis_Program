"""24 Dec 2026 (Codex's Windows retest of build 4b80b2517990, B5): in two windows side by side, about 408 px wide each, the ViewCube
covered the end of the hinge legend and of the line under it.

The words are placed for the window as it is.  Judged by rectangles measured from the letters VTK draws: none over the ViewCube, the
colour scale, the axes or one another, none outside the window, every word kept or told at the pointer."""
import itertools
import os
import shutil
import subprocess
import sys

import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")
SHORT = ["Hinge state (B, C, D, E): number of hinges, step 60 of 60", "B to C   2",
         "2 yielded hinges at 1 place: one dot per place, the most severe"]
LONG = ["Hinge status (IO, LS, CP): number of hinges, step 1200 of 1200"] + [
    f"{k}   {n}" for k, n in ((">CP", 12), ("LS to CP", 34), ("IO to LS", 128), ("B to IO", 1040))] + [
    "A to B   2048  (elastic, not drawn)", "1214 yielded hinges at 610 places: one dot per place, the most severe"]
NOTICE = "PUSH-X-with-a-long-name-of-its-own: stopped early at 66.7 % of what was asked"


@core
def test_gui_in_subprocess():
    pytest.importorskip("PySide6.QtWidgets")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 3840x2160x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


def _over(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]) > 0.5 and min(a[3], b[3]) - max(a[1], b[1]) > 0.5


def _clear(scene, acts, boxes, size, dpi, cube):
    """The checks, from the actors as they stand: (their rectangles, whether some words were cut)."""
    W, H = size
    seen, cut = [], False
    for a in acts:
        if getattr(a, "legend", "") and a.GetVisibility():
            tp, txt = a.GetTextProperty(), a.GetInput()
            w, h = scene._words_size(tp, txt, dpi)
            x, y = a.GetPosition()
            seen.append((x, y - h, x + w, y))
            if txt == "...":
                cut = True
            else:
                assert txt.replace("\n", "").replace(" ", "") == a.words.replace(" ", ""), txt
    assert [tuple(map(round, s)) for s in seen] == [tuple(map(round, b)) for b in boxes]
    for s in seen:
        assert s[0] >= 0 and s[1] >= 0 and s[2] <= W + 0.5 and s[3] <= H + 0.5, (s, size)
        if cube:
            assert not _over(s, (W - cube, H - cube, W, H)), (s, cube, size)
        assert not _over(s, (0, 0, 0.13 * W, 0.18 * H))  # the axes
        for b in acts:
            if b.GetClassName() == "vtkScalarBarActor":
                x, y = b.GetPosition()
                assert not _over(s, (x * W, y * H, (x + b.GetWidth()) * W, (y + b.GetHeight()) * H)), (s, size)
    for a, b in itertools.combinations(seen, 2):
        assert not _over(a, b), (a, b, size)
    return cut


@core
@pytest.mark.parametrize("dpi", (72, 90, 108, 126, 144))
@pytest.mark.parametrize("W,H", ((320, 600), (408, 600), (409, 640), (600, 600), (800, 700), (1366, 650), (1920, 1000), (3840, 2000)))
@pytest.mark.parametrize("words", (SHORT, LONG), ids=("short", "long"))
@pytest.mark.parametrize("with_cube,with_bar", ((True, True), (True, False), (False, True), (False, False)))
def test_the_words_keep_clear(words, W, H, dpi, with_cube, with_bar):
    scene = pytest.importorskip("structstudio.app.scene")
    W, H = round(W * dpi / 72), round(H * dpi / 72)  # (sizes as Windows counts them: more pixels at a larger scale)
    acts = [scene._legend_text(t, (0, 0, 0), 0.01, 0.97, bold=i < 2, size=13 if i < len(words) - 1 else 11) for i, t in enumerate(words)]
    acts.append(scene._legend_text(NOTICE, (0.7, 0.1, 0.1), 0.25, 0.06))
    if with_bar:
        lut, (lo, hi), step = scene.result_lut(0.0, 30.0)
        bar = scene.legend_bar(lut, "Displacement\n(mm)", lo, hi, step)
        scene.fit_legend_width(bar, W, dpi)
        acts.insert(0, bar)
    cube = min(118 * dpi / 72, 0.4 * min(W, H)) if with_cube else None
    sizes = [a.GetTextProperty().GetFontSize() for a in acts if hasattr(a, "words")]
    boxes = scene.lay_out_legend(acts, (W, H), dpi, cube)
    cut = _clear(scene, acts, boxes, (W, H), dpi, cube)
    assert acts[1 if with_bar else 0].GetVisibility() and (not cut or W < 420 * dpi / 72)  # (the title always; all of it from 420 px on)
    assert [a.GetTextProperty().GetFontSize() for a in acts if hasattr(a, "words")] == sizes
    if words is SHORT:
        assert not cut


@pytest.fixture(scope="module")
def win(tmp_path_factory):
    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from test_fiber_with_hinges_20261224 import column, flat, pushed
    from structstudio.app import scene
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    was = dict(scene.DISPLAY)
    scene.DISPLAY.update(hinges="state", nl_step={})
    r = pushed(column("PMM", [(flat("SV", "V2", 2.0), 0.0)], n=20))[0]
    w = MainWindow(Document(r.model), QtCore.QSettings(str(tmp_path_factory.mktemp("s") / "s.ini"), QtCore.QSettings.IniFormat))
    w.show()
    w.doc.set_results(r)
    yield app, scene, w
    w.doc.dirty = False
    w.close()
    scene.DISPLAY.clear()
    scene.DISPLAY.update(was)


@gui
@pytest.mark.parametrize("size", ((1160, 780), (1366, 768), (1920, 1080), (2560, 1440), (3840, 2160)))
@pytest.mark.parametrize("panes", (1, 2, 4))
def test_in_the_model_windows(win, panes, size):
    """Codex's window (1160 x 780, two views) and others; sizes changed while the results are shown; the cube off and on; a case that
    stopped early told at the bottom; the whole legend at the pointer."""
    app, scene, w = win
    w.resize(*size)
    w.views.show_windows(panes)
    v = next((v for v in w.views.visible_viewports() if v.config.kind == "3d"), w.views.visible_viewports()[0])
    v.set_view("3d")
    w.views.set_active(v)
    w.state.set_display(display_case="PU", deformed=True, display_mode=None)
    app.processEvents()
    for step in range(2):
        app.processEvents()
        v.render()
        acts = v._overlay_actors
        rw = v.renderer.GetRenderWindow()
        got = tuple(v.renderer.GetSize())
        cube = None
        if v.viewcube.visible:
            x0, y0, _a, _b = v.viewcube.ren.GetViewport()
            cube = max((1 - x0) * got[0], (1 - y0) * got[1])
        tops = [a for a in acts if getattr(a, "legend", "") == "top"]
        assert tops and "step 20 of 20" in tops[0].words
        _clear(scene, acts, v._legend_boxes, got, rw.GetDPI(), cube)
        x, y = (v._legend_boxes[0][0] + 3, v._legend_boxes[0][1] + 3)
        tip = v.legend_tip(x, y)
        assert tip.startswith("Case PU\n") and all(a.words in tip for a in tops) and v.legend_tip(got[0] / 2, got[1] / 2) == ""
        v.viewcube.set_visible(False)  # (the cube off: the room is the words')
        v._place_legend()
        _clear(scene, acts, v._legend_boxes, got, rw.GetDPI(), None)
        v.viewcube.set_visible(True)
        w.resize(size[0] - 160, size[1] - 60)
