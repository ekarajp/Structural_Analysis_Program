"""The OpenGL context of a window's picture goes before its native window, however the window is left (25 Dec 2026, Codex P0, P3-02).

Rebar 3D left by OK, Cancel or Esc kept its context past its native window; what VTK then deleted were the model windows' own buffers and
textures: a black window, and an access violation at the next frame.  _gl_rounds.py says what is looked at; by hand, any number of rounds:

    python tests/unit/_gl_rounds.py tests/unit 20
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
HERE = Path(__file__).resolve().parent
SCREEN = sys.platform == "win32" or shutil.which("xvfb-run")


@pytest.mark.skipif(not SCREEN, reason="needs a screen (xvfb-run)")
def test_rebar_3d_left_in_every_way_beside_the_model_windows(tmp_path):
    cmd = [sys.executable, "-X", "faulthandler", str(HERE / "_gl_rounds.py"), str(HERE), "4"]
    if sys.platform != "win32":
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
    env = dict(os.environ, HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path), PYTHONPATH=str(HERE.parents[1]))
    env.pop("QT_QPA_PLATFORM", None)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env, cwd=str(tmp_path))
    lines = r.stdout.splitlines()
    said = (r.returncode, r.stdout[-1500:], r.stderr[-900:])
    rounds = [json.loads(ln[6:]) for ln in lines if ln.startswith("round ")]
    assert r.returncode == 0 and lines[-1] == "main 0 left 0" and len(rounds) == 4, said
    assert "failed []" in lines and "errors 0" in lines and "MakeCurrent" not in r.stdout + r.stderr, said


def test_every_picture_is_one_whose_context_goes_in_time():
    """No window makes a VTK widget of its own: they are GLWidget's."""
    app = HERE.parents[1] / "structstudio"
    made = [p.name for p in app.rglob("*.py") if "QVTKRenderWindowInteractor" in p.read_text(encoding="utf-8")]
    assert made == ["gl_widget.py"]
