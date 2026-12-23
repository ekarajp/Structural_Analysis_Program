"""23 Dec 2026 (Codex P1-04): the program itself opened, every hinge window worked with and left in each of its ways, and closed:
its own exit code, no window left behind.  (20 rounds: python tests/unit/_close_program.py tests/unit 20.)"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
HERE = Path(__file__).resolve().parent


@pytest.mark.skipif(not (sys.platform == "win32" or shutil.which("xvfb-run")), reason="needs a screen (xvfb-run)")
def test_the_program_closes_with_its_own_code(tmp_path):
    cmd = [sys.executable, str(HERE / "_close_program.py"), str(HERE), "1"]
    if sys.platform != "win32":
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
    env = dict(os.environ, HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path), PYTHONPATH=str(HERE.parents[1]))
    env.pop("QT_QPA_PLATFORM", None)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env, cwd=str(tmp_path))
    said = [ln for ln in r.stdout.splitlines() if ln.startswith(("windows", "main"))]
    assert r.returncode == 0 and len(said) == 2, (r.returncode, said, [ln for ln in r.stderr.splitlines() if "Error" in ln][-5:])
    assert int(said[0].split()[1]) >= 20 and said[1] == "main 0 left 0"
