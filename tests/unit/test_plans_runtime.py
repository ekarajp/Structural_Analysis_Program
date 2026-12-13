"""The optional Windows entry point is checked without writing shortcuts or opening desktop files."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/windows_launcher.py"


@pytest.fixture
def launcher():
    spec = importlib.util.spec_from_file_location("windows_launcher", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(*options):
    return subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(SCRIPT), "--python", sys.executable,
                           *map(str, options)], capture_output=True, encoding="utf8", timeout=90)


def test_pk_relative_python_discovery_respects_explicit_selection(launcher, tmp_path):
    tree = tmp_path / "ย้ายที่ได้" / "studio"
    choice = tmp_path / "selected.exe"
    local = tree.parent / "runtime/python/python.exe"
    project = tree.parent / "tools/python/Scripts/python.exe"
    assert launcher.runtime(tree, None) == Path(sys.executable)
    for exe in (project, local):
        exe.parent.mkdir(parents=True)
        exe.touch()
        assert launcher.runtime(tree, None) == exe
        assert launcher.runtime(tree, choice) == choice


def test_pk_plan_preserves_a_single_thai_path_and_the_real_build(tmp_path):
    from structstudio.provenance import build_id
    model = tmp_path / "ชั้น ๓ & รายการ (A) 1.ssj.json"
    model.write_text("{}", encoding="utf8")
    p = run("--plan", "--", model)
    assert p.returncode == 0, p.stderr
    report = json.loads(p.stdout)
    plan = report["launcher"]
    assert report["action"] == "plan" and "checks" not in report
    assert report["application"]["build"] == plan["build"] == build_id()["build"]
    assert Path(report["source"]).resolve() == ROOT / "structstudio/__init__.py"
    assert plan["argv"][-3:] == ["--open", "--", str(model.resolve())]
    assert plan["target"] == str(Path(sys.executable)) == plan["icon"]
    assert plan["arguments"] == subprocess.list2cmdline(plan["argv"][1:])
    assert plan["open_with"].endswith(' "%1"') and model.name not in plan["open_with"]
    assert model.read_text(encoding="utf8") == "{}"


@pytest.mark.parametrize("ext", [".SSJ.JSON", ".E2K"])
def test_pk_plan_paths_are_relative_to_selected_tree_and_model_is_optional(launcher, tmp_path, ext):
    tree = tmp_path / "ไทย" / "studio"
    helper = tree / "scripts" / SCRIPT.name
    helper.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, helper)
    model = tmp_path / ("--check" + ext)
    model.touch()
    icon = tmp_path / "ของฉัน.ico"
    icon.touch()
    assert launcher.model_path(model) == model.resolve()
    plan = launcher.launch_plan(tree, Path(sys.executable), None, icon, "123456789abc")
    assert str(helper) in plan["argv"]
    assert plan["working_directory"] == str(tree) and plan["icon"] == str(icon)
    assert plan["argv"][-2:] == ["--open", "--"]
    helper.write_text("# another launcher", encoding="utf8")
    with pytest.raises(ValueError, match="copies differ"):
        launcher.launch_plan(tree, Path(sys.executable), None, icon, "123456789abc")


def test_pk_build_mismatch_and_unsupported_inputs_fail_before_opening(tmp_path):
    target = tmp_path / "never.lnk"
    p = run("--shortcut", target, "--expected-build", "not-the-current-build")
    assert p.returncode == 2 and "Build changed" in p.stderr and not target.exists()
    assert run("--plan", tmp_path / "ไม่พบ.ssj.json").returncode == 2
    wrong = tmp_path / "unrelated.json"
    wrong.write_bytes(b"{}")
    assert run("--plan", wrong).returncode == 2 and wrong.read_bytes() == b"{}"
    assert run("--plan", "--studio", tmp_path).returncode == 2
    assert run("--plan", "--check").returncode == 2
    assert run("--plan", "--icon", wrong).returncode == 2


def test_pl_existing_shortcut_is_never_replaced(launcher, tmp_path):
    path = tmp_path / "เก็บไว้.lnk"
    path.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        launcher.shortcut({}, path)
    assert path.read_bytes() == b"preserve"
    with pytest.raises(ValueError):
        launcher.shortcut({}, tmp_path / "not-a-link.lnk.exe")


def test_pl_missing_requested_pdf_is_a_check_failure(tmp_path):
    filename = tmp_path / "หาย.pdf"
    p = run("--check", "--control-pdf", filename)
    assert p.returncode == 2 and filename.name in p.stderr
    assert not filename.exists()


def test_pk_open_forwards_the_selected_file_as_one_argument_without_a_shell(tmp_path):
    model = tmp_path / "--ทดสอบ & (งาน).ssj.json"
    model.write_text("{}", encoding="utf8")
    # Capture the arguments at the GUI boundary. No Qt window or user settings.
    script = """
import json, os, runpy, sys
sys.path.insert(0, sys.argv[1])
from structstudio.app import main
def capture(argv):
    print(json.dumps([os.getcwd(), argv]))
    return 0
main.main = capture
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    p = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", script,
                        str(ROOT), str(SCRIPT), "--python", sys.executable, "--open", "--", str(model)],
                       cwd=tmp_path, capture_output=True, encoding="utf8", timeout=90)
    assert p.returncode == 0, p.stderr
    report, captured = map(json.loads, p.stdout.splitlines())
    assert report["action"] == "open"
    assert captured == [str(ROOT), ["structstudio.app", str(model.resolve())]]
    assert model.read_text(encoding="utf8") == "{}"
