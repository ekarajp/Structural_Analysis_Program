"""Check a Structural Studio tree or stage a Windows shortcut without installing anything.

See docs/WINDOWS-RUNTIME.md. An explicit --open is required to start the application.
The selected interpreter and application directory must be trusted local copies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve()
PY_FLAGS = ["-I", "-B", "-X", "utf8"]


def runtime(studio: Path, explicit: Path | None) -> Path:
    """Keep the venv executable path intact, even when it is a symlink."""
    if explicit is not None:
        return Path(explicit.absolute())
    for name in ("runtime/python/python.exe", "tools/python/Scripts/python.exe"):
        candidate = studio.parent / name
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def existing(path: Path) -> Path:
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    return path


def model_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    if not path.name.lower().endswith((".ssj.json", ".e2k")):
        raise ValueError("Choose a .ssj.json project or .e2k input.")
    return existing(path)


def launch_plan(studio: Path, interpreter: Path, model: Path | None, icon: Path | None, build: str) -> dict:
    helper = existing(studio / "scripts/windows_launcher.py")
    if helper.read_bytes() != HERE.read_bytes():
        raise ValueError(f"Launcher copies differ. Run {helper} from the chosen installation.")
    if icon is not None:
        icon = existing(icon)
        if icon.suffix.lower() != ".ico":
            raise ValueError("Use a local .ico file.")
    # A fixed argument vector, never cmd /c or shell=True. Attach a dropped file
    # after '--', so even a filename beginning with '-' cannot supply options.
    prefix = [str(interpreter), *PY_FLAGS, str(helper), "--python", str(interpreter),
              "--studio", str(studio), "--expected-build", build, "--open", "--"]
    command = prefix + ([str(model)] if model is not None else [])
    return {"target": str(interpreter), "arguments": subprocess.list2cmdline(command[1:]),
            "working_directory": str(studio), "icon": str(icon or interpreter), "argv": command,
            "open_with": subprocess.list2cmdline(prefix) + ' "%1"', "build": build}


def _link_file(plan: dict, path: Path) -> None:
    """Create and independently reload a shell link using the Unicode Windows API."""
    import ctypes as c
    from uuid import UUID

    # Windows SDK ShObjIdl_core.h (IShellLinkW) and ObjIdl.h (IPersistFile).
    # Use wide strings on machines where WScript.Shell loses Thai paths.
    ole = c.OleDLL("ole32")
    void, wide, num = c.c_void_p, c.c_wchar_p, c.c_int
    clsid = UUID("00021401-0000-0000-c000-000000000046").bytes_le
    iid_link = UUID("000214f9-0000-0000-c000-000000000046").bytes_le
    iid_file = UUID("0000010b-0000-0000-c000-000000000046").bytes_le

    def method(index, name, *types, result=c.HRESULT):
        return c.WINFUNCTYPE(result, *types)(index, name)

    release = method(2, "Release", result=c.c_ulong)
    description = "Structural Studio " + plan["build"]
    ole.CoInitializeEx(None, 2)  # apartment threaded
    try:
        for saving in (True, False):
            link, file = void(), void()
            ole.CoCreateInstance(clsid, None, 1, iid_link, c.byref(link))
            try:
                method(0, "QueryInterface", void, void)(link, iid_file, c.byref(file))
                if saving:
                    method(20, "SetPath", wide)(link, plan["target"])
                    method(11, "SetArguments", wide)(link, plan["arguments"])
                    method(9, "SetWorkingDirectory", wide)(link, plan["working_directory"])
                    method(7, "SetDescription", wide)(link, description)
                    method(17, "SetIconLocation", wide, num)(link, plan["icon"], 0)
                    method(15, "SetShowCmd", num)(link, 7)  # minimize the console only
                    method(6, "Save", wide, num)(file, str(path), 1)
                else:
                    method(5, "Load", wide, num)(file, str(path), 0)  # read-only
                    buffer, icon = c.create_unicode_buffer(32768), num()
                    method(3, "GetPath", wide, num, void, num)(link, buffer, len(buffer), None, 0)
                    if Path(buffer.value) != Path(plan["target"]):
                        raise OSError("Windows changed the shortcut target.")
                    for index, name, expected in ((10, "Arguments", plan["arguments"]),
                                                  (8, "WorkingDirectory", plan["working_directory"]),
                                                  (6, "Description", description)):
                        method(index, "Get" + name, wide, num)(link, buffer, len(buffer))
                        if buffer.value != expected:
                            raise OSError(f"Windows changed the shortcut {name}.")
                    method(16, "GetIconLocation", wide, num, void)(link, buffer, len(buffer), c.byref(icon))
                    if Path(buffer.value) != Path(plan["icon"]) or icon.value:
                        raise OSError("Windows changed the shortcut icon.")
            finally:
                if file:
                    release(file)
                release(link)
    finally:
        c.windll.ole32.CoUninitialize()


def shortcut(plan: dict, target: Path) -> str:
    """Stage, read back and verify a new link. Never replace a file or a symlink."""
    if target.suffix.lower() != ".lnk" or not target.parent.is_dir():
        raise ValueError("Choose a new .lnk file in an existing folder.")
    if os.path.lexists(target):
        raise FileExistsError(f"Refusing to replace {target}")
    if os.name != "nt":
        raise OSError("Windows is required for .lnk creation.")
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        path = Path(work) / "check.lnk"
        _link_file(plan, path)
        data = path.read_bytes()
        if not data:
            raise OSError("Empty shortcut.")
        os.rename(path, target)  # Windows rename fails if the target was created in the meantime.
        if target.read_bytes() != data:
            raise OSError(f"Shortcut changed after creation: {target}")
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="show paths and build only")
    mode.add_argument("--check", action="store_true", help="run installation checks (default)")
    mode.add_argument("--shortcut", type=Path, metavar="NEW.lnk", help="check, then stage a new Windows shortcut")
    mode.add_argument("--open", action="store_true", help="start the selected application")
    parser.add_argument("--studio", type=Path, default=HERE.parents[1])
    parser.add_argument("--python", type=Path, help="path to a trusted Python executable")
    parser.add_argument("--expected-build", help="fail if the application build has changed")
    parser.add_argument("--control-pdf", type=Path, help="additional one-page PDF to check")
    parser.add_argument("--icon", type=Path, help="local .ico file instead of the interpreter icon")
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("model", type=Path, nargs="?")
    args = parser.parse_args(argv)
    try:
        tree = args.studio.resolve(strict=True)
        package = existing(tree / "structstudio/__init__.py")
        if not package.is_relative_to(tree):
            raise ValueError("The application package points outside the selected installation.")
        existing(tree / "structstudio/app/main.py")
        python = runtime(tree, args.python)
        if not python.is_file():
            raise FileNotFoundError(f"Cannot find Python: {python}")
        model = model_path(args.model)
        pdf = existing(args.control_pdf) if args.control_pdf else None
        if pdf and (args.plan or args.open):
            raise ValueError("--control-pdf requires --check or --shortcut.")
        # Resolve all input paths in the caller's directory. Re-execute in
        # isolated mode so a second installation on PYTHONPATH cannot win.
        if not (sys.flags.isolated and sys.flags.utf8_mode and sys.dont_write_bytecode) or python != Path(sys.executable):
            if args._child:
                raise RuntimeError(f"Unexpected interpreter: requested {python}, got {sys.executable}")
            return subprocess.run([str(python), *PY_FLAGS, str(HERE), "--_child", *argv]).returncode
        sys.path.insert(0, str(tree))
        import structstudio
        if Path(structstudio.__file__).resolve() != package:
            raise RuntimeError(f"Loaded a different copy: {structstudio.__file__}")
        from structstudio.provenance import build_id
        info = build_id()
        build = info["build"]
        if args.expected_build and args.expected_build != build:
            raise ValueError(f"Build changed: expected {args.expected_build}, found {build}. Recheck the installation.")
        plan = launch_plan(tree, python, model, args.icon, build)
        phase = "open" if args.open else "plan" if args.plan else "shortcut" if args.shortcut else "check"
        report = dict(action=phase, application=info, source=str(package), launcher=plan)
        if args.open:
            from structstudio.app.main import main as start
            os.chdir(tree)
            print(json.dumps(report, ensure_ascii=False), flush=True)
            return start(["structstudio.app"] + ([str(model)] if model else []))
        result = 0
        if not args.plan:
            from structstudio import selfcheck
            if pdf is None:
                default = Path(selfcheck.default_control_pdf())
                pdf = existing(default) if default.is_file() else None
            rows = selfcheck.run_checks(str(pdf) if pdf else None)
            if pdf and not any(r["name"] == "PDF control file" and r["ok"] is True for r in rows):
                # An explicit file must not disappear between discovery and reading.
                result = 1
            report.update(checks=rows, external_control_pdf=str(pdf) if pdf else None)
            if selfcheck.failed(rows):
                result = 1
            if args.shortcut and not result:
                path = args.shortcut.absolute()
                report.update(shortcut=str(path), shortcut_sha256=shortcut(plan, path))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return result
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"Structural Studio launcher: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
