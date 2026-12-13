"""Installation check (P-L): is this copy of the program whole, on this machine?

    python -m structstudio.app --check        (no window; exit code 0 when nothing failed)
    Help > Installation Check                 (the same rows on screen)

Each row: what was looked at, the result - OK / FAILED / a note where the thing is optional or
cannot be judged here - and what to do about a failure.  It checks this machine only: it is
not the test of a clean installation, which has to be made on a clean machine.
"""
from __future__ import annotations

import importlib
import os
import sys
import tempfile
from typing import List, Optional

# what the program needs (pyproject.toml: dependencies and the "app" extra) - name, least
# version, what is lost without it
NEEDED = (("numpy", "1.26", "the program does not start"), ("scipy", "1.11", "the program does not start"),
          ("PySide6", "6.6", "no windows"), ("vtk", "9.3", "no 3-D views"),
          ("openpyxl", "3.1", "no Excel files (tables in and out)"),
          ("pypdf", "3.9", "PDF sheets cannot be placed as references (DXF needs nothing)"))
OPTIONAL = (("pypardiso", "0.4", "the faster solver; without it the SciPy solver is used"),
            ("pyodbc", "5", "Access databases; other files need nothing"))
PYTHON = (3, 11)


def _row(name: str, ok: Optional[bool], detail: str, fix: str = "") -> dict:
    return {"name": name, "ok": ok, "detail": detail, "fix": fix}


def _ver(text: str) -> tuple:
    out = []
    for part in str(text).split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _version_of(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        mod = sys.modules.get(name)
        return str(getattr(mod, "__version__", "") or "")


def check_libraries() -> List[dict]:
    rows = [_row("Python", sys.version_info[:2] >= PYTHON, f"{sys.version.split()[0]} ({sys.executable})",
                 f"Python {PYTHON[0]}.{PYTHON[1]} or later is needed")]
    for group, needed in ((NEEDED, True), (OPTIONAL, False)):
        for name, least, lost in group:
            try:
                importlib.import_module(name)
            except Exception as exc:
                why = f"not installed ({type(exc).__name__})" if isinstance(exc, ImportError) \
                    else f"does not load ({type(exc).__name__}: {exc})"
                rows.append(_row(name, False if needed else None, f"{why}: {lost}",
                                 f"{os.path.basename(sys.executable)} -m pip install \"{name}>={least}\"" if needed else ""))
                continue
            have = _version_of(name)
            old = bool(have) and _ver(have) < _ver(least)
            rows.append(_row(name, not old if needed else (None if old else True),
                             f"{have or 'version not given'}" + (f" - older than {least}" if old else ""),
                             f"{os.path.basename(sys.executable)} -m pip install -U \"{name}>={least}\"" if old else ""))
    return rows


def check_program() -> List[dict]:
    """Where the program runs from, its build, and whether it is whole there."""
    import structstudio
    from .provenance import build_id
    root = os.path.dirname(os.path.abspath(structstudio.__file__))
    b = build_id()
    rows = [_row("Program", True, f"{b['program']} {b['version']}, build {b['build']} - {root}")]
    missing = [p for p in ("app/main.py", "engine/kernel.py", "io/importers.py", "catalog", "provenance.py")
               if not os.path.exists(os.path.join(root, *p.split("/")))]
    rows.append(_row("Program files", not missing, "whole" if not missing else "missing: " + ", ".join(missing),
                     "install the program again" if missing else ""))
    # tied to another machine?  every part of the program is read from its own folder, and
    # the Python that runs it is on this machine's disk
    parts = [m for n, m in list(sys.modules.items()) if n.split(".")[0] == "structstudio" and getattr(m, "__file__", None)]
    out = sorted({os.path.dirname(os.path.abspath(m.__file__)) for m in parts
                  if not os.path.abspath(m.__file__).startswith(root + os.sep)})
    rows.append(_row("Program folder", not out, "all of the program is read from its own folder" if not out
                     else "parts are read from elsewhere: " + "; ".join(out[:3]),
                     "remove the other copy, or install the program again" if out else ""))
    dev = os.path.isdir(os.path.join(os.path.dirname(root), ".git"))
    rows.append(_row("Kind of copy", None if dev else True,
                     "a source folder under version control (a development copy)" if dev else "an installed copy"))
    return rows


def check_folders() -> List[dict]:
    """The folders the program writes to (recovery points; temporary files)."""
    rows = []
    try:
        from .app.recovery import recovery_dir
        where = recovery_dir(create=True)
    except Exception as exc:
        where, err = "", exc
    for name, folder in (("Recovery folder", where), ("Temporary folder", tempfile.gettempdir())):
        try:
            if not folder:
                raise err  # noqa: F821
            fd, path = tempfile.mkstemp(prefix="check-", suffix=".tmp", dir=folder)
            os.write(fd, "ทดสอบ check".encode("utf-8"))
            os.close(fd)
            os.remove(path)
            rows.append(_row(name, True, f"can be written: {folder}"))
        except Exception as exc:
            rows.append(_row(name, False, f"cannot be written ({type(exc).__name__}: {exc}): {folder}",
                             "give this user the right to write there"))
    return rows


def check_solver() -> List[dict]:
    """The default solver and the one it falls back to (SciPy), on a cantilever whose answer
    is known: axial PL/EA and bending PL^3/3EI (shear area 0: no shear deformation)."""
    rows = []
    try:
        from .api import analyze
        from .engine.kernel import SciPyKernel, default_kernel, describe
        from .model import FIXED, FrameSection, Material, Model
        E, A, I, L, P = 2.0e8, 0.01, 2.0e-4, 2.0, 10.0
        want = (P * L / (E * A), P * L ** 3 / (3 * E * I))

        def solve(kernel):
            m = Model("check", units="kN-m")
            m.materials["S"] = Material("S", E=E, nu=0.3)
            m.frame_sections["F"] = FrameSection("F", material="S", A=A, I33=I, I22=I, J=1e-4, As2=0.0, As3=0.0)
            m.add_point(0, 0, 0, name="1").restraints = FIXED
            m.add_point(L, 0, 0, name="2")
            m.add_frame("1", "2", "F", name="B")
            m.add_load_pattern("P")
            m.add_point_load("2", "P", (P, 0.0, -P))
            m.add_linear_static_case("P", {"P": 1.0})
            r = analyze(m, ["P"], kernel=kernel)
            u = r.joint_displacement("2", "P")
            return float(u[0]), -float(u[2])
        for name, make in (("Solver (default)", default_kernel), ("Solver (fallback, SciPy)", SciPyKernel)):
            try:
                k = make()
                got = solve(k)
                err = max(abs(g - w) / w for g, w in zip(got, want))
                rows.append(_row(name, err <= 1e-8, f"{describe(k)}: cantilever within {err:.1e} of PL/EA and PL^3/3EI",
                                 "" if err <= 1e-8 else "install the program again"))
            except Exception as exc:
                rows.append(_row(name, False, f"{type(exc).__name__}: {exc}", "install the program again"))
    except Exception as exc:
        rows.append(_row("Solver", False, f"{type(exc).__name__}: {exc}", "install the program again"))
    return rows


def control_pdf() -> bytes:
    """A PDF of one page, 200 x 100 pt, with one rectangle of four lines - written here, so
    the check needs no file beside the program."""
    stream = b"1 w 20 20 m 180 20 l 180 80 l 20 80 l h S\n"
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream"]
    out, at = b"%PDF-1.4\n", []
    for k, body in enumerate(objs, 1):
        at.append(len(out))
        out += b"%d 0 obj\n" % k + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % a for a in at)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


def check_pdf(extra: Optional[str] = None) -> List[dict]:
    """A control sheet of one page is read (and ``extra``, a control file beside the program,
    when it is there)."""
    rows = []
    fix = f"{os.path.basename(sys.executable)} -m pip install \"pypdf>=3.9\""
    try:
        from .io.pdf_read import pdf_page_count, read_pdf
        data = control_pdf()
        pages = pdf_page_count(data)
        seg = read_pdf(data, 1).seg
        # the rectangle is 160 x 60 pt: four lines, 440 pt = 155.222 mm in all
        total = float(sum(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 for x1, y1, x2, y2 in seg))
        good = pages == 1 and len(seg) == 4 and abs(total - 440 * 25.4 / 72) < 1e-6
        rows.append(_row("PDF sheets", good, f"control sheet read: {pages} page, {len(seg)} lines, {total:.3f} mm"
                         + ("" if good else " (expected 1 page, 4 lines, 155.222 mm)"),
                         "" if good else "install the program again"))
        if extra and os.path.isfile(extra):
            pages = pdf_page_count(extra)
            rows.append(_row("PDF control file", pages == 1, f"{os.path.basename(extra)}: {pages} page(s)"))
    except Exception as exc:
        rows.append(_row("PDF sheets", False, f"{type(exc).__name__}: {exc}", fix))
    return rows


def run_checks(extra_pdf: Optional[str] = None) -> List[dict]:
    rows = check_libraries()
    for part in (check_program, check_folders, check_solver):
        try:
            rows += part()
        except Exception as exc:  # (a check that cannot run is a failure, never a pass)
            rows.append(_row(part.__name__, False, f"{type(exc).__name__}: {exc}", "install the program again"))
    rows += check_pdf(extra_pdf)
    return rows


def default_control_pdf() -> str:
    """runtime/control-1page.pdf beside the program's folder, when the installation has one."""
    import structstudio
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(structstudio.__file__))))
    return os.path.join(root, "runtime", "control-1page.pdf")


def failed(rows: List[dict]) -> List[dict]:
    return [r for r in rows if r["ok"] is False]


def as_text(rows: List[dict]) -> str:
    mark = {True: "OK    ", False: "FAILED", None: "note  "}
    lines = []
    for r in rows:
        lines.append(f"{mark[r['ok']]} {r['name']}: {r['detail']}")
        if r["fix"] and r["ok"] is False:
            lines.append(f"       To repair: {r['fix']}")
    bad = len(failed(rows))
    lines.append(f"{bad} failed" if bad else "Nothing failed on this machine")
    lines.append("This checks this machine; it is not the test of a clean installation.")
    return "\n".join(lines)


def main() -> int:
    rows = run_checks(default_control_pdf())
    print(as_text(rows))
    return 1 if failed(rows) else 0
