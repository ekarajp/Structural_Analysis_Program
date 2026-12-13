"""Writes the acceptance record of one build on one machine (P-O):

    python -m pytest -q tests/unit tests/verification tests/xcheck --junit-xml=run.xml
    python scripts/acceptance_record.py --junit run.xml [--out docs/ACCEPTANCE-RECORD.md]

What it records is what was run and read here: the build, the machine, the libraries, the
solver, the installation check, and the tests - how many passed, failed, were skipped (with the
reasons) - by folder and, for the verification sets, by file.  It is evidence for a reviewer;
it is not a certificate, and the lines for the independent review and the rights stay
"Pending" until a person fills them in.
"""
import argparse
import ast
import datetime
import os
import platform
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def read_junit(path: str) -> dict:
    """{"total": Counter, "folders": {folder: Counter}, "files": {file: Counter},
    "skips": Counter(reason), "failed": [test id]} of a pytest junit file."""
    out = {"total": Counter(), "folders": defaultdict(Counter), "files": defaultdict(Counter),
           "skips": Counter(), "failed": [], "time": 0.0}
    for case in ET.parse(path).getroot().iter("testcase"):
        cls = case.get("classname", "")
        parts = cls.split(".")
        k = parts.index("tests") if "tests" in parts else -1
        folder = "/".join(parts[k:k + 2]) if k >= 0 and len(parts) > k + 1 else (cls or "(a file not collected)")
        file = "/".join(parts[k:k + 3]) + ".py" if k >= 0 and len(parts) > k + 2 else cls
        kinds = {c.tag for c in case}
        what = "failed" if kinds & {"failure", "error"} else "skipped" if "skipped" in kinds else "passed"
        for c in (out["total"], out["folders"][folder], out["files"][file]):
            c[what] += 1
        if what == "skipped":
            sk = case.find("skipped")
            reason = (sk.get("message") or "").strip()
            out["skips"][reason.split(": ", 1)[-1] if reason.startswith("Skipped") else reason] += 1
        elif what == "failed":
            out["failed"].append(f"{cls}::{case.get('name')}")
        out["time"] += float(case.get("time") or 0.0)
    return out


def _doc_line(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            doc = ast.get_docstring(ast.parse(fh.read())) or ""
    except (OSError, SyntaxError):
        return ""
    return " ".join(doc.split("\n\n")[0].split())[:240]


def _count(c) -> str:
    return f"{c['passed']} passed, {c['failed']} failed, {c['skipped']} skipped"


def record(junit: str = "", now=None) -> str:
    from structstudio import selfcheck
    from structstudio.app import feature_status as fs
    from structstudio.engine.kernel import default_kernel, describe
    from structstudio.provenance import build_id
    b = build_id()
    now = now or datetime.datetime.now().astimezone()
    rows = selfcheck.run_checks(selfcheck.default_control_pdf())
    L = ["# Acceptance record", "",
         "Written by `scripts/acceptance_record.py`. It records what was run on the machine named below; "
         "it is not a certificate and makes no statement of fitness for design.", "",
         "## Build and machine", "",
         f"- Build: {b['program']} {b['version']}, build `{b['build']}`" + (f" [{b['tag']}]" if b.get("tag") else ""),
         f"- Recorded: {now.isoformat(timespec='seconds')}",
         f"- System: {platform.system()} {platform.release()} ({platform.machine()})",
         f"- Python: {sys.version.split()[0]}",
         f"- Solver: {describe(default_kernel())}", "",
         "## Installation check (`python -m structstudio.app --check`)", "", "```", selfcheck.as_text(rows), "```", ""]
    L += ["## Tests", ""]
    if junit and os.path.isfile(junit):
        j = read_junit(junit)
        L += [f"From `{os.path.basename(junit)}`: {_count(j['total'])} ({sum(j['total'].values())} in all, "
              f"{j['time'] / 60:.1f} min of test time).", "", "| Folder | Passed | Failed | Skipped |", "|---|---|---|---|"]
        L += [f"| `{f}` | {c['passed']} | {c['failed']} | {c['skipped']} |" for f, c in sorted(j["folders"].items())]
        L += ["", "Verification and cross-check sets, by file:", "", "| File | What it compares | Result |", "|---|---|---|"]
        for f, c in sorted(j["files"].items()):
            if f.startswith(("tests/verification", "tests/xcheck")):
                L.append(f"| `{f}` | {_doc_line(os.path.join(ROOT, *f.split('/')))} | {_count(c)} |")
        L += ["", "Skipped, by reason:", ""] + [f"- {n} x {r or '(no reason given)'}" for r, n in j["skips"].most_common()]
        L += ["", "Failed:", ""] + ([f"- `{t}`" for t in j["failed"]] or ["- none"])
    else:
        L += ["No test run was given (`--junit`): **Pending**."]
    parts = fs.experimental()
    L += ["", "## What the build does and does not do", "",
          "`docs/FEATURE-STATUS.md` (from the program's own menus): available, by context and planned commands.",
          f"Experimental parts ({len(parts)}): " + ("; ".join(f"{e['what']} - {e['reason']}" for e in parts) or "none") + ".",
          "", "## Open - to be filled in by a person", "",
          "| Item | Status |", "|---|---|",
          "| Review by an engineer outside the project (method, verification set, results) | **Pending** - not done; name, date and what was reviewed: ______ |",
          "| Installation on a clean machine (standard user, no development tools) | **Pending** - this record is of the machine above only |",
          "| Rights: libraries (`docs/THIRD-PARTY.md`), section and bar catalogs, reference results of other programs, standards | **Pending** - not reviewed |",
          "| Statement of fitness for design | not made by this record; the engineer of record checks and signs |", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--junit", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "ACCEPTANCE-RECORD.md"))
    a = ap.parse_args()
    text = record(a.junit)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
