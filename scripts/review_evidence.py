"""Write an internal, machine-readable review inventory, never a release approval.

Usage from a checkout: python scripts/review_evidence.py --junit result.xml --out new.json
Only use trusted local JUnit reports. Do not distribute the test files with the product.
"""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import sys
import tomllib
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def results(path):
    payload = path.read_bytes()
    report = ET.fromstring(payload)
    if report.tag not in ("testsuite", "testsuites") or report.find(".//testcase") is None:
        raise ValueError("No test evidence in this report.")
    labels = {"skipped": "skipped", "failure": "failures", "error": "errors"}

    def tally(suite):
        counts = dict(passed=0, skipped=0, failures=0, errors=0)
        for child in suite:
            if child.tag in ("testsuite", "testsuites"):
                for name, value in tally(child).items():
                    counts[name] += value
            elif child.tag == "testcase" and suite.tag == "testsuite":
                found = [labels[node.tag] for node in child if node.tag in labels]
                if len(found) > 1:
                    raise ValueError("Test has more than one outcome.")
                counts[found[0] if found else "passed"] += 1
            elif child.tag == "testcase" or child.find(".//testcase") is not None:
                raise ValueError("Test outside a suite.")
        for name in ("tests", "skipped", "failures", "errors"):
            actual = sum(counts.values()) if name == "tests" else counts[name]
            if name not in suite.attrib and (suite.tag == "testsuites" or suite.find("testsuite") is not None):
                continue
            if int(suite.get(name, "0")) != actual:
                raise ValueError(f"JUnit {name} does not agree with the individual cases.")
        return counts

    counts = tally(report)
    return dict(counts, total=sum(counts.values()), sha256=hashlib.sha256(payload).hexdigest())


def inventory(root):
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf8"))["project"]
    groups = {"core": project["dependencies"], **project["optional-dependencies"]}
    packages = {}
    for group, specs in groups.items():
        for spec in specs:
            key = re.split(r"[<>=!~ ;\[]", spec, maxsplit=1)[0]
            if key not in packages:
                rec = packages[key] = {"groups": [], "declared": spec, "review": "Pending"}
                try:
                    dist = metadata.distribution(key)
                except metadata.PackageNotFoundError:
                    rec["installed"] = None
                else:
                    meta = dist.metadata
                    rec["installed"] = dist.version
                    text = meta.get("License-Expression") or meta.get("License") or ""
                    rec["license_hint"] = text.splitlines()[0][:140] if text.strip() else ""
                    rec["license_files"] = [str(f) for f in (dist.files or ())
                                            if "license" in f.name.lower()][:8]
            packages[key]["groups"].append(group)
    tables = {p.name: digest(p) for p in sorted((root / "structstudio/catalog/data").glob("*.csv"))}
    if "rebar.csv" not in tables:
        raise ValueError("Missing rebar catalog.")
    return {"direct_dependencies": packages, "catalog_sha256": tables,
            "pending_review": ["redistribution of direct and transitive dependencies",
                               "catalog sources and distribution rights", "standards and clause references",
                               "reference data and test files", "independent engineering review",
                               "clean installation, repair and removal on target systems"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--junit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    try:
        from structstudio import provenance
    finally:
        sys.path.pop(0)
    if Path(provenance.__file__).resolve().parent != (ROOT / "structstudio").resolve():
        raise RuntimeError("Loaded a different program folder.")
    counts = results(args.junit)
    out = dict(inventory(ROOT), source_build=provenance.build_id(), junit=counts,
               python=platform.python_version(), platform=platform.system(), machine=platform.machine(),
               note="Source build at collection. Verify its identity against the tested snapshot and exit logs.")
    blob = (json.dumps(out, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    with args.out.open("xb") as stream:
        stream.write(blob)
    if args.out.read_bytes() != blob:
        raise OSError("Review inventory did not verify.")
    return int(bool(counts["failures"] or counts["errors"] or not counts["passed"]))


if __name__ == "__main__":
    raise SystemExit(main())
