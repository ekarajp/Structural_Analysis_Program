"""Writes docs/THIRD-PARTY.md: the libraries this program needs with the version installed
where this is run and the licence each package itself declares (its metadata).

    python scripts/list_licenses.py

A list to start a licence review from - not a legal opinion: read the licence texts of the
versions that are shipped."""
import os
import re
import sys
from importlib import metadata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def requirements():
    """The names in pyproject.toml: dependencies and the optional groups."""
    text = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()
    text = text[text.index("[project]"):text.index("[project.scripts]")]  # (not the build system, not the package lists)
    names = []
    for block in re.findall(r"=\s*\[(.*?)\]", text, re.S):
        for item in re.findall(r"\"([A-Za-z0-9_.\-]+)\s*(?:[<>=!~][^\"]*)?\"", block):
            if item.lower() not in [n.lower() for n in names]:
                names.append(item)
    return names


def licence_of(dist) -> str:
    md = dist.metadata
    expr = md.get("License-Expression") or ""
    lic = (md.get("License") or "").strip().splitlines()[0][:80] if md.get("License") else ""
    cls = [c.split("::")[-1].strip() for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    return expr or "; ".join(cls) or lic or "(not declared in the package metadata)"


def main() -> int:
    rows = []
    for name in requirements():
        try:
            d = metadata.distribution(name)
            rows.append((name, d.version, licence_of(d), d.metadata.get("Home-page") or ""))
        except metadata.PackageNotFoundError:
            rows.append((name, "(not installed here)", "-", ""))
    lines = ["# Third-party libraries", "",
             "Written by `scripts/list_licenses.py`: the libraries named in `pyproject.toml`, the version "
             "installed where the script was run and the licence the package's own metadata declares. "
             "A starting list for a licence review, not a legal opinion: check the versions that are "
             "shipped and read their licence texts. Catalog data and standards are not covered here.", "",
             f"Python {sys.version.split()[0]}", "",
             "| Library | Version here | Licence declared by the package |", "|---|---|---|"]
    lines += [f"| {n} | {v} | {lic} |" for n, v, lic, _h in rows]
    with open(os.path.join(ROOT, "docs", "THIRD-PARTY.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[-len(rows) - 2:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
