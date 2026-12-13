"""What an importer of a text model file read against what the file lists (P-C): per kind -
objects, loads, masses, materials, load patterns - the number in the file, read, skipped and
rejected (these three add up to the first), and one line for every item that is not in the
model.  Items lost go to ``Model.import_issues``: the model is not analysed until the list is
accepted (as the table importer does)."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Dict, List


def discard_incomplete_combinations(model) -> Dict[str, str]:
    """Resolve after the last declaration (forward references are legal).
    Remove an invalid combination and all parents, never just its missing
    terms. This remains true after a user accepts the import loss list."""
    parents = defaultdict(set)
    problems = {}
    combinations = model.load_combinations
    for name, combo in combinations.items():
        missing = []
        if not combo.items:
            problems[name] = "no terms"
        for term in combo.items:
            if term.is_combo:
                parents[term.name].add(name)
                if term.name not in combinations:
                    missing.append(f"combination {term.name}")
            elif term.name not in model.load_cases:
                missing.append(f"case {term.name}")
        if missing:
            problems[name] = "missing or unsupported " + ", ".join(missing)
    queue = deque(problems)
    while queue:
        name = queue.popleft()
        del combinations[name]
        for parent in sorted(parents[name]):
            if parent not in problems:
                problems[parent] = f"depends on incomplete combination {name}"
                queue.append(parent)
    return problems


class Summary:
    """Mixed into the text importers (``counts``: kind -> Counter, ``losses``: lines)."""

    counts: Dict[str, Counter]
    losses: List[str]

    def _tally(self, kind: str, what: str, n: int = 1) -> None:
        self.counts.setdefault(kind, Counter())[what] += n

    def _lost(self, kind: str, text: str, how: str = "skipped") -> None:
        self._tally(kind, how)
        self.losses.append(text)

    def summary_lines(self) -> List[str]:
        out = []
        for kind, c in self.counts.items():
            if c.get("source"):
                out.append(f"{kind}: {c.get('source', 0)} in the file, {c.get('read', 0)} read, "
                           f"{c.get('skipped', 0)} skipped, {c.get('rejected', 0)} rejected")
        return out

    def _give_issues(self) -> None:
        if self.losses:
            self.model.import_issues = list(self.losses)
            self.warnings.append(f"{len(self.losses)} item(s) of the file are not in the model - listed under \"Not "
                                 "imported\"; the model is not analysed until the list is accepted")

    def _summary_report(self) -> List[str]:
        lines = []
        summary = self.summary_lines()
        if summary:
            lines.append("Read:")
            lines += [f"  - {x}" for x in summary]
        if self.losses:
            lines.append("Not imported:")
            lines += [f"  - {x}" for x in self.losses[:200]]
            if len(self.losses) > 200:
                lines.append(f"  ... and {len(self.losses) - 200} more")
        return lines
