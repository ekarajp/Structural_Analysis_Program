"""Story drift pairs: the joints of a story that have a joint of the story below
straight under them, and the matrix that forms their drift ratios from the
displacements.  One definition - the results (story drifts of every case) and the
time-history runner (which keeps the extremes of these drifts at EVERY step, whatever
the saving interval) use it."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse


def story_steps(model) -> List[tuple]:
    """(story, the story below it) of every tower, bottom-up per tower (towers in model order)."""
    out = []
    for t in model.tower_names():
        ss = model.stories_of(t) if model.multi_tower else model.stories_bottom_up()
        out += [(ss[k], ss[k - 1]) for k in range(1, len(ss))]
    return out


def drift_pairs(model, point_to_node: Dict[str, int]) -> Tuple[List[tuple], Dict[int, int]]:
    """(pairs, joints per story index).  A pair: (story index, point, node above, node
    below, story height in metres)."""
    L = model.units.factor("length")
    pairs, on_story = [], {}
    for k, (s, below) in enumerate(story_steps(model)):
        h = s.elevation - below.elevation
        if h <= 0:
            continue
        for p in model.points.values():
            if p.story != s.name or p.name not in point_to_node:
                continue
            on_story[k] = on_story.get(k, 0) + 1
            q = model.find_point(p.x, p.y, below.elevation)
            if q is None or q.name not in point_to_node:
                continue
            pairs.append((k, p.name, point_to_node[p.name], point_to_node[q.name], h * L))
    return pairs, on_story


def drift_matrix(pairs: List[tuple], n_nodes: int) -> sparse.csr_matrix:
    """C with C @ u_full = the drift ratios: rows 2m (X) and 2m + 1 (Y) of pair m."""
    rows, cols, vals = [], [], []
    for m, (_k, _p, na, nb, hh) in enumerate(pairs):
        for j in (0, 1):
            rows += [2 * m + j, 2 * m + j]
            cols += [6 * na + j, 6 * nb + j]
            vals += [1.0 / hh, -1.0 / hh]
    return sparse.csr_matrix((vals, (rows, cols)), shape=(2 * len(pairs), 6 * n_nodes))


class DriftEnvelope:
    """The extremes of the story drifts over the steps of a time history."""

    def __init__(self, model, am):
        pairs, _ = drift_pairs(model, am.point_to_node)
        self.n = len(pairs)
        self.C = drift_matrix(pairs, am.n_nodes) if pairs else None
        self.max = self.min = None

    def update(self, u_full: np.ndarray) -> None:
        if self.C is None:
            return
        v = self.C @ np.asarray(u_full, float).reshape(-1)
        self.max = v.copy() if self.max is None else np.maximum(self.max, v)
        self.min = v.copy() if self.min is None else np.minimum(self.min, v)

    def update_many(self, U: np.ndarray) -> None:
        """``U`` (n_steps, n_full): every step at once."""
        if self.C is None or not len(U):
            return
        V = (self.C @ np.asarray(U, float).reshape(len(U), -1).T).T
        self.max = V.max(axis=0) if self.max is None else np.maximum(self.max, V.max(axis=0))
        self.min = V.min(axis=0) if self.min is None else np.minimum(self.min, V.min(axis=0))

    def as_dict(self) -> dict:
        if self.max is None:
            return {}
        return {"drift_max": self.max, "drift_min": self.min, "drift_pairs": self.n}
