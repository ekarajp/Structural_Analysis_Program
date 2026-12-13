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


def master_steps(am, mon) -> List[tuple]:
    """The story drifts measured at the diaphragms' joints that a time history monitors:
    (tower, story, index in ``mon``, index of the story below or None, height) from the base
    up, each tower apart.  One list for the history's every-step peaks (the engine) and for
    the series of the saved steps (the results)."""
    mon = [int(n) for n in mon]
    st = am.story_towers
    groups = {}
    for c in am.constraints:
        if c.master in mon and c.story in am.story_elevations:
            groups.setdefault(st.get(c.story), []).append((am.story_elevations[c.story], c.story, mon.index(c.master)))
    out = []
    for tw, stories in groups.items():
        stories.sort()
        elevs = [z for n, z in am.story_elevations.items() if st.get(n) == tw] if tw is not None \
            else list(am.story_elevations.values())
        prev_z, prev_i = (min(elevs) if elevs else 0.0), None
        for z, name, i in stories:
            out.append((tw, name, i, prev_i, z - prev_z))
            prev_z, prev_i = z, i
    return out


class DriftEnvelope:
    """The extremes of the story drifts over the steps of a time history: of the pairs of joints
    above each other and, with ``mon`` (the joints whose histories are kept), of the diaphragms'
    joints - at every step, whatever steps are saved."""

    def __init__(self, model, am, mon=None):
        pairs, _ = drift_pairs(model, am.point_to_node)
        self.n = len(pairs)
        self.C = drift_matrix(pairs, am.n_nodes) if pairs else None
        self.max = self.min = None
        self.master = None  # (story steps, 2): largest |relative displacement| X, Y
        if mon is not None:
            mon = np.asarray(mon, dtype=int)
            steps = master_steps(am, mon)
            self._top = np.array([mon[i] for _t, _n, i, _p, _h in steps], dtype=int)
            self._low = np.array([mon[p] if p is not None else -1 for _t, _n, _i, p, _h in steps], dtype=int)
            self.master = np.zeros((len(steps), 2))

    def _masters(self, U6: np.ndarray) -> None:
        """``U6`` (steps, nodes, 6)."""
        if self.master is None or not len(self._top):
            return
        d = U6[:, self._top, :2].copy()
        has = self._low >= 0
        d[:, has] -= U6[:, self._low[has], :2]
        np.maximum(self.master, np.abs(d).max(axis=0), out=self.master)

    def update(self, u_full: np.ndarray) -> None:
        self._masters(np.asarray(u_full, float).reshape(1, -1, 6))
        if self.C is None:
            return
        v = self.C @ np.asarray(u_full, float).reshape(-1)
        self.max = v.copy() if self.max is None else np.maximum(self.max, v)
        self.min = v.copy() if self.min is None else np.minimum(self.min, v)

    def update_many(self, U: np.ndarray) -> None:
        """``U`` (n_steps, n_full): every step at once."""
        if len(U):
            self._masters(np.asarray(U, float).reshape(len(U), -1, 6))
        if self.C is None or not len(U):
            return
        V = (self.C @ np.asarray(U, float).reshape(len(U), -1).T).T
        self.max = V.max(axis=0) if self.max is None else np.maximum(self.max, V.max(axis=0))
        self.min = V.min(axis=0) if self.min is None else np.minimum(self.min, V.min(axis=0))

    def as_dict(self) -> dict:
        out = {} if self.master is None else {"master_drift": self.master}
        if self.max is None:
            return out
        return {**out, "drift_max": self.max, "drift_min": self.min, "drift_pairs": self.n}
