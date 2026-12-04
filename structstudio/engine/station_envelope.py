"""Envelope over a time history of the section forces at the output stations of every
frame element (and of the base resultant), updated at every solution step - not only at
the recorded (saved) steps - so the peaks of a time-history case do not depend on how
often the history is saved.

The section forces at a station x of an element follow from the local end-I forces of
the element at that step and its span loads at that step (as
``FrameElement.internal_forces`` with ``end_forces`` given):

    F(x) = F_I + loads on [0, x],  M(x) = M_I + (-x, 0, 0) x F_I + loads on [0, x]
    [P V2 V3 T M2 M3] = [-F, -M0, +M1, -M2]  (CSI sign convention)

The elastic-foundation term of an element on a foundation is not included (its
envelope is that of the end forces and loads only)."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


class StationEnvelope:
    def __init__(self, asm, am):
        from ..results import element_stations
        self.eids: List[int] = []
        self.offsets: Dict[int, tuple] = {}
        e_of, x_of = [], []
        for fe in asm.frames:
            eid = fe.el.id
            xs = element_stations(fe, am.frames[eid])
            a = len(x_of)
            x_of.extend(float(x) for x in xs)
            e_of.extend([eid] * len(xs))
            self.offsets[eid] = (a, len(x_of))
            self.eids.append(eid)
        self.e_of = np.asarray(e_of, dtype=int)
        self.x = np.asarray(x_of, float)
        self.L = {fe.el.id: fe.kin.L for fe in asm.frames}
        self.max: Optional[np.ndarray] = None
        self.min: Optional[np.ndarray] = None

    def forces(self, ef: np.ndarray, loads: Optional[dict] = None) -> np.ndarray:
        """Section forces (n_stations, 6) from the local end forces ``ef`` (n_elem, 12)
        and the span loads {eid: [ElementLoad]} of the same instant."""
        if not len(self.x):
            return np.zeros((0, 6))
        F = ef[self.e_of, 0:3]
        M = ef[self.e_of, 3:6]
        x = self.x
        out = np.empty((len(x), 6))
        out[:, 0:3] = -F
        out[:, 3] = -M[:, 0]
        out[:, 4] = M[:, 1] + x * F[:, 2]
        out[:, 5] = -(M[:, 2] - x * F[:, 1])
        if loads:
            from .elements.frame import _load_resultant_left
            for eid, lds in loads.items():
                span = [ld for ld in (lds or []) if ld.kind != "temperature"]
                if not span or eid not in self.offsets:
                    continue
                a, b = self.offsets[eid]
                L = self.L[eid]
                for k in range(a, b):
                    for ld in span:
                        Fl, Ml = _load_resultant_left(ld, float(self.x[k]), L)
                        out[k, 0:3] -= Fl
                        out[k, 3] -= Ml[0]
                        out[k, 4] += Ml[1]
                        out[k, 5] -= Ml[2]
        return out

    def update(self, ef: np.ndarray, loads: Optional[dict] = None) -> None:
        f = self.forces(ef, loads)
        if self.max is None:
            self.max, self.min = f.copy(), f.copy()
        else:
            np.maximum(self.max, f, out=self.max)
            np.minimum(self.min, f, out=self.min)

    def as_dict(self) -> dict:
        """{eid: (x (ns,), max (ns, 6), min (ns, 6))}, SI."""
        out = {}
        if self.max is None:
            return out
        for eid, (a, b) in self.offsets.items():
            out[eid] = (self.x[a:b].copy(), self.max[a:b].copy(), self.min[a:b].copy())
        return out
