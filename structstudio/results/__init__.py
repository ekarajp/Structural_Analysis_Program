"""Result queries in the model's unit system.

:class:`Results` wraps the raw SI :class:`~structstudio.engine.results.CaseResult`
objects and the analysis model, and answers the questions an engineer (or
an agent) asks: joint displacements/reactions, frame forces at stations,
modal tables, story drifts, diaphragm displacements and load combinations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..engine.results import CaseResult, ModalData, ShellResultants
from ..mesh.analysis_model import AnalysisModel
from ..model import Model, ModelError
from ..model.loads import LoadCombination, combo_kind

DOF_LABELS = ("Ux", "Uy", "Uz", "Rx", "Ry", "Rz")
REACTION_LABELS = ("FX", "FY", "FZ", "MX", "MY", "MZ")
FORCE_LABELS = ("P", "V2", "V3", "T", "M2", "M3")
SPRING_FORCE_LABELS = ("F1", "F2", "F3", "M1", "M2", "M3")  # (in the springs' own axes)
SPRING_MOVE_LABELS = ("U1", "U2", "U3", "R1", "R2", "R3")


def _exact_end(r: CaseResult, eid: int):
    """Stored end forces of nonlinear cases (station forces then follow from equilibrium)."""
    if r.diagnostics.get("end_forces_exact"):
        return r.frame_end_forces[eid]
    return None


def _geo(r, eid: int) -> float:
    """The axial force of the geometric stiffness case result ``r`` was solved with, for frame
    element ``eid`` (0: none) - passed to the member force recovery (2026-12-13, ENG01)."""
    g = getattr(r, "geo_axial", None)
    return float(g[eid]) if g is not None else 0.0


_DOFS = ("UX", "UY", "UZ", "RX", "RY", "RZ")


@dataclass
class Envelope:
    """Max/min pair of arrays (CSI combo semantics)."""

    max: np.ndarray
    min: np.ndarray

    @classmethod
    def single(cls, value: np.ndarray) -> "Envelope":
        return cls(np.array(value, float), np.array(value, float))

    @classmethod
    def symmetric(cls, value: np.ndarray) -> "Envelope":
        v = np.abs(np.array(value, float))
        return cls(v, -v)

    def scaled(self, sf: float) -> "Envelope":
        if sf >= 0:
            return Envelope(self.max * sf, self.min * sf)
        return Envelope(self.min * sf, self.max * sf)

    def governing(self) -> np.ndarray:
        """The value of larger magnitude of every entry, with its sign (the maximum where
        max = min): what a picture or a one-line summary of a two-valued result shows -
        never the maximum alone, which hides a larger negative value."""
        mx, mn = np.asarray(self.max, float), np.asarray(self.min, float)
        return np.where(np.abs(mn) > np.abs(mx), mn, mx)


def envelope_row(head: dict, labels: Sequence[str], vmax, vmin, two: bool) -> dict:
    """One table row of a result: ``head`` (the key columns), then each label with its
    value and - for a two-valued case (:meth:`Results.two_valued`) - ``<label>Min`` beside
    it.  Every result table makes its rows here: the columns of a table are those of its
    case, the same in every row (a row whose max = min shows that value in both)."""
    row = dict(head)
    for j, lab in enumerate(labels):
        row[lab] = float(vmax[j])
        if two:
            row[lab + "Min"] = float(vmin[j])
    return row


@dataclass
class FrameStationForces:
    frame: str
    case: str
    station: np.ndarray  # distance from end I of the object (model length units)
    forces: np.ndarray  # (n, 6) P V2 V3 T M2 M3 (model units)
    forces_min: Optional[np.ndarray] = None  # for envelopes/combos

    def table(self) -> List[dict]:
        two = self.forces_min is not None  # (set by Results: a two-valued case, never per frame)
        return [envelope_row({"Frame": self.frame, "OutputCase": self.case, "Station": float(self.station[k])},
                             FORCE_LABELS, self.forces[k], self.forces_min[k] if two else None, two)
                for k in range(len(self.station))]

    def max_abs(self, component: str) -> float:
        j = FORCE_LABELS.index(component)
        vals = self.forces[:, j] if self.forces_min is None else np.concatenate([self.forces[:, j], self.forces_min[:, j]])
        return float(np.max(np.abs(vals)))


class ShellForcesTable:
    """Shell forces rows held as arrays (read-only): row r is node ``kk[r]`` of
    element ``el[r]`` of the stacked envelope.  ``row(r)`` gives the same dict
    as the list form; ``value(r, column)`` one cell.  The ...Min columns are there
    for a two-valued case (``two``, :meth:`Results.two_valued`) - in every row."""

    def __init__(self, case, components, env, two, el, kk, node, eid, obj):
        self.case, self.components = case, list(components)
        self.env, self.two = env, bool(np.any(two))
        self.el, self.kk, self.node, self.eid, self.obj = el, kk, node, eid, obj
        self._col = {lab: j for j, lab in enumerate(self.components)}
        self._any_two = self.two

    def __len__(self) -> int:
        return len(self.el)

    def columns(self, r: int = 0) -> List[str]:
        """Column names of row ``r`` (the table shows those of its first row)."""
        cols = ["Area", "Element", "Node", "Case"]
        two = self._any_two
        for lab in self.components:
            cols.append(lab)
            if two:
                cols.append(lab + "Min")
        return cols

    def value(self, r: int, col: str):
        if col == "Area":
            return self.obj[r]
        if col == "Element":
            return int(self.eid[r])
        if col == "Node":
            return int(self.node[r])
        if col == "Case":
            return self.case
        k = int(self.el[r])
        if col.endswith("Min") and col[:-3] in self._col:
            if not self._any_two:
                return ""
            return float(self.env.min[k, self.kk[r], self._col[col[:-3]]])
        j = self._col.get(col)
        return "" if j is None else float(self.env.max[k, self.kk[r], j])

    def row(self, r: int) -> dict:
        return {c: self.value(r, c) for c in self.columns(r)}


def element_stations(fe, el) -> np.ndarray:
    """Output stations of a frame element (x from end I, SI): ``el.stations`` equally
    spaced between the end offsets, plus the points of its point loads and the ends of
    its partial span loads (the kinks and peaks of the diagrams)."""
    L = fe.kin.L
    x0 = el.end_offset_i
    x1 = L - el.end_offset_j
    n = max(2, el.stations)
    xs = np.linspace(x0, x1, n)
    extra = []
    for ld in getattr(fe.el, "loads", []) or []:
        if getattr(ld, "kind", "") in ("point", "distributed"):
            extra += [float(ld.x_a), float(ld.x_b)]
    if extra:
        tol = 1e-6 * max(L, 1.0)
        ex = [x for x in extra if x0 + tol < x < x1 - tol]
        if ex:
            allx = np.sort(np.concatenate([xs, ex]))
            keep = np.concatenate([[True], np.diff(allx) > tol])
            xs = allx[keep]
    return xs


def share_words(share: float) -> str:
    """"66.7 %" of what was asked; never "100 %" for less than the whole."""
    x = 100.0 * share
    return "over 99.9 %" if 99.9 < x < 100.0 and round(x, 1) >= 100.0 else f"{round(x, 1):g} %"


class Results:
    def __init__(self, model: Model, am: AnalysisModel, cases: Dict[str, CaseResult], engine=None):
        self.model = model
        self.am = am
        self.cases = cases
        self.engine = engine
        self.U = model.units
        self._station_cache: Dict[Tuple[str, str], FrameStationForces] = {}

    def in_units(self, model: Model) -> "Results":
        """The same results reported in the units of ``model`` (the analysed model
        converted to other units): the solution is kept in SI, only the output
        changes - as ETABS / SAP2000 keep their results when the units change."""
        out = Results(model, self.am, self.cases, self.engine)
        out.issues = list(getattr(self, "issues", []))
        return out

    # ----------------------------------------------------------------- utils
    @property
    def case_names(self) -> List[str]:
        return list(self.cases)

    def _case(self, name: str) -> CaseResult:
        try:
            return self.cases[name]
        except KeyError:
            raise ModelError("NO_RESULTS", f"No results for case {name!r}; available: {list(self.cases)}")

    def partial(self, name: str) -> Dict[str, str]:
        """(24 Dec 2026, Codex P2-02) {case: how far it came} of the nonlinear cases among ``name`` - a case, or a combination
        and all it is made of - that stopped before their end or went on with nothing left to carry the load.  {}: whole."""
        out, todo, seen = {}, [name], set()
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            co = self.model.load_combinations.get(n)
            if co is not None:
                todo += [i.name for i in co.items]
                continue
            c = self.completion(n)
            if c is not None and c["state"] != "complete":
                out[n] = c["text"]
        return dict(sorted(out.items()))

    def completion(self, case: str) -> Optional[dict]:
        """(25 Dec 2026, Codex P1-02: one source for every window, the status bar and the exports) How a nonlinear case ended; None
        for a case with nothing to say (linear).  "state": "complete", "stopped" or "collapsed"; "cause": its kind - "limit" (a member's
        limit), "collapse", "mechanism", "unstable", "numerical", "undecided"; "why" in words; "share" of what was asked (None: cannot
        be told - never guessed); "reached", "asked" (SI) and their "quantity" ("force", "length", "angle", "time", "" none)."""
        r = self.cases.get(case)
        h = r.history if r is not None and isinstance(getattr(r, "history", None), dict) else {}
        if not h.get("asked"):
            return None
        share, asked, last = self.reached(case), h["asked"], (h.get("steps") or [{}])[-1]
        out = {"case": case, "state": "complete", "cause": "", "why": "", "share": share, "reached": None, "asked": None, "quantity": ""}
        if h.get("failed"):
            from ..engine.nonlinear.monitor import CAUSES, KINDS
            c = (h.get("failure") or {}).get("cause")
            kind = KINDS.get(c, "")
            out.update(state="stopped", cause=CAUSES.get(c, "undecided"), why=kind[:1].lower() + kind[1:])
        elif h.get("no_strength"):
            out.update(state="collapsed", cause="collapse", why="nothing carries the load")
        if h.get("kind") != "NonlinearStatic":
            T = float(asked.get("steps") or 0) * float(asked.get("dt") or 0.0)
            if share is not None:
                out.update(reached=share * T, asked=T, quantity="time")
        elif asked.get("control") == "displacement":
            tr = str(h.get("control_dof") or "UX").upper().startswith("U")
            if last.get("control") is not None:
                out.update(reached=float(last["control"]), asked=float(asked["target"]) * (self.U.factor("length") if tr else 1.0),
                           quantity="length" if tr else "angle")
        elif share is not None and asked.get("resultant") and last.get("base_reaction") is not None:
            # (of the case's own load: asked, its resultant; reached, what of it the base took - the change of the base force)
            on = (h.get("start") or {}).get("base_reaction")
            F = np.asarray(last["base_reaction"], float)[:3] - (0.0 if on is None else np.asarray(on, float)[:3])
            P = float(np.linalg.norm(asked["resultant"]))
            got = float(np.linalg.norm(F))
            # (loads in balance with each other have none; loads on the supports themselves are not in the one: not said then)
            if P > 1e-6 * self.U.factor("force") and abs(got / P - share) < 0.02:
                out.update(reached=got, asked=P, quantity="force")
        if out["state"] == "stopped":
            out["text"] = "stopped early" + (f" at {share_words(share)} of what was asked" if share is not None else
                                             ", how far is not known") + (f" - {out['why']}" if out["why"] else "")
        else:
            out["text"] = "" if out["state"] == "complete" else "collapsed on the way"
        return out

    def reached(self, case: str) -> Optional[float]:
        """How much of what a nonlinear case was asked for it came to (1: all), of its displacement from where it started, its load
        or its time; None when that cannot be told."""
        r = self.cases.get(case)
        h = r.history if r is not None and isinstance(getattr(r, "history", None), dict) else {}
        asked = h.get("asked") or {}
        if h.get("kind") == "NonlinearStatic":
            last = (h.get("steps") or [{}])[-1]
            if asked.get("control") == "displacement":
                k = self.U.factor("length") if str(h.get("control_dof") or "UX").upper().startswith("U") else 1.0
                a, b = float(asked.get("start") or 0.0), float(asked["target"]) * k
                return None if last.get("control") is None or a == b else (float(last["control"]) - a) / (b - a)
            return last.get("lambda")
        T = float(asked.get("steps") or 0) * float(asked.get("dt") or 0.0)
        t = h.get("time")
        if T <= 0 or t is None or not len(t):
            return None
        return float((h.get("failure") or {}).get("time", t[-1]) if h.get("failed") else t[-1]) / T

    def _disp_factor(self) -> np.ndarray:
        L = self.U.factor("length")
        return np.array([1 / L, 1 / L, 1 / L, 1.0, 1.0, 1.0])

    def _force_factor(self) -> np.ndarray:
        F = self.U.factor("force")
        M = self.U.factor("moment")
        return np.array([1 / F, 1 / F, 1 / F, 1 / M, 1 / M, 1 / M])

    def _node_of_point(self, point: str) -> int:
        try:
            return self.am.point_to_node[point]
        except KeyError:
            raise ModelError("UNKNOWN_POINT", f"Point {point!r} is not in the analysis model")

    # ----------------------------------------------------- joint results
    def joint_displacement(self, point: str, case: str) -> np.ndarray:
        """(Ux, Uy, Uz, Rx, Ry, Rz) in model units (max values for envelopes)."""
        env = self.displacement_envelope(case)
        return env.max[self._node_of_point(point)]

    @staticmethod
    def _th_env(r) -> Optional[dict]:
        """The envelope over time of a time-history case (None for other cases)."""
        h = r.history if isinstance(getattr(r, "history", None), dict) else None
        return h.get("envelope") if h is not None and isinstance(h.get("envelope"), dict) else None

    def displacement_envelope(self, case: str) -> Envelope:
        """Joint displacements (model units); a time history: max / min over all its steps."""
        if case in self.model.load_combinations:
            return self._combo_displacements(case)
        r = self._case(case)
        th = self._th_env(r)
        if th is not None and th.get("disp_max") is not None:
            f = self._disp_factor()
            return Envelope(np.asarray(th["disp_max"]) * f, np.asarray(th["disp_min"]) * f)
        d = r.displacements * self._disp_factor()
        return Envelope.symmetric(d) if r.is_envelope else Envelope.single(d)

    def shown_displacements(self, case: str, comps: Sequence[int] = (0, 1, 2)):
        """(D (n_nodes, 6) in SI, bound): the joint displacements a picture or a one-line
        summary of a case shows.  One value: the case's.  An Envelope of cases: at every
        joint the displacement of the item that moves it most (the resultant of ``comps``)
        - components that occur together, never the largest of each component from
        different events.  Any other two-valued case (a spectrum, a time history, a sum
        holding one): the larger of the maximum and minimum of each component, which do
        not occur together - ``bound`` is then True: the resultant is an upper bound."""
        comps = list(comps)
        if not self.two_valued(case):
            return np.array(self.displacement_envelope(case).max, float), False
        combos = self.model.load_combinations
        if case in combos and combo_kind(combos[case].type) == "envelope":
            best, size, bound = None, None, False
            for it in self._combo(case).items:
                D, b = self.shown_displacements(it.name, comps)
                D = D * float(it.scale)
                bound = bound or b
                n = np.linalg.norm(D[:, comps], axis=1)
                if best is None:
                    best, size = D.copy(), n
                else:
                    take = n > size
                    best[take] = D[take]
                    size = np.maximum(size, n)
            return best, bound
        return np.array(self.displacement_envelope(case).governing(), float), True

    def shown_displacement_events(self, case: str, comps: Sequence[int] = (0, 1, 2)):
        """The displacement fields (n_nodes, 6, SI) that :meth:`shown_displacements` chooses
        between, one at a time: the items of an Envelope of cases, each with its scale factor
        (an item that is itself an Envelope: its items); any other case: its one field.  What is
        between two joints - a member's deflected shape - is of one of these, never a blend of
        the two ends' own (R01, QA Recheck-1853)."""
        combos = self.model.load_combinations
        if self.two_valued(case) and case in combos and combo_kind(combos[case].type) == "envelope":
            for it in self._combo(case).items:
                for D in self.shown_displacement_events(it.name, comps):
                    yield D * float(it.scale)
        else:
            yield self.shown_displacements(case, comps)[0]

    def displacement_trace(self, case: str, point: Optional[str] = None, node: Optional[int] = None,
                           comps: Sequence[int] = (0, 1, 2), step: Optional[int] = None) -> dict:
        """Where the displacement a picture of ``case`` gives a joint comes from (P-F,
        2026-12-12) - at ``point`` / mesh ``node``, or (neither given) where the picture's
        value is largest:

        {"case", "node", "point" ("" for a node of the mesh), "xyz" (model units), "value":
         the resultant shown, "components": (UX, UY, UZ) with their signs (model units),
         "kind": what kind of result it is, "bound": True when the components do not occur
         together (the value is then an upper bound of the resultant), "chain": the case and,
         for an envelope, the item that gives this joint its value (down to a load case),
         "scale": the product of the items' scale factors, "time": the time of the largest
         resultant among the steps recorded (None: no history of this node), "at_time": the
         resultant at that time, "steps": for a time history {"extremes": what the extremes
         are of ("all" its steps), "recorded": the number of steps recorded}, "notes": [..]}.
        ``step``: that step of a pushover (0-based; None: its end), told in "chain"."""
        comps = list(comps)
        D, bound = self.shown_displacements(case, comps)
        h = self.cases[case].history if step is not None and case in self.cases else {}
        disps = h.get("displacements") if h.get("kind") == "NonlinearStatic" else None
        if disps is not None and 0 <= step < len(disps):
            D, bound = disps[step], False
        else:
            step = None
        D = np.asarray(D, float)
        size = np.linalg.norm(D[:, comps], axis=1) if len(D) else np.zeros(0)
        if point is not None:
            nid = self._node_of_point(point)
        elif node is not None:
            nid = int(node)
        else:
            if not len(size):
                raise ModelError("NO_RESULTS", f"Case {case!r} has no displacements")
            nid = int(np.argmax(size))
        nd = self.am.nodes[nid]
        out = {"case": case, "node": nid, "point": nd.point or "",
               "xyz": tuple(float(v) / self.U.factor("length") for v in nd.xyz[:3]),
               "value": float(size[nid]), "components": tuple(float(v) for v in D[nid, :3]),
               "bound": bool(bound), "kind": "load case",
               "chain": [case if step is None else f"{case} step {step + 1}"], "scale": 1.0,
               "time": None, "at_time": None, "steps": None, "notes": []}
        combos = self.model.load_combinations
        if case in combos:
            kind = combo_kind(combos[case].type)
            if kind == "envelope":
                best = None
                for it in self._combo(case).items:
                    Di, _b = self.shown_displacements(it.name, comps)
                    n = float(np.linalg.norm(np.asarray(Di, float)[nid, comps] * float(it.scale)))
                    if best is None or n > best[0]:
                        best = (n, it)
                if best is not None:
                    sub = self.displacement_trace(best[1].name, node=nid, comps=comps)
                    out["chain"] = [case] + sub["chain"]
                    out["scale"] = float(best[1].scale) * sub["scale"]
                    for key in ("time", "at_time", "steps"):
                        out[key] = sub[key]
                    out["notes"] = list(sub["notes"])
                    out["kind"] = "envelope: the item that moves this joint most"
                    if sub["at_time"] is not None:
                        out["at_time"] = sub["at_time"] * abs(float(best[1].scale))
            else:
                out["kind"] = {"linearadd": "combination: sum of its items", "absolute": "combination: absolute sum",
                               "srss": "combination: SRSS", "range": "combination: range"}.get(kind, f"combination ({kind})")
                if bound:
                    out["notes"].append("the items' extremes do not occur together")
            return out
        r = self._case(case)
        th = self._th_env(r)
        if th is not None and th.get("disp_max") is not None:
            h = r.history
            out["kind"] = "time history: the largest of each component over time"
            out["steps"] = {"extremes": th.get("steps", "all"), "recorded": int(len(h["time"])) if "time" in h else 0}
            out["notes"].append("the components' extremes do not occur at one time")
            mon = list(h.get("monitor_nodes") or [])
            if nid in mon and "displacements" in h and "time" in h and len(h["time"]):
                U = np.asarray(h["displacements"])[:, mon.index(nid), :] / self.U.factor("length")
                res = np.linalg.norm(U[:, comps], axis=1)
                k = int(np.argmax(res))
                out["time"], out["at_time"] = float(h["time"][k]), float(res[k])
                out["notes"].append("time: of the steps recorded")
            else:
                out["notes"].append("no history recorded for this joint (monitor it for its time)")
        elif r.is_envelope:
            out["kind"] = "response spectrum: combined peaks"
            out["notes"].append("peaks have no sign and do not occur together")
        return out

    def _trace_kind(self, case: str, out: dict, what: str) -> None:
        """What kind of value a picture of ``case`` gives, with its notes (P-F): the words of
        :meth:`displacement_trace` for a quantity that has one value per place (``what``)."""
        combos = self.model.load_combinations
        if case in combos:
            kind = combo_kind(combos[case].type)
            out["kind"] = {"envelope": "envelope: the item that gives this place its value",
                           "linearadd": "combination: sum of its items", "absolute": "combination: absolute sum",
                           "srss": "combination: SRSS", "range": "combination: range"}.get(kind, f"combination ({kind})")
            return
        r = self._case(case)
        th = self._th_env(r)
        if th is not None:
            every = "shell_max" in th if what == "shell" else True
            out["kind"] = "time history: the largest over time" if every else "time history: its last step only"
            out["steps"] = {"extremes": th.get("steps", "all") if every else "the last",
                            "recorded": int(len(r.history["time"])) if "time" in r.history else 0}
        elif r.is_envelope:
            out["kind"] = "response spectrum: combined peak"
            out["notes"].append("a peak has no sign")

    def _trace_chain(self, case: str, value_of, out: dict) -> None:
        """For an envelope combination: down to the item that gives the place its value
        (``value_of(case name)`` -> the signed value there)."""
        combos = self.model.load_combinations
        name, scale, chain = case, 1.0, [case]
        while name in combos and combo_kind(combos[name].type) == "envelope":
            best = None
            for it in self._combo(name).items:
                try:
                    v = abs(float(value_of(it.name)) * float(it.scale))
                except (ModelError, KeyError, IndexError, ValueError):
                    continue
                if best is None or v > best[0]:
                    best = (v, it)
            if best is None:
                break
            name, scale = best[1].name, scale * float(best[1].scale)
            chain.append(name)
        out["chain"], out["scale"] = chain, scale
        if len(chain) > 1:
            sub = {"notes": []}
            self._trace_kind(name, sub, out.get("what", ""))
            if sub.get("steps"):
                out["steps"] = sub["steps"]
            out["notes"] += [f"{name}: {sub['kind']}"] if "kind" in sub and name not in combos else []
            out["notes"].extend(sub["notes"])

    def shell_trace(self, case: str, component: str, areas: Optional[Iterable[str]] = None,
                    average: bool = True) -> dict:
        """Where the contour of shell ``component`` of ``case`` has its largest value, and
        what that value is of (P-F) - the same values the contour is coloured by
        (:meth:`shell_node_values`):

        {"case", "component", "value": with its sign (model units), "quantity": "force" |
         "moment" (per length), "area": the area object, "element", "node", "xyz" (model
         units), "two": the case has a maximum and a minimum (the one of larger size is
         shown), "kind", "chain", "scale", "steps", "notes"}.  ModelError NOT_AVAILABLE when
        the case keeps no shell results."""
        vals, nodes = self.shell_node_values(case, component, average)
        ids, _env = self._shell_stack(case)
        have = set(ids.tolist())
        shells = [se for se in self.am.shells if se.id in have]
        if not len(vals):
            raise ModelError("NOT_AVAILABLE", f"Shell forces of {case!r} are not available: the case keeps none")
        mask = np.ones(len(shells), bool)
        if areas is not None:
            wanted = set(areas)
            mask = np.array([se.object in wanted for se in shells])
            if not mask.any():
                raise ModelError("NOT_AVAILABLE", "None of these areas has shell results")
        size = np.where(mask[:, None], np.abs(vals), -1.0)
        e, k = np.unravel_index(int(np.argmax(size)), size.shape)
        se, nid = shells[int(e)], int(nodes[e, k])
        out = {"what": "shell", "case": case, "component": component, "value": float(vals[e, k]),
               "quantity": "moment" if component.startswith("M") else "force", "area": se.object, "element": int(se.id),
               "node": nid, "xyz": tuple(float(v) / self.U.factor("length") for v in self.am.nodes[nid].xyz[:3]),
               "two": bool(self.two_valued(case)), "kind": "load case", "chain": [case], "scale": 1.0,
               "steps": None, "notes": []}
        self._trace_kind(case, out, "shell")
        if out["two"]:
            out["notes"].append("of its maximum and minimum, the one of larger size")

        def value_of(name):
            v, _n = self.shell_node_values(name, component, average)
            i2, _e2 = self._shell_stack(name)
            kept = set(i2.tolist())
            row = [s2.id for s2 in self.am.shells if s2.id in kept].index(se.id)  # (rows: the mesh's order)
            return v[row, k]
        self._trace_chain(case, value_of, out)
        return out

    def frame_trace(self, case: str, component: str, frames: Optional[Iterable[str]] = None) -> dict:
        """Where the diagram of frame force ``component`` (P V2 V3 T M2 M3) of ``case`` is
        largest among ``frames`` (None: every frame), and what the value is of (P-F):

        {"case", "component", "value": with its sign (model units), "quantity": "force" |
         "moment", "frame", "station" (from end I, model units), "length" of the frame's
         stations, "two", "kind", "chain", "scale", "steps", "notes"}."""
        j = FORCE_LABELS.index(component)
        best = None
        for name in (list(frames) if frames is not None else list(self.model.frames)):
            try:
                ff = self.frame_forces(name, case)
            except (ModelError, KeyError):
                continue
            if not len(ff.station):
                continue
            cols = [ff.forces[:, j]] + ([ff.forces_min[:, j]] if ff.forces_min is not None else [])
            for col in cols:
                i = int(np.argmax(np.abs(col)))
                if best is None or abs(col[i]) > abs(best[0]):
                    best = (float(col[i]), name, float(ff.station[i]), float(ff.station[-1] - ff.station[0]),
                            i, ff.station)
        if best is None:
            raise ModelError("NOT_AVAILABLE", f"Frame forces of {case!r} are not available")
        value, name, station, length, index, stations = best
        # At a point load or a cut the same station occurs on both sides.
        # Keep the occurrence, not just the distance from end I.
        coincident = np.flatnonzero(np.asarray(stations) == station)
        occurrence = int(np.count_nonzero(coincident < index))
        out = {"what": "frame", "case": case, "component": component, "value": value,
               "quantity": "moment" if component in ("T", "M2", "M3") else "force", "frame": name,
               "station": station, "length": length, "two": bool(self.two_valued(case)), "kind": "load case",
               "chain": [case], "scale": 1.0, "steps": None, "notes": []}
        self._trace_kind(case, out, "frame")
        if out["two"]:
            out["notes"].append("of its maximum and minimum, the one of larger size")

        if len(coincident) > 1:
            out["notes"].append(f"At this station: value {occurrence + 1} of {len(coincident)} from Start")

        def value_of(item):
            ff = self.frame_forces(name, item)
            same = np.flatnonzero(np.asarray(ff.station) == station)
            if len(same) == len(coincident):
                i = int(same[occurrence])
            elif len(same) == 1:
                i = int(same[0])
            else:
                raise ValueError("Ambiguous or missing station in envelope item")
            cols = [ff.forces[i, j]] + ([ff.forces_min[i, j]] if ff.forces_min is not None else [])
            return max(cols, key=abs)
        self._trace_chain(case, value_of, out)
        return out

    def joint_displacements(self, case: str, points: Optional[Iterable[str]] = None) -> List[dict]:
        env = self.displacement_envelope(case)
        rows = []
        names = points if points is not None else list(self.model.points)
        two = self.two_valued(case)  # (Min columns: by the case, the same in every table of it)
        for p in names:
            nid = self._node_of_point(p)
            rows.append(envelope_row({"Point": p, "Story": self.model.points[p].story, "OutputCase": case},
                                     DOF_LABELS, env.max[nid], env.min[nid], two))
        return rows

    def reaction_envelope(self, case: str) -> Dict[int, Envelope]:
        if case in self.model.load_combinations:
            return self._combo_reactions(case)
        r = self._case(case)
        ff = self._force_factor()
        out = {}
        th = self._th_env(r)
        if th is not None and th.get("react_max") is not None:  # max / min over all steps
            for nid, vmax in th["react_max"].items():
                out[nid] = Envelope(np.asarray(vmax) * ff, np.asarray(th["react_min"][nid]) * ff)
            return out
        for nid, vec in r.reactions.items():
            v = vec * ff
            out[nid] = Envelope.symmetric(v) if r.is_envelope else Envelope.single(v)
        return out

    def joint_reaction(self, point: str, case: str) -> np.ndarray:
        env = self.reaction_envelope(case)
        nid = self._node_of_point(point)
        return env[nid].max if nid in env else np.zeros(6)

    def joint_reactions(self, case: str) -> List[dict]:
        env = self.reaction_envelope(case)
        rows = []
        two = self.two_valued(case)
        for nid, e in sorted(env.items()):
            node = self.am.nodes[nid]
            rows.append(envelope_row({"Point": node.point, "Story": node.story, "OutputCase": case},
                                     REACTION_LABELS, e.max, e.min, two))
        return rows

    def base_reaction_rows(self, case: str) -> List[dict]:
        """The Base reactions table: the six components about the global origin - one row
        ("Value"), or the two extremes of a two-valued case ("Max", "Min")."""
        env = self.base_reaction_envelope(case)
        mx, mn = np.asarray(env.max, float), np.asarray(env.min, float)
        if not self.two_valued(case):
            return [envelope_row({"Case": case, "Step": "Value"}, REACTION_LABELS, mx, mn, False)]
        return [envelope_row({"Case": case, "Step": "Max"}, REACTION_LABELS, mx, mn, False),
                envelope_row({"Case": case, "Step": "Min"}, REACTION_LABELS, mn, mn, False)]

    def base_reactions(self, case: str) -> np.ndarray:
        """Sum of support reactions (FX, FY, FZ) in model units (the max of an envelope).
        Spectrum cases: the modal base totals are combined (CQC/SRSS...), as in ETABS;
        combinations combine the base totals of their cases (never the sum of the
        separately combined support maxima)."""
        return self.base_reaction_envelope(case).max[:3]

    def base_reaction_envelope(self, case: str) -> Envelope:
        """Base resultant (FX, FY, FZ, MX, MY, MZ about the global origin), model units:
        supports, springs, grounded links and distributed supports."""
        if case in self.model.load_combinations:
            return self._combine(self._combo(case), self.base_reaction_envelope)
        r = self._case(case)
        ff = self._force_factor()
        if getattr(r, "spectrum_base", None) is not None:
            return Envelope.symmetric(r.spectrum_base * ff)
        h = r.history if isinstance(r.history, dict) else None
        th = self._th_env(r)
        if th is not None and th.get("base_max") is not None:  # peaks over every step (not only saved ones)
            return Envelope(np.asarray(th["base_max"], float) * ff, np.asarray(th["base_min"], float) * ff)
        if h is not None and "base_reaction" in h and "envelope" in h:  # time history: peaks over time
            br = np.asarray(h["base_reaction"], float)
            return Envelope(br.max(axis=0) * ff, br.min(axis=0) * ff)
        tot = np.zeros(6)
        for nid, rv in r.reactions.items():
            x = np.asarray(self.am.nodes[nid].xyz, float)
            tot[:3] += rv[:3]
            tot[3:] += rv[3:] + np.cross(x, rv[:3])
        if getattr(r, "distributed_reaction", None) is not None:
            tot += r.distributed_reaction
        v = tot * ff
        return Envelope.symmetric(v) if r.is_envelope else Envelope.single(v)

    def _distributed_reaction(self, case: str) -> Optional[Envelope]:
        """Reaction of distributed supports (frame foundations), model units."""
        if case in self.model.load_combinations:
            combo = self._combo(case)
            parts = {it.name: self._distributed_reaction(it.name) for it in combo.items}
            if all(v is None for v in parts.values()):
                return None
            return self._combine(combo, lambda n: parts[n] or Envelope.single(np.zeros(6)))
        r = self.cases.get(case)
        if r is None or getattr(r, "distributed_reaction", None) is None:
            return None
        v = r.distributed_reaction * self._force_factor()
        return Envelope.symmetric(v) if r.is_envelope else Envelope.single(v)

    # ------------------------------------------------------ frame results
    def _object_stations(self, frame: str) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        """For each element of the object: (element id, x along element (SI),
        x along object (SI)) at the output stations.  Stations exclude the
        end offsets (CSI convention)."""
        elems = self._object_elements(frame)
        L_obj = self._object_length(frame)
        out = []
        for eid in elems:
            el = self.am.frames[eid]
            fe = self.engine.asm.frames[eid]
            xs = element_stations(fe, el)
            x_obj = el.rel_start * L_obj + xs
            out.append((eid, xs, x_obj))
        return out

    def _object_length(self, frame: str) -> float:
        """Length (SI) of a frame object from its first analysis element."""
        for eid in self.am.object_to_frames.get(frame, []):
            el = self.am.frames[eid]
            return self.engine.asm.frames[eid].kin.L / max(el.rel_end - el.rel_start, 1e-12)
        return 0.0

    def _object_elements(self, frame: str) -> List[int]:
        """The analysis elements of a frame object that carry its forces, in order."""
        elems = self.am.object_to_frames.get(frame, [])
        # a beam piece inside a column's cross-section, where the slab is tied to
        # the column as a rigid body, does not deform: its forces would read zero.
        # Like an end offset, it gets no output stations (the results start at the face)
        body_of = getattr(self, "_body_of", None)
        if body_of is None:
            body_of = self._body_of = {}
            for k, b in enumerate(getattr(self.am, "bodies", []) or []):
                body_of[b.master] = k
                for n in b.nodes:
                    body_of[n] = k
        if body_of:
            inside = [eid for eid in elems
                      if body_of.get(self.am.frames[eid].node_i, -1) == body_of.get(self.am.frames[eid].node_j, -2)]
            if inside and len(inside) < len(elems):
                elems = [e for e in elems if e not in inside]
        return list(elems)

    def frame_forces(self, frame: str, case: str) -> FrameStationForces:
        """Internal forces P V2 V3 T M2 M3 at the output stations of a frame
        object (model units, CSI sign convention)."""
        key = (frame, case)
        if key in self._station_cache:
            return self._station_cache[key]
        if frame not in self.model.frames:
            raise ModelError("UNKNOWN_FRAME", f"Frame {frame!r} is not defined")
        if case in self.model.load_combinations:
            res = self._combo_frame_forces(frame, case)
        else:
            r = self._case(case)
            stations, forces, forces_min = [], [], []
            th = self._th_env(r)
            th_st = th.get("stations") if th is not None else None
            for eid, xs, x_obj in self._object_stations(frame):
                fe = self.engine.asm.frames[eid]
                if th_st is not None and eid in th_st:  # time history: max / min over all steps
                    xr, fmx, fmn = th_st[eid]
                    forces.append(np.array([np.interp(xs, xr, fmx[:, j]) for j in range(6)]).T)
                    forces_min.append(np.array([np.interp(xs, xr, fmn[:, j]) for j in range(6)]).T)
                elif r.is_envelope and r.modal_displacements is not None:
                    # combine station forces mode by mode and direction by direction
                    f = self._rs_station_forces(r, fe, xs)
                    forces.append(f)
                    forces_min.append(-f)
                else:
                    d = self.engine.asm._element_dofs(fe.el.nodes)
                    u = r.displacements.reshape(-1)[d]
                    f = fe.internal_forces(u, r.frame_loads.get(eid, []), xs, _exact_end(r, eid), _geo(r, eid))
                    forces.append(f)
                    forces_min.append(f)  # (one value: its own minimum)
                stations.append(x_obj)
            st = np.concatenate(stations) / self.U.factor("length")
            ff = self._force_factor()
            F = np.concatenate(forces) * ff
            # a minimum beside the maximum for a two-valued case - every element of it, or none
            Fmin = np.concatenate(forces_min) * ff if self.two_valued(case) else None
            res = FrameStationForces(frame, case, st, F, Fmin)
        self._station_cache[key] = res
        return res

    def frame_forces_at(self, frame: str, case: str, stations: Sequence[float]) -> FrameStationForces:
        """Internal forces at arbitrary distances from end I of the object
        (model length units).  Envelope cases are evaluated mode by mode at
        each station (as ETABS does), so no interpolation of envelopes occurs.
        Points inside an end offset (or a column's rigid zone) are evaluated at its
        face; at a joint between two elements: the element that ends there."""
        if frame not in self.model.frames:
            raise ModelError("UNKNOWN_FRAME", f"Frame {frame!r} is not defined")
        if case in self.model.load_combinations:
            combo = self._combo(case)

            def getter(n):
                st = self.frame_forces_at(frame, n, stations)
                return Envelope.single(st.forces) if st.forces_min is None else Envelope(st.forces, st.forces_min)

            env = self._combine(combo, getter)
            return FrameStationForces(frame, case, np.asarray(stations, float), env.max,
                                      env.min if self.two_valued(case) else None)
        r = self._case(case)
        Lf = self.U.factor("length")
        # (the elements that carry the forces: a place inside a column's rigid zone reads the
        # face, as the stations of frame_forces start there - never the zero of the rigid piece)
        elems = self._object_elements(frame)
        spans = []
        L_obj = self._object_length(frame)
        for eid in elems:
            el = self.am.frames[eid]
            fe = self.engine.asm.frames[eid]
            spans.append((el.rel_start * L_obj, el.rel_end * L_obj, eid, fe, el))
        ff = self._force_factor()
        th = self._th_env(r)
        th_st = th.get("stations") if th is not None else None
        out = np.zeros((len(stations), 6))
        out_min = np.zeros((len(stations), 6)) if self.two_valued(case) else None
        for k, x in enumerate(stations):
            xs = float(x) * Lf
            for a, b, eid, fe, el in spans:
                if xs <= b + 1e-9 or (a, b) == spans[-1][:2]:
                    xl = min(max(xs - a, el.end_offset_i), fe.kin.L - el.end_offset_j)
                    if th_st is not None and eid in th_st:  # time history: between its output stations
                        xr, fmx, fmn = th_st[eid]
                        out[k] = np.array([np.interp(xl, xr, fmx[:, j]) for j in range(6)]) * ff
                        out_min[k] = np.array([np.interp(xl, xr, fmn[:, j]) for j in range(6)]) * ff
                    elif r.is_envelope and r.modal_displacements is not None:
                        f = self._rs_station_forces(r, fe, np.array([xl]))[0]
                        out[k] = f * ff
                        out_min[k] = -f * ff
                    else:
                        d = self.engine.asm._element_dofs(fe.el.nodes)
                        u = r.displacements.reshape(-1)[d]
                        out[k] = fe.internal_forces(u, r.frame_loads.get(eid, []), np.array([xl]),
                                                    _exact_end(r, eid), _geo(r, eid))[0] * ff
                        if out_min is not None:
                            out_min[k] = out[k]
                    break
        return FrameStationForces(frame, case, np.asarray(stations, float), out, out_min)

    def _rs_combine(self, r: CaseResult, value_of_u, values_of_sets=None) -> np.ndarray:
        """Spectrum combination of a quantity that is linear in the displacements: the
        quantity of every signed mode / direction is combined (modal rule with the rigid
        part, then the directional rule), and the accidental-torsion response added.
        ``value_of_u(u_full SI) -> array``.  Never the difference of combined values.
        ``values_of_sets((k, n_full)) -> (k, ...)``: the same quantity for several
        displacement vectors at once (all the modes of a direction), where that is cheaper."""
        if values_of_sets is not None:
            def value_of_u(u):
                return values_of_sets(np.asarray(u, float).reshape(1, -1))[0]
        from ..engine.solvers import _combine_directions, _correlation, _combine_modes, _rigid_fractions
        case = self.model.load_cases[r.case]
        omega = r.modal.omega
        rho = _correlation(omega, case.damping, case.modal_combination)
        alpha = _rigid_fractions(omega, case)
        per_dir = []
        for u_modes in r.modal_displacements:  # (n_modes, n_nodes, 6)
            if values_of_sets is not None:
                vals = np.asarray(values_of_sets(np.asarray(u_modes, float).reshape(u_modes.shape[0], -1)))
            else:
                vals = np.array([value_of_u(u_modes[n].reshape(-1)) for n in range(u_modes.shape[0])])
            if alpha is None:
                per_dir.append(_combine_modes(vals, rho))
            else:
                a = alpha.reshape((-1,) + (1,) * (vals.ndim - 1))
                per = _combine_modes(vals * np.sqrt(1.0 - a * a), rho)
                rig = np.abs(np.sum(vals * a, axis=0))
                per_dir.append(np.sqrt(per * per + rig * rig))
        out = _combine_directions(per_dir, case)
        extra = getattr(r, "static_addition", None)
        if extra is not None:
            out = out + np.abs(value_of_u(np.asarray(extra).reshape(-1)))
        return out

    def _rs_station_forces(self, r: CaseResult, fe, xs: np.ndarray) -> np.ndarray:
        d = self.engine.asm._element_dofs(fe.el.nodes)
        # modes on the stiffness of a P-Delta case: a member at its tension / compression
        # limit there has no axial stiffness - no axial force in the modes
        case = self.model.load_cases.get(r.case)
        sf = getattr(self.model.load_cases.get(getattr(case, "modal_case", None)), "stiffness_from", None)
        if sf and fe.el.id in (getattr(self.engine, "_pdelta_slack", {}) or {}).get(sf, ()):
            def val(u):
                f = fe.internal_forces(u[d], [], xs, geo=_geo(r, fe.el.id)).copy()
                f[:, 0] = 0.0
                return f
            return self._rs_combine(r, val)
        return self._rs_combine(r, lambda u: fe.internal_forces(u[d], [], xs, geo=_geo(r, fe.el.id)))

    def frame_end_forces(self, frame: str, case: str) -> np.ndarray:
        """Forces at the two ends of the object (first element I, last element J)
        in local axes [P V2 V3 T M2 M3] x 2, model units, CSI sign convention."""
        st = self.frame_forces(frame, case)
        return np.vstack([st.forces[0], st.forces[-1]])

    # --------------------------------------------------------- nonlinear
    def _hist(self, case: str) -> dict:
        r = self._case(case)
        if not r.history:
            raise ModelError("NOT_NONLINEAR", f"Case {case!r} has no step / time history")
        return r.history

    # (24 Dec 2026, Codex X1 / X2) the control directions, and the resultant at the base that goes with each
    _DIRECTIONS = {"UX": "FX", "UY": "FY", "UZ": "FZ", "RX": "MX", "RY": "MY", "RZ": "MZ"}

    def _direction(self, name) -> str:
        """"FX" ... "MZ" of a control direction or a force name; an error for any other (never another direction for it)."""
        n = str(name or "").upper()
        n = self._DIRECTIONS.get(n, n)
        if n not in self._DIRECTIONS.values():
            raise ModelError("DIRECTION", f"{name!r}: a direction is one of UX, UY, UZ, RX, RY, RZ, or a force FX, FY, FZ, MX, MY, MZ")
        return n

    def _about(self, about):
        """The point moments are taken about, SI: None - the global origin; a joint's name; (x, y, z) in model units."""
        if about is None:
            return np.zeros(3)
        if isinstance(about, str):
            pt = self.model.points.get(about)
            if pt is None:
                raise ModelError("UNKNOWN_POINT", f"Point {about!r} is not in the model")
            about = (pt.x, pt.y, pt.z)
        return np.asarray(about, float) * self.U.factor("length")

    def pushover_axes(self, case: str, direction: str = "auto") -> dict:
        """What the curve of :meth:`pushover_curve` is of: "control" (UX ... RZ) and "joint", "quantity" of the control
        ("length" or "angle") and its "unit"; "force" (FX ... MZ), its "force_quantity" ("force" or "moment") and "force_unit"."""
        h = self._hist(case)
        dof = str(h.get("control_dof") or "UX").upper()
        self._direction(dof)
        f = self._direction(dof if direction == "auto" else direction)
        lin, q = dof.startswith("U"), "force" if f.startswith("F") else "moment"
        return {"control": dof, "joint": h.get("monitored_point"), "quantity": "length" if lin else "angle",
                "unit": self.U.length if lin else "rad", "force": f, "force_quantity": q, "force_unit": self.U.label(q)}

    def pushover_curve(self, case: str, direction: str = "auto", about=None, response: str = "total") -> List[dict]:
        """The curve of a nonlinear static case, one row per state, signed, model units (CSI "Pushover Curve" table).

        "Step" 0 is the state the case starts from - at rest, or the end of the case it goes on from, read along this case's own
        control direction.  "Displacement": of the control joint in the control direction (a rotation control: the rotation, rad).
        "BaseForce": the load at the base in ``direction`` ("auto": the one of the control - UX: FX ... RZ: MZ), the reaction
        with its sign changed.  "FX" ... "MZ": the reactions; moments about ``about`` (None: the global origin; a joint; a
        point).  ``response``: "total", or "increment" - each value less the one at step 0.  Then the number of hinges in each
        state / performance range."""
        if response not in ("total", "increment"):
            raise ModelError("RESPONSE", f"{response!r}: total or increment")
        h, ax = self._hist(case), self.pushover_axes(case, direction)
        fF, fM = self.U.factor("force"), self.U.factor("moment")
        kc = self.U.factor("length") if ax["quantity"] == "length" else 1.0
        c, f = self._about(about), ax["force"]
        start = h.get("start")
        if start is None and not getattr(self.model.load_cases.get(case), "initial_case", None):
            start = {"step": 0, "lambda": 0.0, "control": 0.0, "base_reaction": np.zeros(6), "hinges": []}
        rows = []
        for st in ([start] if start is not None else []) + list(h["steps"]):
            br = np.asarray(st["base_reaction"], float).copy()
            br[3:] -= np.cross(c, br[:3])
            got = dict(zip(("FX", "FY", "FZ", "MX", "MY", "MZ"), (br / np.repeat((fF, fM), 3)).tolist()))
            rows.append({"Step": st["step"], "LoadFactor": st["lambda"],
                         "Displacement": None if st["control"] is None else st["control"] / kc, "BaseForce": -got[f], **got})
        if response == "increment" and rows:
            first = dict(rows[0])
            for row in rows:
                for k in ("Displacement", "BaseForce", "FX", "FY", "FZ", "MX", "MY", "MZ"):
                    if row[k] is not None:
                        row[k] -= first[k]
        for row, st in zip(rows, ([start] if start is not None else []) + list(h["steps"])):
            counts = {}
            for hg in st["hinges"]:
                counts[hg["state"] or "n/a"] = counts.get(hg["state"] or "n/a", 0) + 1
                if hg["performance"]:
                    counts[hg["performance"]] = counts.get(hg["performance"], 0) + 1
            row.update(counts)
        return rows

    def frame_end_forces_at(self, frame: str, case: str, step: int = -1) -> Optional[np.ndarray]:
        """(21 Dec 2026) the forces at the two ends of a frame object at a step of a nonlinear static
        case, as :meth:`frame_end_forces` gives them for its last state: [P V2 V3 T M2 M3] at the
        first and the last output station (the faces: end offsets excluded), model units, CSI sign
        convention - from the element end forces stored at the step with the case's own member
        loads (a pushover pattern of member loads is taken at its final scale); None when the step
        has none (the case saved one state)."""
        h = self._hist(case)
        st = h["steps"][step] if h.get("steps") else None
        ef = st.get("end_forces") if st else None
        if ef is None:
            return None
        r = self._case(case)
        objs = self._object_stations(frame)
        if not objs:
            return None
        disp = h.get("displacements")
        out = []
        for (eid, xs, _xo), x in ((objs[0], 0), (objs[-1], -1)):
            fe = self.engine.asm.frames[eid]
            d = self.engine.asm._element_dofs(fe.el.nodes)
            u = (np.asarray(disp[step]).reshape(-1) if disp is not None else r.displacements.reshape(-1))[d]
            f = fe.internal_forces(u, r.frame_loads.get(eid, []), xs, np.asarray(ef[eid], float), _geo(r, eid))
            out.append(np.asarray(f)[x])
        return np.vstack(out) * self._force_factor()

    def _hinge_names(self) -> dict:
        """{(element, end, property): [place]} of the model analysed (hinge_place)."""
        c = self.__dict__.get("_hinge_name_cache")
        if c is None:
            from ..engine.nonlinear.hinge_place import result_names
            try:
                c = result_names(self.model, self.am)
            except Exception:  # (no names: the rows keep the rest)
                c = {}
            self._hinge_name_cache = c
        return c

    def hinge_results(self, case: str, step: int = -1) -> List[dict]:
        """Hinge deformations / forces / states of a nonlinear case (model units).
        ``step``: pushover step (0 the first after the start, -1 the last); time histories report the forces and deformations at
        the end, the maximum and minimum deformations and the worst state, performance level and
        demand / capacity over the record (23 Dec 2026; before: those at the end of it)."""
        h = self._hist(case)
        hs = h["steps"][step]["hinges"] if h.get("kind") == "NonlinearStatic" else [
            dict(x, state=x["worst"][0], performance=x["worst"][1], **({"share": x["peak_share"]} if "peak_share" in x else {}))
            if "worst" in x else x for x in h.get("hinges", [])]
        out = []
        names = self._hinge_names()
        used: Dict[tuple, int] = {}
        for x in hs:
            el = self.am.frames[x["element"]]
            fq = "force" if x["dof"] in ("P", "V2", "V3") else "moment"
            dq = self.U.factor("length") if x["dof"] in ("P", "V2", "V3") else 1.0
            extra = {}
            if x["dof"] in ("PMM", "FPM3"):
                extra = {"P": x["P"] / self.U.factor("force"), "M2": x["M2"] / self.U.factor("moment"),
                         "M3": x["M3"] / self.U.factor("moment"), "R2": x["R2"], "R3": x["R3"],
                         "HingeLength": x.get("lp", 0.0) / self.U.factor("length")}
            elif x.get("interacting"):  # (23 Dec 2026) an interacting P-M hinge: its forces and deformations
                extra = {"P": x["P"] / self.U.factor("force"), "M2": x["M2"] / self.U.factor("moment"),
                         "M3": x["M3"] / self.U.factor("moment"), "R2": x["R2"], "R3": x["R3"],
                         "U1": x["U1"] / self.U.factor("length"), "U1Plastic": x["U1p"] / self.U.factor("length"),
                         "Angle": x["angle"], "SizeFactor": x["size"]}
                if "V2" in x:  # (22 Dec 2026) the member's shears at the hinge and |V|, their resultant
                    v2, v3 = x["V2"] / self.U.factor("force"), x["V3"] / self.U.factor("force")
                    extra.update({"V2": v2, "V3": v3, "V": float(np.hypot(v2, v3))})
                if x.get("demand"):  # (parametric) what the performance level is judged by at this step
                    d = x["demand"]
                    extra.update({"PlasticNorm": d["norm"], "IO": d["caps"][0], "LS": d["caps"][1], "CP": d["caps"][2],
                                  "ShareP": d["share_p"], "ZoneP": d["zone_p"], "ShareV": d["share_v"],
                                  "ZoneV": d["zone_v"]})
            elif "pm_ratio" in x:  # (21 Dec 2026) a P-M hinge: the axial force (tension +) and My(P)/My_ref
                extra = {"P": x["pm_axial"] / self.U.factor("force"), "MyRatio": x["pm_ratio"],
                         "AxialLimit": x.get("pm_beyond", False)}
            if "share" in x:  # (23 Dec 2026) force controlled: the share of its strength
                extra["Demand/Capacity"] = x["share"]
                # (23 Dec 2026, Codex P1-02) whether it still carries: apart from State (its curve) and Status (IO, LS, CP)
                extra["Strength"] = "Lost" if x["state"] == ">E" else "Exceeded, carries" if x["share"] > 1.0 + 1e-6 else "Holds"
            # (22 Dec 2026) the generated name (frame + H + number, as ETABS) and the place along the member
            key = (x["element"], x["end"], x["name"])
            k = used.get(key, 0)
            used[key] = k + 1
            ts = names.get(key) or []
            t = ts[min(k, len(ts) - 1)] if ts else None
            place = {} if t is None else {"Name": t["name"], "RelDist": t["rd"],
                                          "Distance": t["x"] / self.U.factor("length"),
                                          "Span": t["length"] / self.U.factor("length"),
                                          "Location": t["location"]}
            if x.get("pcl") and x["dof"] not in ("P", "V2", "V3", "T"):
                # (22 Dec 2026) a steel column's flexural hinge: P/PCL (compression +) - ASCE 41-13 9.4.2.4.3
                # item 2: 50 % of PCL or more at the target displacement, force controlled (Table 9-6 note b)
                r = max(0.0, -float(x.get("member_axial", 0.0))) / x["pcl"]
                extra.update({"PCL": x["pcl"] / self.U.factor("force"), "P/PCL": r, "PCL_K": x.get("pcl_k", 1.0),
                              "ForceControlled": r >= 0.5 * (1.0 - 1e-6)})  # (P to the equilibrium tolerance)
            out.append({"Frame": el.object, "Element": x["element"], "Hinge": x["name"], "DOF": x["dof"],
                        "End": x["end"], **place, "Deformation": x["deformation"] / dq,
                        "PlasticDeformation": x["plastic_deformation"] / dq,
                        "Force": x["force"] / self.U.factor(fq), "State": x["state"], "Performance": x["performance"],
                        "MaxDeformation": x["max_deformation"] / dq, "MinDeformation": x["min_deformation"] / dq,
                        **extra})
        return out

    def hinge_fibers(self, case: str) -> List[dict]:
        """(23 Dec 2026) The fibers of the case's fiber hinges at its last step (model units, tension +): where, how large and what
        each takes.  [] when it has none (or they were not kept)."""
        L, f = self.U.factor("length"), self.U.factor("stress")
        names, out, last = self._hinge_names(), [], {}
        for g in self._hist(case).get("fibers") or []:
            at = (g["element"], g["end"], g["name"])
            n0 = last.get(at, 0)  # (numbered through the hinge, not material by material)
            last[at] = n0 + len(g["rows"])
            ts = names.get((g["element"], g["end"], g["name"])) or [{"name": ""}]
            for k, (y, z, a, eps, sig) in enumerate(np.asarray(g["rows"], float).tolist(), n0 + 1):
                out.append({"Frame": self.am.frames[g["element"]].object, "Name": ts[0]["name"], "Hinge": g["name"], "End": g["end"],
                            "Material": g["material"], "Fiber": k, "Coord2": y / L, "Coord3": z / L, "Area": a / L ** 2,
                            "Strain": eps, "Stress": sig / f})
        return out

    def hinge_loop(self, case: str, index: int):
        """(23 Dec 2026) (times s, deformations, forces) of a hinge over a time history, at its saved steps (model units);
        ``index``: its place in ``hinge_results``.  None when they were not kept."""
        h = self._hist(case)
        a = h.get("hinge_loops")
        if a is None or not 0 <= index < np.shape(a)[1]:
            return None
        trans = h["hinges"][index]["dof"] in ("P", "V2", "V3")
        return (np.asarray(h["time"], float), np.asarray(a[:, index, 0], float) / (self.U.factor("length") if trans else 1.0),
                np.asarray(a[:, index, 1], float) / self.U.factor("force" if trans else "moment"))

    def wall_hinge_results(self, case: str, step: int = -1) -> List[dict]:
        """(22 Dec 2026) Wall hinges of a nonlinear case, one row per wall: the vertical strains of its
        elements (tension +) now and the largest reached since the start, and the state - "Bars
        yielded" once a bar strain passed fy / Es, "Concrete past peak" once a compression strain
        passed the strain of the concrete's peak stress, else "Elastic".  ``step``: pushover step
        (1-based, -1 = last); a time history: its end, with the peaks over the record.  (No
        acceptance level yet: ASCE 41-17 Table 10-19 gives plastic hinge rotations - pending.)"""
        h = self._hist(case)
        ws = h["steps"][step].get("walls", []) if h.get("kind") == "NonlinearStatic" else h.get("walls", [])
        rows: Dict[str, dict] = {}
        fiber = []
        for x in ws:
            if x.get("kind") == "Fiber":
                fiber.append(self._fiber_wall_row(x))
                continue
            if x.get("kind") == "PM3":
                fiber.append(self._pm_wall_row(x))
                continue
            r = rows.setdefault(x["wall"], {"Wall": x["wall"], "Elements": 0, "MaxStrain": -np.inf,
                                            "MinStrain": np.inf, "PeakTension": 0.0, "PeakCompression": 0.0,
                                            "YieldStrain": x["eps_y"], "PeakStressStrain": x["eps_c0"]})
            r["Elements"] += 1
            r["MaxStrain"] = max(r["MaxStrain"], x["e_max"])
            r["MinStrain"] = min(r["MinStrain"], x["e_min"])
            r["PeakTension"] = max(r["PeakTension"], x["peak_max"])
            r["PeakCompression"] = min(r["PeakCompression"], x["peak_min"])
        out = []
        for r in rows.values():
            ey, ec = r["YieldStrain"], r["PeakStressStrain"]
            yielded = ey is not None and r["PeakTension"] > ey
            crushed = ec is not None and -r["PeakCompression"] > ec
            r["State"] = ("Bars yielded, concrete past peak" if yielded and crushed else "Bars yielded" if yielded
                          else "Concrete past peak" if crushed else "Elastic")
            r["Kind"] = "Layered"
            out.append(r)
        return fiber + out

    def _fiber_wall_row(self, x: dict) -> dict:
        """(22 Dec 2026) A fiber wall hinge (wall.WallFrame): forces, plastic rotations at the bottom
        and top hinge regions, strains, and ASCE 41-17 Table 10-19 (i) - the criteria for the wall's
        axial and shear ratios and boundary, and the range of the larger plastic rotation now
        ("Status") and of the largest reached ("PeakStatus")."""
        from ..design import hinges_walls41 as W
        U = self.U
        P = -x["N"]  # (compression +)
        tp = max(abs(x.get("theta_p_i", 0.0)), abs(x.get("theta_p_j", 0.0)))
        pk = x.get("peak") or {}
        tpk = max(pk.get("theta_p_i", 0.0), pk.get("theta_p_j", 0.0), tp)
        end = "i" if abs(x.get("theta_p_i", 0.0)) >= abs(x.get("theta_p_j", 0.0)) else "j"
        axial, shear = W.ratios_si(x.get(f"As_t_{end}", 0.0), x.get(f"As_c_{end}", 0.0), x["fy"], P, x["t"], x["lw"],
                                   x["fc"], x["V"])
        crit = W.table_10_19(axial, shear, x.get("boundary") or "Not confined")
        ey, ec = x.get("eps_y"), x.get("eps_c0")
        emax = max(x["e_max"], pk.get("e_max", 0.0))
        emin = min(x["e_min"], pk.get("e_min", 0.0))
        yielded = ey is not None and emax > ey
        crushed = ec is not None and -emin > ec
        return {"Wall": x["wall"], "Kind": "Fiber", "Elements": 1, "P": P / U.factor("force"),
                "MBottom": -x["Mi"] / U.factor("moment"), "MTop": x["Mj"] / U.factor("moment"),
                "V": x["V"] / U.factor("force"), "ThetaPBottom": x.get("theta_p_i", 0.0),
                "ThetaPTop": x.get("theta_p_j", 0.0), "PeakThetaP": tpk,
                "MaxStrain": x["e_max"], "MinStrain": x["e_min"], "PeakTension": emax, "PeakCompression": emin,
                "YieldStrain": ey, "PeakStressStrain": ec, "AxialRatio": axial, "ShearRatio": shear,
                "Criteria": dict(zip(("a", "b", "c", "IO", "LS", "CP"), crit)),
                "Status": W.level(tp, crit), "PeakStatus": W.level(tpk, crit),
                "HingeLength": (x.get("lp") or 0.0) / U.factor("length"),
                "State": ("Bars yielded, concrete past peak" if yielded and crushed else "Bars yielded" if yielded
                          else "Concrete past peak" if crushed else "Elastic")}

    _RANGES = ("<IO", "IO to LS", "LS to CP", ">CP")
    _STATES = ("A to B", "B to C", "C to D", "D to E", ">E")

    def _pm_wall_row(self, x: dict) -> dict:
        """(22 Dec 2026) A P-M3 wall hinge (wall.WallPMFrame): forces, the plastic rotations of the
        hinges at the bottom and top, their state on the curve, and the range of ASCE 41-17 Table
        10-19 (i) now ("Status") and of the largest reached ("PeakStatus") - the criteria and the
        ratios those the hinges were made with (the axial force at the start of the case)."""
        U = self.U
        u = x.get("used") or {}

        def worst(vals, order):
            vals = [v for v in vals if v in order]
            return max(vals, key=order.index) if vals else ""
        tpi, tpj = x.get("theta_p_i", 0.0), x.get("theta_p_j", 0.0)
        crit = u.get("criteria+") or ()
        return {"Wall": x["wall"], "Kind": "P-M3", "Elements": 1, "P": -x["N"] / U.factor("force"),
                "MBottom": -x["Mi"] / U.factor("moment"), "MTop": x["Mj"] / U.factor("moment"),
                "V": x["V"] / U.factor("force"), "ThetaPBottom": tpi, "ThetaPTop": tpj,
                "PeakThetaP": max(x.get("peak_theta_p_i", 0.0), x.get("peak_theta_p_j", 0.0), abs(tpi), abs(tpj)),
                "AxialRatio": u.get("axial+"), "ShearRatio": u.get("shear+"),
                "Criteria": dict(zip(("a", "b", "c", "IO", "LS", "CP"), crit)),
                "CriteriaNeg": dict(zip(("a", "b", "c", "IO", "LS", "CP"), u.get("criteria-") or ())),
                "TableP": (u.get("P") or 0.0) / U.factor("force"),
                "TableFrom": "the start of the case" if x.get("calibrated") else "P = 0 (no case before it)",
                "Status": worst([x.get("perf_i"), x.get("perf_j")], self._RANGES),
                "PeakStatus": worst([x.get("peak_perf_i"), x.get("peak_perf_j")], self._RANGES),
                "State": worst([x.get("state_i"), x.get("state_j")], self._STATES),
                "Drift": x.get("drift"), "PeakDrift": x.get("peak_drift"), **self._wall_shear(x)}

    def _wall_shear(self, x: dict) -> dict:
        """(22 Dec 2026) The shear hinge of a P-M3 wall: Vn, V / Vn, the state of the hinge and ASCE 41-17
        Table 10-20 (i) on the story drift (%) now and at its peak - or, with P over 0.15 Ag f'c (note
        b), "Force-controlled" and V / Vn only."""
        from ..design import hinges_walls41 as W
        u = x.get("used") or {}
        if "Vn" not in u:
            return {}
        crit = u["shear_criteria"]
        out = {"Vn": u["Vn"] / self.U.factor("force"), "VRatio": abs(x["V"]) / u["Vn"] if u["Vn"] else None,
               "ShearState": x.get("shear_state", ""),
               "ShearCriteria": dict(zip(("d", "e", "g", "c", "f", "IO", "LS", "CP"), crit))}
        if u.get("shear_force_controlled"):
            out.update(ShearStatus="Force-controlled", PeakShearStatus="Force-controlled")
        else:
            out.update(ShearStatus=W.drift_level(100 * (x.get("drift") or 0.0), crit),
                       PeakShearStatus=W.drift_level(100 * (x.get("peak_drift") or 0.0), crit))
        return out

    def time_history(self, case: str, point: str, component: str = "UX", quantity: str = "displacement"):
        """(time, values) of a monitored point: ``quantity`` displacement | velocity |
        acceleration (relative) | absolute_acceleration; model units."""
        h = self._hist(case)
        nid = self._node_of_point(point)
        mon = h["monitor_nodes"]
        if nid not in mon:
            raise ModelError("NOT_MONITORED", f"Point {point!r} was not monitored in case {case!r}; add it to "
                                              "monitor_points")
        i = mon.index(nid)
        c = _DOFS.index(component.upper())
        key = {"displacement": "displacements", "velocity": "velocities", "acceleration": "accelerations",
               "absolute_acceleration": "accelerations"}[quantity]
        if key not in h:
            raise ModelError("NOT_RECORDED", f"{quantity} is not recorded for case {case!r}")
        v = h[key][:, i, c].copy()
        if quantity == "absolute_acceleration" and c < 3:
            v = v + h["ground_acceleration"][:, c]
        f = (self.U.factor("length") if c < 3 else 1.0)
        if quantity != "displacement":
            f = self.U.factor("length") if c < 3 else 1.0
        return h["time"].copy(), v / f

    def base_reaction_history(self, case: str) -> Tuple[np.ndarray, np.ndarray]:
        h = self._hist(case)
        br = h["base_reaction"].copy()
        br[:, :3] /= self.U.factor("force")
        br[:, 3:] /= self.U.factor("moment")
        t = h["time"] if "time" in h else np.arange(1, len(br) + 1)
        return t, br

    def time_history_envelope(self, case: str) -> Dict[str, Envelope]:
        """Max / min joint displacements over a time history (model units)."""
        h = self._hist(case)
        env = h["envelope"]
        f = self._disp_factor()  # SI -> model units (a multiplier, as everywhere else)
        return {"displacements": Envelope(env["disp_max"] * f, env["disp_min"] * f)}

    def time_history_frame_envelope(self, frame: str, case: str) -> np.ndarray:
        """Max / min local end forces of the elements of a frame object over a time
        history: array (n_elements, 2, 12) [max, min] in model units."""
        h = self._hist(case)
        env = h["envelope"]
        ff = np.concatenate([self._force_factor()] * 2)
        out = []
        for eid in self.am.object_to_frames.get(frame, []):
            out.append(np.vstack([env["frame_max"][eid] * ff, env["frame_min"][eid] * ff]))
        return np.array(out)

    def story_drift_history(self, case: str) -> List[dict]:
        """Peak story drift ratios over a time history from the diaphragm (or monitored) joints.

        ``Steps`` says what the peak is of: "all" - every step of the analysis (kept as it ran,
        whatever ``save_every``), or "saved" - only the steps that were saved (results of before
        13 Dec 2026 with ``save_every`` > 1: a peak between two saved steps is not in it)."""
        from ..engine.drift_pairs import master_steps
        h = self._hist(case)
        out = []
        disp = h["displacements"]
        mon = h["monitor_nodes"]
        steps = master_steps(self.am, mon)
        every = (h.get("envelope") or {}).get("master_drift")
        if every is not None and np.shape(every) != (len(steps), 2):
            every = None  # (not of this list of stories)
        n_all = getattr(self.model.load_cases.get(case), "n_steps", None)
        whole = every is not None or (n_all is not None and len(disp) >= int(n_all) + 1)
        for n, (tw, name, i, prev_i, dz) in enumerate(steps):
            for comp, k in (("X", 0), ("Y", 1)):
                if every is not None:
                    peak = float(every[n][k])
                else:
                    d = disp[:, i, k] - (disp[:, prev_i, k] if prev_i is not None else 0.0)
                    peak = float(np.max(np.abs(d))) if len(d) else 0.0
                out.append({"Story": name, **({"Tower": tw} if tw is not None else {}), "Direction": comp,
                            "MaxDrift": peak / dz if dz else 0.0, "Steps": "all" if whole else "saved"})
        return out

    # ------------------------------------------------------------- modal
    def modal(self, case: str) -> ModalData:
        r = self._case(case)
        if r.modal is None:
            raise ModelError("NOT_MODAL", f"Case {case!r} has no modal data")
        return r.modal

    def modal_periods(self, case: str) -> List[dict]:
        md = self.modal(case)
        return [{"Case": case, "Mode": k + 1, "Period": float(md.periods[k]), "Frequency": float(1 / md.periods[k]),
                 "CircFreq": float(md.omega[k]), "Eigenvalue": float(md.eigenvalues[k])} for k in range(md.n_modes)]

    def modal_participating_mass_ratios(self, case: str) -> List[dict]:
        md = self.modal(case)
        rows = []
        cum = np.zeros(6)
        for k in range(md.n_modes):
            cum += md.mass_ratios[k]
            row = {"Case": case, "Mode": k + 1, "Period": float(md.periods[k])}
            for j, lab in enumerate(("UX", "UY", "UZ", "RX", "RY", "RZ")):
                row[lab] = float(md.mass_ratios[k, j])
            for j, lab in enumerate(("SumUX", "SumUY", "SumUZ", "SumRX", "SumRY", "SumRZ")):
                row[lab] = float(cum[j])
            rows.append(row)
        return rows

    def mode_shape(self, case: str, mode: int, point: Optional[str] = None, normalize: str = "mass") -> np.ndarray:
        """Mode shape (n_nodes, 6) or for a point (6,).  ``normalize``:
        "mass" (phi^T M phi = 1, CSI default), "max" (max translation = 1)."""
        md = self.modal(case)
        phi = md.shapes[:, mode - 1].reshape(-1, 6)
        if normalize == "max":
            mx = np.max(np.abs(phi[:, :3]))
            phi = phi / mx if mx > 0 else phi
        else:
            # mass normalised shapes have units 1/sqrt(mass) (translations) and
            # 1/sqrt(rotational mass) (rotations): express in model units
            fm = np.sqrt(self.U.factor("mass"))
            fr = np.sqrt(self.U.factor("rotational_mass"))
            phi = phi * np.array([fm, fm, fm, fr, fr, fr])
        if point is not None:
            return phi[self._node_of_point(point)]
        return phi

    def participation_factors(self, case: str) -> np.ndarray:
        """(n_modes, 6) in model units (mass-normalised modes)."""
        md = self.modal(case)
        fm = self.U.factor("mass") ** 0.5
        L = self.U.factor("length")
        return md.participation / np.array([fm, fm, fm, fm * L, fm * L, fm * L])

    # ------------------------------------------------------- diaphragms
    def diaphragm_displacement(self, diaphragm: str, story: str, case: str) -> np.ndarray:
        """Displacement (Ux, Uy, Rz) of the diaphragm master (geometric centre) in model units."""
        for c in self.am.constraints:
            if c.name == diaphragm and c.story == story:
                env = self.displacement_envelope(case)
                d = env.max[c.master]
                return np.array([d[0], d[1], d[5]])
        raise ModelError("UNKNOWN_DIAPHRAGM", f"No rigid diaphragm {diaphragm!r} at story {story!r}")

    def diaphragm_center(self, diaphragm: str, story: str) -> np.ndarray:
        for c in self.am.constraints:
            if c.name == diaphragm and c.story == story:
                return self.am.nodes[c.master].xyz / self.U.factor("length")
        raise ModelError("UNKNOWN_DIAPHRAGM", f"No rigid diaphragm {diaphragm!r} at story {story!r}")

    def point_displacement_at(self, xyz: Sequence[float], diaphragm: str, story: str, case: str) -> np.ndarray:
        """Rigid-body in-plane displacement (Ux, Uy) of any point of a rigid
        diaphragm, e.g. its centre of mass, in model units (the maximum of a two-valued
        case).  Formed from the signed response of each case / mode and then combined -
        never from the separately combined Ux, Uy and Rz of the master."""
        c = self.diaphragm_center(diaphragm, story)
        master = next(k.master for k in self.am.constraints if k.name == diaphragm and k.story == story)
        L = self.U.factor("length")
        dx, dy = (xyz[0] - c[0]) * L, (xyz[1] - c[1]) * L  # (SI, as the displacements)
        b = 6 * master
        try:
            env = self._signed_envelope(case, lambda u: np.array([u[b] - u[b + 5] * dy, u[b + 1] + u[b + 5] * dx]))
            return env.max / L
        except ModelError as exc:
            if getattr(exc, "code", "") != "NOT_AVAILABLE":
                raise
        # a time history without every joint recorded: from the master's own extremes
        d = self.diaphragm_displacement(diaphragm, story, case)
        dx, dy = xyz[0] - c[0], xyz[1] - c[1]
        return np.array([d[0] - d[2] * dy, d[1] + d[2] * dx])

    # ---------------------------------------------------------- stories
    def _signed_envelope(self, case: str, value_of_u, value_of_case=None, of_history=None) -> Envelope:
        """Envelope of a quantity formed from the signed response of each case (and of each
        mode of a spectrum case, where it must be linear in the displacements) BEFORE any
        combination.  ``value_of_case(r)``: the value of a single case (with its loads).
        ``of_history(r)``: the envelope the analysis itself kept for a time history at every
        step (or None)."""
        if case in self.model.load_combinations:
            return self._combine(self._combo(case),
                                 lambda n: self._signed_envelope(n, value_of_u, value_of_case, of_history))
        r = self._case(case)
        if r.is_envelope and r.modal_displacements is not None:
            self._asm_case = case  # (the modes: the stiffness set of that case)
            try:
                return Envelope.symmetric(self._rs_combine(r, value_of_u))
            finally:
                self._asm_case = None
        if r.is_envelope:
            raise ModelError("NOT_AVAILABLE", f"Case {case!r}: the signed response is not available")
        if self._th_env(r) is not None:  # time history
            env = of_history(r) if of_history is not None else None
            if env is None:  # over its saved steps - only where every step was saved
                env = self._th_history_envelope(r, value_of_u)
            if env is None:
                why = ("it is saved every few steps only: the extremes between them are not known (Save every 1)"
                       if self._th_sampled(r) else
                       "this result needs the joints it reads recorded (monitor all joints)")
                raise ModelError("NOT_AVAILABLE", f"Case {case!r}: {why}")
            return env
        if value_of_case is not None:
            return Envelope.single(np.asarray(value_of_case(r), float))
        return Envelope.single(np.asarray(value_of_u(r.displacements.reshape(-1)), float))

    def _th_history_envelope(self, r, value_of_u) -> Optional[Envelope]:
        """Envelope over the saved steps of a time history of a quantity linear in the
        displacements; None when it needs a joint that was not recorded (a joint not
        recorded is not-a-number here: a quantity that never reads it is still formed)."""
        h = r.history
        mon = list(h.get("monitor_nodes", []))
        disp = h.get("displacements")
        if disp is None or not mon or self._th_sampled(r):
            return None  # (steps left out: the extremes between the saved ones are not known)
        D = np.asarray(disp)
        vals = []
        with np.errstate(invalid="ignore"):
            for k in range(D.shape[0]):
                u = np.full((self.am.n_nodes, 6), np.nan)
                u[mon] = D[k]
                v = np.asarray(value_of_u(u.reshape(-1)), float)
                if np.isnan(v).any():
                    return None
                vals.append(v)
        V = np.array(vals)
        return Envelope(V.max(axis=0), V.min(axis=0))

    def _uses_time_history(self, case: str, seen=None) -> bool:
        seen = set() if seen is None else seen
        if case in seen:
            return False
        seen.add(case)
        if case in self.model.load_combinations:
            return any(self._uses_time_history(it.name, seen) for it in self.model.load_combinations[case].items)
        r = self.cases.get(case)
        return r is not None and self._th_env(r) is not None

    def story_drifts(self, case: str) -> List[dict]:
        """Maximum drift ratio per story in X and Y (point-based, like CSI): the drift of
        every pair of points above each other is formed from the signed displacements of
        each case / mode first, then combined (never the difference of two envelopes)."""
        from ..engine.drift_pairs import drift_matrix, drift_pairs
        steps = self._story_steps()  # (story, story below) in each tower
        # (story index, point, node above, node below, height SI); the joints of each story
        pairs, on_story = drift_pairs(self.model, self.am.point_to_node)
        C = drift_matrix(pairs, self.am.n_nodes)
        bound = False
        r = self.cases.get(case)
        h = r.history if (r is not None and isinstance(r.history, dict)) else None
        if case not in self.model.load_combinations and h is not None and "envelope" in h:
            env_d = self._th_drift_kept(r, C)
            if env_d is None and not self._th_sampled(r):
                env_d = self._th_drift(C, h)  # (results of an older run: every step was saved)
            bound = env_d is None
            if bound:  # no drifts kept, and steps left out or a point not recorded: a safe bound
                dmax = np.asarray(h["envelope"]["disp_max"]).reshape(-1)
                dmin = np.asarray(h["envelope"]["disp_min"]).reshape(-1)
                Cp, Cn = C.maximum(0), C.minimum(0)
                env_d = Envelope(Cp @ dmax + Cn @ dmin, Cp @ dmin + Cn @ dmax)
        else:
            env_d = self._signed_envelope(case, lambda u: C @ u, of_history=lambda rr: self._th_drift_kept(rr, C))
        mag = np.maximum(np.abs(env_d.max), np.abs(env_d.min))
        rows = []
        multi = self.model.multi_tower
        for k, (s, below) in enumerate(steps):
            if s.elevation - below.elevation <= 0:
                continue
            n_pairs = sum(1 for pr in pairs if pr[0] == k)
            n_joints = on_story.get(k, 0)
            for j, lab in ((0, "X"), (1, "Y")):
                best = (0.0, None)
                for m, pr in enumerate(pairs):
                    if pr[0] == k and mag[2 * m + j] > best[0]:
                        best = (float(mag[2 * m + j]), pr[1])
                # a story with no joint above a joint of the story below has NO drift to
                # show (an inclined column): said, never a zero that reads as "no drift"
                note = "" if n_pairs == n_joints and n_pairs else (
                    f"measured at {n_pairs} of {n_joints} joints" if n_pairs else
                    "not measured: no joint above a joint of the story below")
                row = {"Story": s.name, **({"Tower": self.model.tower_of_story(s.name)} if multi else {}),
                       "OutputCase": case, "Direction": lab, "Drift": best[0] if n_pairs else None,
                       "Label": best[1], "Pairs": n_pairs, "Note": note}
                if bound:
                    row["Bound"] = True  # from the joint envelopes: an upper bound
                    row["Note"] = (note + "; " if note else "") + "upper bound (from the joint extremes)"
                rows.append(row)
        return rows

    def _story_steps(self) -> List[tuple]:
        """(story, the story below it) of every tower, bottom-up per tower (towers in
        model order): drifts and story shears are per tower."""
        out = []
        for t in self.model.tower_names():
            ss = self.model.stories_of(t) if self.model.multi_tower else self.model.stories_bottom_up()
            out += [(ss[k], ss[k - 1]) for k in range(1, len(ss))]
        return out

    def _elements_of_tower(self, tower: Optional[str]):
        """(frame mask, shell mask) of the analysis elements of a tower (None: all)."""
        asm = self.engine.asm
        if tower is None or not self.model.multi_tower:
            return None, None
        cache = getattr(self, "_tower_masks", None)
        if cache is None:
            cache = self._tower_masks = {}
        if tower not in cache:
            m = self.model
            memo = {}

            def tw(kind, name):
                if (kind, name) not in memo:
                    try:
                        memo[(kind, name)] = m.tower_of_object(kind, name)
                    except KeyError:
                        memo[(kind, name)] = None
                return memo[(kind, name)]
            fm = np.array([tw("frame", fe.el.object) == tower for fe in asm.frames], dtype=bool)
            sm = {se.el.id: tw("area", se.el.object) == tower for se in asm.shells}
            cache[tower] = (fm, sm)
        return cache[tower]

    def _th_sampled(self, r) -> bool:
        """True when a time history saved only some of its steps (Save every N > 1): what is
        formed from the saved steps then misses the extremes between them."""
        case = self.model.load_cases.get(r.case)
        if int(getattr(case, "save_every", 1) or 1) > 1:
            return True
        t = np.asarray(r.history.get("time", []), float) if isinstance(r.history, dict) else np.zeros(0)
        n = int(getattr(case, "n_steps", 0) or 0)
        return bool(n and len(t) and len(t) < n + 1 and not r.history.get("failed"))

    def _th_drift_kept(self, r, C) -> Optional[Envelope]:
        """The story drifts of a time history kept by the analysis at EVERY step (for the
        pairs of ``C``), or None (an older run, or other pairs)."""
        h = r.history if isinstance(r.history, dict) else {}
        e = h.get("envelope") or {}
        if e.get("drift_max") is None or int(e.get("drift_pairs", -1)) * 2 != C.shape[0]:
            return None
        return Envelope(np.asarray(e["drift_max"], float), np.asarray(e["drift_min"], float))

    def _th_drift(self, C, h) -> Optional[Envelope]:
        """Drifts over a time history from the recorded joints, None when a point is not recorded."""
        mon = list(h.get("monitor_nodes", []))
        disp = h.get("displacements")
        if disp is None or not mon:
            return None
        cols = np.unique(C.indices)
        pos = {n: i for i, n in enumerate(mon)}
        if any(int(c) // 6 not in pos for c in cols):
            return None
        D = np.asarray(disp)  # (n_t, n_mon, 6)
        U = np.zeros((D.shape[0], 6 * self.am.n_nodes))
        for n, i in pos.items():
            U[:, 6 * n:6 * n + 6] = D[:, i, :]
        V = (C @ U.T).T
        return Envelope(V.max(axis=0), V.min(axis=0))

    def story_shears(self, case: str) -> List[dict]:
        """Story shear (VX, VY) and axial sum (P) just below each story level: the force
        transferred from below to above through every element crossing a horizontal
        plane slightly below the level - frame elements (columns, braces, inclined
        members) and shell elements (walls).  Each case (and each mode of a spectrum
        case) is cut first, then combined."""
        stories = self.model.stories_bottom_up()
        F = self.U.factor("force")
        if self._uses_time_history(case):
            raise ModelError("NOT_AVAILABLE", f"Story shears of {case!r} are not available: it is or contains a time "
                                              "history (only the final step of the cuts is kept); use the base "
                                              "reaction history")
        L = self.U.factor("length")
        multi = self.model.multi_tower
        rows = []
        for tower in (self.model.tower_names() if multi else [None]):
            ss = self.model.stories_of(tower) if multi else stories
            cuts = [(ss[k].name, (ss[k].elevation - 0.02 * (ss[k].elevation - ss[k - 1].elevation)) * L)
                    for k in range(1, len(ss))]
            if cuts:
                rows += self._story_shear_rows(case, cuts, tower, F)
        return rows

    def _story_shear_rows(self, case, cuts, tower, F) -> List[dict]:
        z_cuts = np.array([z for _, z in cuts])
        env = self._signed_envelope(
            case, lambda u: self._story_cut_forces(u, z_cuts, None, tower).reshape(-1),
            lambda rc: self._story_cut_forces(rc.displacements.reshape(-1), z_cuts, rc, tower).reshape(-1))
        tmax = env.max.reshape(-1, 3)
        tmin = env.min.reshape(-1, 3)
        rows = []
        two = self.two_valued(case)
        for k, (name, _) in enumerate(cuts):
            rows.append(envelope_row({"Story": name, **({"Tower": tower} if tower is not None else {}),
                                      "OutputCase": case}, ("VX", "VY", "P"), tmax[k] / F, tmin[k] / F, two))
        return rows

    def _story_cut_forces(self, u_full: np.ndarray, z_cuts: np.ndarray, r: Optional[CaseResult],
                          tower: Optional[str] = None) -> np.ndarray:
        """(n_cuts, 3) global force transferred from below to above each cut (SI), for the
        displacements ``u_full``; with the element loads (and the nonlinear end forces) of
        case ``r``, or without any (a spectrum mode) when ``r`` is None."""
        asm = self.engine.asm
        frames = asm.frames
        # shells: the stiffness of the case's set (gravity / lateral modifiers)
        shell_asm = self.engine.asm_for_case(r.case if r is not None else getattr(self, "_asm_case", None)) \
            if hasattr(self.engine, "asm_for_case") else asm
        ZA, ZB = self._frame_end_z()
        ZLO, ZHI = np.minimum(ZA, ZB), np.maximum(ZA, ZB)
        fmask, smask = self._elements_of_tower(tower)  # several towers: the tower's own elements
        out = np.zeros((len(z_cuts), 3))
        # the section taken is the one just BELOW the plane of the cut: a member (or a wall
        # element) that ends exactly on the plane from below is counted, at that end; the
        # one that starts there is not.  A joint on the plane (a column divided there) then
        # passes its force once - with strict limits on both sides it passed none.
        tol = 1e-6
        for k, z_cut in enumerate(z_cuts):
            cross = (ZLO < z_cut - tol) & (z_cut <= ZHI + tol)
            if fmask is not None:
                cross &= fmask
            for i in np.flatnonzero(cross):
                fe = frames[int(i)]
                za, zb = float(ZA[i]), float(ZB[i])
                x = np.array([min(max((z_cut - za) / (zb - za), 0.0), 1.0) * fe.kin.L])
                d = asm._element_dofs(fe.el.nodes)
                eid = fe.el.id
                if r is None:
                    f = fe.internal_forces(u_full[d], [], x)[0, :3]
                else:
                    f = fe.internal_forces(u_full[d], r.frame_loads.get(eid, []), x, _exact_end(r, eid),
                                           _geo(r, eid))[0, :3]
                # section force on the +1 face = force of the J side on the I side; we want
                # the force from below to above: flip when I is above
                sign = 1.0 if za < zb else -1.0
                out[k] += sign * (fe.kin.axes.T @ f)
        # shells crossing a cut: the nodal forces of the element at its nodes above the cut
        # (same sign convention as the frames: + along the load applied above the cut)
        shells = shell_asm.shells
        if shells:
            nz = np.array([n.xyz[2] for n in self.am.nodes], float)
            pats = {}
            if r is not None:
                case_obj = self.model.load_cases.get(r.case)
                lds = getattr(case_obj, "loads", None)
                pats = lds if isinstance(lds, dict) else {}
            for se in shells:
                if smask is not None and not smask.get(se.el.id, False):
                    continue
                zs = nz[list(se.el.nodes)]
                hit = [k for k, z_cut in enumerate(z_cuts) if zs.min() < z_cut - tol and z_cut <= zs.max() + tol]
                if not hit:
                    continue
                d = asm._element_dofs(se.el.nodes)
                fn = se.stiffness_global() @ u_full[d]  # nodal forces that hold the element deformed
                for pat, sf in pats.items():
                    fn = fn - sf * se.load_vector_global(pat, self.am.self_weight.get(pat, 0.0))
                for k in hit:
                    for a, nid in enumerate(se.el.nodes):
                        if nz[nid] >= z_cuts[k] - tol:  # (a node on the plane is above the section)
                            out[k] += fn[6 * a:6 * a + 3]
        return out

    def _frame_end_z(self):
        """Z of the two ends (with offsets) of every analysis frame element (SI)."""
        z = getattr(self, "_frame_z_cache", None)
        if z is None:
            frames = self.engine.asm.frames
            nz = np.array([n.xyz[2] for n in self.am.nodes], float)
            za = np.array([nz[fe.el.node_i] + fe.el.offset_i[2] for fe in frames], float)
            zb = np.array([nz[fe.el.node_j] + fe.el.offset_j[2] for fe in frames], float)
            za.setflags(write=False)
            zb.setflags(write=False)
            z = self._frame_z_cache = (za, zb)
        return z

    def _element_force_envelope(self, case: str, fe, x: np.ndarray) -> Envelope:
        """Internal forces (SI) of one element at stations x for a case or combo."""
        if case in self.model.load_combinations:
            combo = self._combo(case)
            return self._combine(combo, lambda n: self._element_force_envelope(n, fe, x))
        r = self._case(case)
        eid = fe.el.id
        if r.is_envelope and r.modal_displacements is not None:
            f = self._rs_station_forces(r, fe, x)
            return Envelope(f, -f)
        d = self.engine.asm._element_dofs(fe.el.nodes)
        u = r.displacements.reshape(-1)[d]
        return Envelope.single(fe.internal_forces(u, r.frame_loads.get(eid, []), x, _exact_end(r, eid),
                                                  _geo(r, eid)))

    # ------------------------------------------------------ centre of mass
    def diaphragm_center_of_mass(self, diaphragm: str, story: str) -> np.ndarray:
        """Centre of lateral mass of a rigid diaphragm (model units)."""
        M = self.engine.asm.mass_full()
        for c in self.am.constraints:
            if c.name == diaphragm and c.story == story:
                ids = list(c.nodes) + [c.master]
                m = np.array([M[6 * n] for n in ids])
                xy = np.array([self.am.nodes[n].xyz for n in ids])
                if m.sum() <= 0:
                    return self.am.nodes[c.master].xyz / self.U.factor("length")
                return (m[:, None] * xy).sum(axis=0) / m.sum() / self.U.factor("length")
        raise ModelError("UNKNOWN_DIAPHRAGM", f"No rigid diaphragm {diaphragm!r} at story {story!r}")

    def diaphragm_cm_displacement(self, diaphragm: str, story: str, case: str) -> np.ndarray:
        """(Ux, Uy, Rz) at the diaphragm centre of mass, like the ETABS
        "Diaphragm Center of Mass Displacements" table."""
        cm = self.diaphragm_center_of_mass(diaphragm, story)
        ux, uy = self.point_displacement_at(cm, diaphragm, story, case)
        rz = self.diaphragm_displacement(diaphragm, story, case)[2]
        return np.array([ux, uy, rz])

    # ------------------------------------------------------------ shells
    SHELL_COMPONENTS = ("F11", "F22", "F12", "M11", "M22", "M12", "V13", "V23")

    def _shell_factor(self) -> np.ndarray:
        fl = self.U.factor("force_per_length")
        fm = self.U.factor("force")  # moment per length = force
        return np.array([1 / fl, 1 / fl, 1 / fl, 1 / fm, 1 / fm, 1 / fm, 1 / fl, 1 / fl])

    SHELL_CACHE_ITEMS = 6  # cases / combinations whose shell resultants stay prepared

    def _shell_cache(self) -> "OrderedDict":
        c = getattr(self, "_shell_lru", None)
        if c is None:
            from collections import OrderedDict
            c = self._shell_lru = OrderedDict()
        return c

    def _cached(self, key, make):
        """A small LRU of derived shell results (the whole model, all components):
        switching component / window / story reuses them instead of rebuilding."""
        c = self._shell_cache()
        if key in c:
            c.move_to_end(key)
            return c[key]
        v = make()
        c[key] = v
        while len(c) > self.SHELL_CACHE_ITEMS:
            c.popitem(last=False)
        return v

    def _shell_stack(self, case: str) -> Tuple[np.ndarray, "Envelope"]:
        """Element ids and the Envelope of the stacked (n, 4, 8) nodal resultants
        (model units) of a case or combination - computed once, read-only."""
        fac = self._shell_factor()
        key = ("stack", case, tuple(np.round(fac, 15)))

        def make():
            if case in self.model.load_combinations and case not in self.cases:
                combo = self._combo(case)
                parts = {it.name: self._shell_stack(it.name) for it in combo.items}  # each case once
                none = [n for n, (ids_, _e) in parts.items() if not len(ids_)]
                if none and len(none) < len(parts):  # (never a combination of the items that have some)
                    raise ModelError("NOT_AVAILABLE", f"Shell forces of {case!r} are not available: "
                                                      f"{', '.join(repr(n) for n in none)} keeps none")
                common = None
                for ids_, _ in parts.values():
                    common = set(ids_.tolist()) if common is None else common & set(ids_.tolist())
                ids = np.array(sorted(common or ()), dtype=int)

                def pick(name):
                    ids_n, env = parts[name]
                    pos = np.searchsorted(ids_n, ids)
                    return Envelope(env.max[pos], env.min[pos])
                env = self._combine(combo, pick) if len(ids) else Envelope(np.zeros((0, 4, 8)), np.zeros((0, 4, 8)))
            else:
                r = self._case(case)
                if len(self.am.shells) and self._th_env(r) is not None:
                    return self._th_shell_stack(case, r, fac)
                if len(self.am.shells) and r.is_envelope and r.modal_displacements is not None \
                        and not len(r.shell_resultants):
                    return self._rs_shell_stack(case, r, fac)
                ids = np.array(sorted(r.shell_resultants), dtype=int)
                sr = r.shell_resultants
                if len(ids) and isinstance(sr, ShellResultants):  # (arrays: no per-element dicts)
                    pos = np.argsort(sr.ids, kind="stable")
                    vals = np.concatenate([sr.Fn[pos], sr.Mn[pos], sr.Vn[pos]], axis=2) * fac
                elif len(ids):
                    vals = np.concatenate([np.stack([sr[i]["F_nodes"] for i in ids]),
                                           np.stack([sr[i]["M_nodes"] for i in ids]),
                                           np.stack([sr[i]["V_nodes"] for i in ids])], axis=2) * fac
                else:
                    vals = np.zeros((0, 4, 8))
                env = Envelope.symmetric(vals) if r.is_envelope else Envelope.single(vals)
            for a in (env.max, env.min):
                a.setflags(write=False)  # shared by every view: must not be changed in place
            return ids, env
        return self._cached(key, make)

    @staticmethod
    def _stacked(sr, shells) -> np.ndarray:
        """(n, 4, 8) nodal resultants F11 F22 F12 M11 M22 M12 V13 V23 (SI) in the order of ``shells``."""
        from ..engine.results import stack_shell_resultants
        return stack_shell_resultants(sr, shells)

    def _shell_asm(self, case: str):
        """The assembly whose shells carry the stiffness set of ``case`` (as the story shears)."""
        return self.engine.asm_for_case(case) if hasattr(self.engine, "asm_for_case") else self.engine.asm

    RS_SHELL_CHUNK = 4000  # elements combined at a time (the modal values of a chunk are held together)

    def _rs_shell_stack(self, case: str, r: CaseResult, fac: np.ndarray):
        """Shell resultants of a response spectrum: the resultants of every signed mode and
        direction, combined as the case says (the modal rule, then the directional one, the
        accidental torsion added) - like its frame forces; formed when first asked for."""
        asm = self._shell_asm(case)
        shells = sorted(asm.shells, key=lambda se: se.el.id)
        vals = np.zeros((len(shells), 4, 8))
        from ..engine.elements import shell_batch
        for a in range(0, len(shells), self.RS_SHELL_CHUNK):
            part = shells[a:a + self.RS_SHELL_CHUNK]
            # (all the modes of a direction at once: the element matrices of the chunk formed once)
            vals[a:a + len(part)] = self._rs_combine(
                r, None, lambda sets, part=part: shell_batch.nodal_resultants_many(part, sets))
        ids = np.array([se.el.id for se in shells], dtype=int)
        env = Envelope.symmetric(vals * fac)
        for arr in (env.max, env.min):
            arr.setflags(write=False)
        return ids, env

    def _th_shell_stack(self, case: str, r: CaseResult, fac: np.ndarray):
        """Shell resultants of a time history: their extremes over its saved steps where every
        joint of the mesh was recorded; else said - the forces of the last step alone are
        not the result of the history."""
        kept = self._th_env(r) or {}
        if kept.get("shell_max") is not None:
            # (the extremes of every step, kept by the analysis: whatever steps were saved - R02)
            env = Envelope(np.asarray(kept["shell_max"]) * fac, np.asarray(kept["shell_min"]) * fac)
            for arr in (env.max, env.min):
                arr.setflags(write=False)
            return np.asarray(kept["shell_ids"], dtype=int), env
        asm = self._shell_asm(case)
        shells = sorted(asm.shells, key=lambda se: se.el.id)
        env = self._th_history_envelope(r, lambda u: self._stacked(asm.shell_resultants(u, shells), shells))
        if env is None:
            raise ModelError("NOT_AVAILABLE", f"Shell forces of {case!r} are not available: a time history of this "
                                              "size keeps those of its last step only" + (
                                                  " (saved every few steps: Save every 1 and record every joint "
                                                  "for their extremes)" if self._th_sampled(r) else ""))
        env = Envelope(env.max * fac, env.min * fac)
        for arr in (env.max, env.min):
            arr.setflags(write=False)
        return np.array([se.el.id for se in shells], dtype=int), env

    def shell_element_envelope(self, case: str) -> Dict[int, Envelope]:
        """Element id -> Envelope of (4 nodes, 8) nodal stress resultants
        F11,F22,F12 (force/length), M11,M22,M12 (moment/length), V13,V23."""
        ids, env = self._shell_stack(case)
        return {int(e): Envelope(env.max[k], env.min[k]) for k, e in enumerate(ids)}

    def _combo_shells(self, name: str) -> Dict[int, Envelope]:
        return self.shell_element_envelope(name)

    def shell_forces(self, case: str, areas: Optional[Iterable[str]] = None) -> List[dict]:
        """Table like ETABS "Shell Forces": one row per element node."""
        t = self.shell_forces_table(case, areas)
        return [t.row(r) for r in range(len(t))]

    def shell_forces_table(self, case: str, areas: Optional[Iterable[str]] = None) -> "ShellForcesTable":
        """The rows of :meth:`shell_forces` as arrays (a row made only when asked
        for): a large model has hundreds of thousands of element nodes."""
        ids, env = self._shell_stack(case)
        if not len(ids) and len(self.am.shells):
            raise ModelError("NOT_AVAILABLE", f"Shell forces of {case!r} are not available: the case keeps none")
        key = ("shell_rows", len(ids), None if areas is None else frozenset(areas))

        def make():
            # element nodes in the order of the mesh (shell by shell, node by node)
            sh = self.am.shells
            sid = np.fromiter((se.id for se in sh), np.int64, len(sh))
            lens = np.fromiter((len(se.nodes) for se in sh), np.int64, len(sh))
            conn = np.fromiter((n for se in sh for n in se.nodes), np.int64, int(lens.sum()))
            objs = np.array([se.object for se in sh], dtype=object)
            pos = np.searchsorted(ids, sid) if len(ids) else np.zeros(len(sh), np.int64)
            keep = (pos < len(ids)) & (ids[np.minimum(pos, max(len(ids) - 1, 0))] == sid) if len(ids) \
                else np.zeros(len(sh), bool)
            if areas is not None:
                wanted = set(areas)
                keep &= np.fromiter((o in wanted for o in objs), bool, len(sh))
            start = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
            n_rows = lens[keep]
            el = np.repeat(pos[keep], n_rows)
            first = np.repeat(start[keep], n_rows)
            # (no element kept - a case without shell forces, areas without shells: no rows)
            first_row = np.concatenate([[0], np.cumsum(n_rows)[:-1]]).astype(np.int64)[:len(n_rows)]
            kk = np.arange(int(n_rows.sum()), dtype=np.int64) - np.repeat(first_row, n_rows)
            node = conn[first + kk]
            eid = np.repeat(sid[keep], n_rows)
            obj = np.repeat(objs[keep], n_rows)
            arrays = (el.astype(np.int64), kk, node, eid, obj)
            for a in arrays:
                a.setflags(write=False)
            return arrays
        el, kk, node, eid, obj = self._cached(key, make)
        return ShellForcesTable(case, self.SHELL_COMPONENTS, env, self.two_valued(case), el, kk, node, eid, obj)

    def shell_node_values(self, case: str, component: str, average: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Per-element nodal values (n_shells, 4) of one component and the per-element
        node ids (n_shells, 4); nodal averaging over the elements of the same area
        object when ``average``.  A two-valued case: the value of larger magnitude of
        its maximum and minimum (each averaged first), with its sign."""
        j = self.SHELL_COMPONENTS.index(component)
        fac = self._shell_factor()
        key = ("nodes", case, component, bool(average), tuple(np.round(fac, 15)))

        def make():
            ids, env = self._shell_stack(case)
            have = set(ids.tolist())
            shells = [se for se in self.am.shells if se.id in have]
            if not shells:
                return np.zeros((0, 4)), np.zeros((0, 4), int)
            pos = np.searchsorted(ids, np.array([se.id for se in shells]))
            nodes = np.array([se.nodes for se in shells], int)
            fields = [np.array(env.max[pos, :, j], float)]
            if self.two_valued(case):
                fields.append(np.array(env.min[pos, :, j], float))
            for vals in fields:
                self._average_at_nodes(vals, nodes, shells, average)
            vals = fields[0] if len(fields) == 1 else Envelope(fields[0], fields[1]).governing()
            vals.setflags(write=False)
            nodes.setflags(write=False)
            return vals, nodes
        vals, nodes = self._cached(key, make)
        return vals.copy(), nodes.copy()

    def _average_at_nodes(self, vals: np.ndarray, nodes: np.ndarray, shells, average: bool) -> None:
        """Nodal averaging of (n_shells, 4) values over the elements of the same area object, in place."""
        if not average:
            return
        # the slab inside a column (rigid zone) does not bend: its elements do not
        # take part in the averaging, so the values at the column face are the slab's
        rigid = self.rigid_zone_shells()
        use = np.array([se.id not in rigid for se in shells])
        objs = {}
        obj = np.array([objs.setdefault(se.object, len(objs)) for se in shells], int)
        # one key per (area object, node): averages never cross objects
        keys = obj[:, None].astype(np.int64) * (int(nodes.max()) + 1) + nodes
        k_use = keys[use].ravel()
        uniq, inv = np.unique(k_use, return_inverse=True)
        tot = np.bincount(inv, weights=vals[use].ravel(), minlength=len(uniq))
        cnt = np.bincount(inv, minlength=len(uniq))
        vals[use] = (tot / cnt)[inv].reshape(-1, 4)

    def rigid_zone_shells(self) -> set:
        """Ids of the shell elements lying inside a column's cross-section (all
        their nodes in one column-slab rigid zone)."""
        out = getattr(self, "_rigid_shells", None)
        if out is None:
            body_of = {}
            for k, b in enumerate(getattr(self.am, "bodies", []) or []):
                body_of[b.master] = k
                for n in b.nodes:
                    body_of[n] = k
            out = set()
            if body_of:
                for se in self.am.shells:
                    ks = {body_of.get(n, -1 - i) for i, n in enumerate(se.nodes)}
                    if len(ks) == 1:
                        out.add(se.id)
            self._rigid_shells = out
        return out

    # ----------------------------------------------------------- combos
    def _combo(self, name: str) -> LoadCombination:
        """The combination ``name`` - refused when it holds itself (directly or through
        its combinations): every result of a combination starts here."""
        combos = self.model.load_combinations
        try:
            combo = combos[name]
        except KeyError:
            raise ModelError("UNKNOWN_COMBO", f"Combination {name!r} is not defined")

        def walk(n, path):
            if n in path:
                ring = path[path.index(n):] + (n,)
                raise ModelError("COMBO_CYCLE", "Combination " + " > ".join(repr(x) for x in ring) +
                                 ": it holds itself - its results cannot be formed")
            for it in combos[n].items:
                if it.name in combos:
                    walk(it.name, path + (n,))
        walk(name, ())
        return combo

    def two_valued(self, case: str) -> bool:
        """True when the results of a case / combination are a maximum and a minimum: a
        response spectrum, a time history, a combination that is not a linear sum, or a
        linear sum that holds one of those.  False: one value (max = min exactly) - a
        static case, or a linear sum of such.  Decided by what the case IS, never by its
        numbers: every table, export and picture of a case shows the same columns."""
        combos = self.model.load_combinations
        if case in combos:
            combo = self._combo(case)
            if combo_kind(combo.type) != "linearadd":
                return True
            return any(self.two_valued(it.name) for it in combo.items)
        r = self._case(case)
        return bool(r.is_envelope) or self._th_env(r) is not None

    def _combine(self, combo: LoadCombination, getter) -> Envelope:
        """Generic CSI combination over Envelope-valued contributions."""
        parts: List[Envelope] = []
        for it in combo.items:
            env = getter(it.name)
            parts.append(env.scaled(it.scale))
        if not parts:
            raise ModelError("EMPTY_COMBO", f"Combination {combo.name!r} has no items")
        t = combo_kind(combo.type)
        if t == "linearadd":
            mx = sum(p.max for p in parts)
            mn = sum(p.min for p in parts)
            return Envelope(mx, mn)
        if t == "envelope":
            return Envelope(np.max([p.max for p in parts], axis=0), np.min([p.min for p in parts], axis=0))
        if t == "absolute":
            mx = sum(np.maximum(np.abs(p.max), np.abs(p.min)) for p in parts)
            return Envelope(mx, -mx)
        if t == "srss":
            mx = np.sqrt(sum(np.maximum(np.abs(p.max), np.abs(p.min)) ** 2 for p in parts))
            return Envelope(mx, -mx)
        if t == "range":
            mx = sum(np.maximum(p.max, 0.0) for p in parts)
            mn = sum(np.minimum(p.min, 0.0) for p in parts)
            return Envelope(mx, mn)
        raise ModelError("INVALID_COMBO", f"Unknown combination type {combo.type!r}")

    def _combo_displacements(self, name: str) -> Envelope:
        return self._combine(self._combo(name), self.displacement_envelope)

    def _combo_reactions(self, name: str) -> Dict[int, Envelope]:
        combo = self._combo(name)
        nodes = set()
        tables = {}
        for it in combo.items:
            tables[it.name] = self.reaction_envelope(it.name)
            nodes |= set(tables[it.name])
        out = {}
        for nid in nodes:
            out[nid] = self._combine(combo, lambda n: tables[n].get(nid, Envelope.single(np.zeros(6))))
        return out

    def _combo_frame_forces(self, frame: str, name: str) -> FrameStationForces:
        combo = self._combo(name)

        def getter(n):
            st = self.frame_forces(frame, n)
            if st.forces_min is None:
                return Envelope.single(st.forces)
            return Envelope(st.forces, st.forces_min)

        env = self._combine(combo, getter)
        st0 = self.frame_forces(frame, combo.items[0].name)
        return FrameStationForces(frame, name, st0.station, env.max, env.min if self.two_valued(name) else None)

    # ----------------------------------------------------------- springs (24 Dec 2026)
    def _spring_rows(self):
        from ..engine.springs import SpringRows
        rows = getattr(self, "_springs", None)
        if rows is None or rows.am is not self.am:
            rows = self._springs = SpringRows(self.am, self.engine.asm if self.engine is not None else None)
        return rows

    def _spring_state(self, r, step: Optional[int] = None):
        """(deformations, forces) (n, 6), SI, local, of a case that has one state - its last one, or a saved ``step`` of
        a nonlinear static case."""
        rows = self._spring_rows()
        h = r.history if isinstance(r.history, dict) else {}
        u, mem = r.displacements, h.get("spring_memory")
        if step is not None:
            disp, steps = h.get("displacements"), h.get("steps") or []
            if h.get("kind") != "NonlinearStatic" or disp is None or not -len(disp) <= step < len(disp):
                raise ModelError("NOT_AVAILABLE", f"Case {r.case!r} has no saved step {step}")
            u, mem = disp[step], steps[step].get("spring_memory") if len(steps) == len(disp) else None
        if bool(r.diagnostics.get("nonlinear")) and r.type != "LinearTimeHistory":
            return rows.deformations(u), rows.laws(u, mem)  # (no ground displacements in these cases: refused)
        ground = rows.ground_of(self._case_loads(r.case))
        return rows.deformations(u, ground), rows.linear(u, ground)

    def _case_loads(self, case: str) -> Dict[str, float]:
        """{load pattern: factor} of a static case."""
        loads = getattr(self.model.load_cases.get(case), "loads", None)
        return loads if isinstance(loads, dict) else {}

    def spring_state(self, case: str, step: Optional[int] = None) -> Tuple[Envelope, Envelope]:
        """Deformation and force (n, 6), SI, in the springs' own axes, of every spring at every joint, for a case, a
        saved step of it or a combination: force > 0 pulls the object back from its + movement (the reaction is -force).
        A nonlinear case has the springs' own laws; a linear one, a spectrum or a mode has one-way springs acting both
        ways."""
        rows = self._spring_rows()
        if step is not None:
            D, F = self._spring_state(self._case(case), step)
            return Envelope.single(D), Envelope.single(F)

        def of(which):
            def value_of_u(u):
                return (rows.deformations(u) if which == "d" else rows.linear(u))

            def of_history(r):
                env = self._th_env(r) or {}
                a = env.get(f"spring_{which}_max")
                return None if a is None else Envelope(a, env[f"spring_{which}_min"])
            return self._signed_envelope(case, value_of_u, lambda r: self._spring_state(r)[0 if which == "d" else 1],
                                         of_history)
        return of("d"), of("f")

    def _nonlinear_springs_in(self, case: str) -> bool:
        """The case (every item of the combination) took one-way springs by their laws."""
        if case in self.model.load_combinations:
            return all(self._nonlinear_springs_in(it.name) for it in self.model.load_combinations[case].items)
        r = self._case(case)
        return bool(r.diagnostics.get("nonlinear")) and r.type != "LinearTimeHistory"

    def spring_forces(self, case: str, step: Optional[int] = None) -> List[dict]:
        """Table "Spring forces": every spring at every joint, model units, the springs' own axes (a joint's: global, or
        the joint's or link's) - F1 ... M3 the force of the ground on the object (a reaction), U1 ... R3 the movement of
        the object from the ground; a line: Line force = force / tributary Length, across it (the stiffer of local 2 and
        3); a shell: Pressure = F3 / tributary Area; State: of the one-way directions.  "-": the spring has no such value."""
        rows = self._spring_rows()
        if not rows.n:
            return []
        d, f = self.spring_state(case, step)
        two = self.two_valued(case) and step is None
        U = self.U
        fd = np.array([1.0 / U.factor("length")] * 3 + [1.0] * 3)
        ff = self._force_factor()
        dmax, dmin = d.max * fd, d.min * fd
        Fmax, Fmin = 0.0 - f.min * ff, 0.0 - f.max * ff  # (on the object)
        fixed = self._fixed_link_forces(case, rows, f, step) if any(s.fixed for s in rows.supports) else None
        if fixed is not None:
            Fmax, Fmin = Fmax + fixed[0] * ff, Fmin + fixed[1] * ff
        nl = self._nonlinear_springs_in(case)
        top = float(max(np.abs(f.max).max(), np.abs(f.min).max(), 1e-300))
        q = {"Point": None, "Line": ("Line force", "force_per_length", "Length", "length"),
             "Area": ("Pressure", "force_per_area", "Area", "area")}
        kinds = {s.kind for s, _sl in rows.parts()}
        none = {c: "-" for k in ("Line", "Area") if k in kinds
                for c in ([q[k][0], q[k][0] + "Min"] if two else [q[k][0]]) + [q[k][2]]}
        out = []
        for s, sl in rows.parts():
            p_axis = 2 if s.kind == "Area" else max((1, 2), key=lambda a: s.linear_unit()[a, a])
            for i in range(sl.start, sl.stop):
                node = self.am.nodes[rows.node[i]]
                head = {"Type": s.kind, "Object": s.object, "Property": s.prop or "(own values)", "Spring": s.item,
                        "Joint": node.point or f"mesh {node.id}", "OutputCase": case}
                if step is not None:
                    head["Step"] = step + 1 if step >= 0 else step
                row = envelope_row(head, SPRING_FORCE_LABELS + SPRING_MOVE_LABELS, np.concatenate([Fmax[i], dmax[i]]),
                                   np.concatenate([Fmin[i], dmin[i]]), two)
                row.update(none)
                t = rows.trib[i]
                if q[s.kind] and t > 0:
                    col, unit, share, per = q[s.kind]
                    k = U.factor("force") / U.factor(unit) / t
                    row[col] = float(Fmax[i, p_axis] * k)
                    if two:
                        row[col + "Min"] = float(Fmin[i, p_axis] * k)
                    row[share] = float(t / U.factor(per))
                row["X"], row["Y"], row["Z"] = (float(v) / U.factor("length") for v in node.xyz)
                row["State"] = self._spring_words(s, d, f, i, i - sl.start, nl, two, top)
                out.append(row)
        return out

    @staticmethod
    def _spring_words(s, d, f, i: int, k: int, nl: bool, two: bool, top: float) -> str:
        """In contact / Open of the one-way directions; what a linear case did with them."""
        said = []
        for a, sign in sorted(s.ways.items()):
            tag = f"{a + 1}: " if len(s.ways) > 1 else ""
            if nl:
                corner = float(s.laws[a].d[1])
                hi, lo = d.max[i, a], d.min[i, a]
                opens, closes = (hi > corner, lo < corner) if sign < 0 else (lo < corner, hi > corner)
                word = "In contact and open" if opens and closes else "Open" if opens else "In contact"
            else:
                worst = min(sign * f.max[i, a], sign * f.min[i, a])
                word = ("Pulled (linear case)" if sign < 0 else "Pushed (linear case)") if worst < -1e-9 * top else "In contact"
            said.append(tag + word)
        if s.fixed:
            said.append("Fixed: " + " ".join(("U1", "U2", "U3", "R1", "R2", "R3")[a] for a in s.fixed))
        return "; ".join(said) or "-"

    def _fixed_link_forces(self, case, rows, f, step):
        """(max, min) (n, 6) SI: the force of the ground in the fixed directions of links - the joint's reaction less
        the springs of the joint (shared equally where two springs fix one joint)."""
        mx, mn = np.zeros((rows.n, 6)), np.zeros((rows.n, 6))
        if step is not None:  # (the reactions of a step within a case are not kept: not known, not 0)
            for s, sl in rows.parts():
                for d in s.fixed:
                    mx[sl, d] = mn[sl, d] = np.nan
            return mx, mn
        env, ff = self.reaction_envelope(case), self._force_factor()
        owners: Dict[int, int] = {}
        for s, sl in rows.parts():
            if s.fixed:
                for n in rows.node[sl]:
                    owners[int(n)] = owners.get(int(n), 0) + 1
        G = [(rows.B.T @ v.reshape(-1)).reshape(-1, 6) for v in (f.max, f.min)]  # (force on the springs, global)
        for s, sl in rows.parts():
            if not s.fixed:
                continue
            for k, i in enumerate(range(sl.start, sl.stop)):
                n = int(rows.node[i])
                e = env.get(n)
                if e is None:
                    continue
                T = np.zeros((6, 6))
                T[:3, :3] = T[3:, 3:] = s.axes
                a, b = T @ (e.max / ff + G[0][n]), T @ (e.min / ff + G[1][n])
                for d in s.fixed:
                    mx[i, d], mn[i, d] = max(a[d], b[d]) / owners[n], min(a[d], b[d]) / owners[n]
        return mx, mn

    def spring_totals(self, case: str, step: Optional[int] = None) -> List[dict]:
        """Table "Spring totals": the resultant of each object's springs on the structure in the global axes, moments
        about the global origin, model units; its largest line force / pressure (with its sign) and how many of its one-way
        joints are open."""
        rows = self._spring_rows()
        if not rows.n:
            return []
        groups: Dict[tuple, list] = {}
        for s, sl in rows.parts():
            groups.setdefault((s.kind, s.object), []).append((s, sl))
        keys = rows.objects()
        masks = [np.concatenate([np.arange(sl.start, sl.stop) for _s, sl in groups[k]]) for k in keys]
        if step is not None:
            T = Envelope.single(rows.totals(self._spring_state(self._case(case), step)[1]))
        else:
            def of_history(r):
                env = self._th_env(r) or {}
                return None if "spring_t_max" not in env else Envelope(env["spring_t_max"], env["spring_t_min"])
            T = self._signed_envelope(case, lambda u: rows.totals(rows.linear(u)),
                                      lambda r: rows.totals(self._spring_state(r)[1]), of_history)
        two = self.two_valued(case) and step is None
        if any(s.fixed for s in rows.supports):  # (two-valued: the extremes of the joints added up)
            mx, mn = self._fixed_link_forces(case, rows, self.spring_state(case, step)[1], step)
            a, b = rows.totals(-mx), rows.totals(-mn)
            T = Envelope(T.max + np.maximum(a, b), T.min + np.minimum(a, b))
        ff = self._force_factor()
        table = self.spring_forces(case, step)
        out = []
        for j, (kind, obj) in enumerate(keys):
            head = {"Type": kind, "Object": obj, "Property": ", ".join(dict.fromkeys(
                s.prop or "(own values)" for s, _ in groups[(kind, obj)])), "OutputCase": case}
            row = envelope_row(head, REACTION_LABELS, T.max[j] * ff, T.min[j] * ff, two)
            mine = [table[i] for i in masks[j]]
            for col in ("Line force", "Pressure"):
                if col in table[0]:
                    ps = [v for x in mine for v in (x[col], x.get(col + "Min")) if isinstance(v, float)]
                    row[col] = float(max(ps, key=abs)) if ps else "-"
            ways = [i for s, sl in groups[(kind, obj)] if s.ways for i in range(sl.start, sl.stop)]
            row["Joints"] = len(set(rows.node[masks[j]].tolist()))
            row["Open"] = sum("Open" in table[i]["State"] or "open" in table[i]["State"] for i in ways) if ways else "-"
            out.append(row)
        return out

    def spring_summary(self, case: str) -> dict:
        """What the spring tables of a case say together, model units: ``total`` [FX FY FZ MX MY MZ] of every spring on the
        structure, moments about the global origin (r x F of every joint is in each row of Spring totals) - None for an
        envelope, whose largest values are not of one moment (``why``); ``springs``: joints with one-way directions, and of them
        ``open`` / ``contact`` / ``wrong`` (a linear case loading them the way they do not hold); ``extremes``: {"Line force" /
        "Pressure" / "Force": (largest, row, smallest, row)}, rows of Spring forces."""
        rows = self.spring_forces(case)
        if not rows:
            return {}
        two = self.two_valued(case)
        out = {"total": None, "why": "Envelope: the largest values are not at one time, no total" if two else "",
               "springs": 0, "open": 0, "contact": 0, "wrong": 0, "extremes": {}, "linear": not self._nonlinear_springs_in(case)}
        if not two:
            t = self.spring_totals(case)
            out["total"] = [float(sum(r[c] for r in t)) for c in REACTION_LABELS]
        for r in rows:
            s = r["State"].lower()
            if "contact" in s or "open" in s or "linear case" in s:
                out["springs"] += 1
                if "linear case" in s:
                    out["wrong"] += 1
                elif "open" in s:
                    out["open"] += 1
                else:
                    out["contact"] += 1
        for col, kind in (("Pressure", "Area"), ("Line force", "Line")):
            v = [(x, r) for r in rows if r["Type"] == kind for x in (r.get(col), r.get(col + "Min")) if isinstance(x, float)]
            if v:
                hi, lo = max(v, key=lambda a: a[0]), min(v, key=lambda a: a[0])
                out["extremes"][col] = (hi[0], hi[1], lo[0], lo[1])
        v = []
        for r in rows:
            if r["Type"] in ("Area", "Line"):
                continue
            v += [(x, r, f"F{k}") for k in (1, 2, 3) for x in (r.get(f"F{k}"), r.get(f"F{k}Min")) if isinstance(x, float) and x == x]
        if v:
            hi, lo = max(v, key=lambda a: a[0]), min(v, key=lambda a: a[0])
            out["extremes"]["Force"] = (hi[0], dict(hi[1], Component=hi[2]), lo[0], dict(lo[1], Component=lo[2]))
        return out

    def spring_rows_total(self, kind: str, case: str, keep) -> Optional[List[float]]:
        """[FX FY FZ MX MY MZ] together of the rows ``keep`` (their places in the table ``kind``, Spring forces or Spring totals): on
        the structure, global axes, moments about the global origin, model units.  None for an envelope (not of one moment).  Every row
        kept: the ``total`` of :meth:`spring_summary`."""
        if self.two_valued(case):
            return None
        keep = sorted(set(keep))
        if kind == "Spring totals":
            t = self.spring_totals(case)
            return [float(sum(t[i][c] for i in keep)) for c in REACTION_LABELS]
        rows = self._spring_rows()
        if not rows.n:
            return [0.0] * 6
        f = self.spring_state(case)[1]
        on = np.zeros((rows.n, 1))
        on[keep] = 1.0
        T = rows.totals(f.max * on)
        if any(s.fixed for s in rows.supports):
            T = T + rows.totals(-self._fixed_link_forces(case, rows, f, None)[0] * on)
        return [float(v) for v in T.sum(axis=0) * self._force_factor()]

    # ----------------------------------------------------------- tables
    # Every result table of the program, with the columns that hold results: ``values`` are
    # linear in the response (a combination combines them; a two-valued case has a
    # ``<value>Min`` column beside each, or - ``steps`` - a "Max" and a "Min" row), ``keys``
    # name the row.  The Results panel lists these and takes its rows from :meth:`table`;
    # tests/unit/test_combination_matrix.py checks each of them against the cases combined by
    # hand, for every kind of combination - a new table belongs here, and is then checked too.
    TABLES = {
        "Joint displacements": {"keys": ("Point",), "values": DOF_LABELS},
        "Joint reactions": {"keys": ("Point",), "values": REACTION_LABELS},
        "Frame forces": {"keys": ("Frame", "Station"), "values": FORCE_LABELS, "needs": "frame"},
        "Shell forces": {"keys": ("Element", "Node"), "values": SHELL_COMPONENTS},
        "Modal periods": {"keys": ("Mode",), "values": (), "modal": True},
        "Modal mass ratios": {"keys": ("Mode",), "values": (), "modal": True},
        "Story drifts": {"keys": ("Story", "Tower", "Direction"), "values": (), "magnitude": ("Drift",)},
        "Story shears": {"keys": ("Story", "Tower"), "values": ("VX", "VY", "P")},
        "Base reactions": {"keys": ("Case",), "values": REACTION_LABELS, "steps": True},
        "Spring forces": {"keys": ("Type", "Object", "Spring", "Joint"), "values": SPRING_FORCE_LABELS + SPRING_MOVE_LABELS,
                          "springs": True},
        "Spring totals": {"keys": ("Type", "Object"), "values": REACTION_LABELS, "springs": True},
    }

    def table(self, kind: str, case: str, frame: Optional[str] = None):
        """The rows of result table ``kind`` (a name of :attr:`TABLES`) for a case or a
        combination, in model units: a list of dicts, or - Shell forces - an array-backed
        :class:`ShellForcesTable`.  ``frame``: the frame of a Frame forces table."""
        if kind.startswith("Frame forces"):
            return self.frame_forces(frame, case).table() if frame else []
        if kind not in self.TABLES:
            raise ModelError("UNKNOWN_TABLE", f"No result table {kind!r}; the tables: {', '.join(self.TABLES)}")
        if kind == "Joint displacements":
            return self.joint_displacements(case)
        if kind == "Joint reactions":
            return self.joint_reactions(case)
        if kind == "Shell forces":
            return self.shell_forces_table(case)
        if kind == "Modal periods":
            return self.modal_periods(case)
        if kind == "Modal mass ratios":
            return self.modal_participating_mass_ratios(case)
        if kind == "Story drifts":
            return self.story_drifts(case)
        if kind == "Story shears":
            return self.story_shears(case)
        if kind == "Spring forces":
            return self.spring_forces(case)
        if kind == "Spring totals":
            return self.spring_totals(case)
        return self.base_reaction_rows(case)

    # ---------------------------------------------------------- export
    def to_dict(self, cases: Optional[Iterable[str]] = None, combinations: bool = True,
                shells: bool = False) -> dict:
        """The results as plain data (Export Results): per analysis case - and, with
        ``combinations``, per load combination - the joint displacements and reactions, the
        base reaction (6 components about the origin, max and min), frame forces and, with
        ``shells``, the shell forces table (the rows of the Shell forces table).  Envelope
        values have a ...Min column beside the maximum.  ``contents`` lists what is in it."""
        names = list(cases) if cases else list(self.cases)
        out = {"units": f"{self.U.force}-{self.U.length}",
               "contents": {"cases": "joint_displacements, joint_reactions, base_reaction, frame_forces"
                                     + (", spring_forces, spring_totals" if self.am.supports else "")
                                     + (", shell_forces" if shells else "") + ", modal tables (modal cases)",
                            "combinations": bool(combinations), "shell_forces": bool(shells),
                            "base_reaction": "FX FY FZ MX MY MZ about the global origin; max and min"},
               "cases": {}}

        def entry_of(n, kind):
            entry = {"type": kind}
            for key, fn in (("joint_displacements", lambda: self.joint_displacements(n)),
                            ("joint_reactions", lambda: self.joint_reactions(n)),
                            ("base_reaction", lambda: {"max": [float(v) for v in self.base_reaction_envelope(n).max],
                                                       "min": [float(v) for v in self.base_reaction_envelope(n).min]})):
                try:
                    entry[key] = fn()
                except Exception as exc:  # (a result this case does not have)
                    entry.setdefault("not_available", {})[key] = str(exc)
            if self.am.supports and kind != "Modal":
                for key, fn in (("spring_forces", self.spring_forces), ("spring_totals", self.spring_totals)):
                    try:
                        entry[key] = fn(n)
                    except Exception as exc:
                        entry.setdefault("not_available", {})[key] = str(exc)
            return entry

        for n in names:
            r = self.cases[n]
            entry = entry_of(n, r.type)
            entry["warnings"] = r.warnings
            if r.modal is not None and r.type == "Modal":
                entry["modal_periods"] = self.modal_periods(n)
                entry["modal_mass_ratios"] = self.modal_participating_mass_ratios(n)
            if r.type != "Modal":
                entry["frame_forces"] = [row for f in self.model.frames for row in self.frame_forces(f, n).table()]
                if shells and len(self.am.shells):
                    try:
                        entry["shell_forces"] = _table_rows(self.shell_forces_table(n))
                    except ModelError as exc:  # (a time history keeps none)
                        entry.setdefault("not_available", {})["shell_forces"] = str(exc)
            out["cases"][n] = entry
        if combinations and self.model.load_combinations:
            out["combinations"] = {}
            for n, combo in self.model.load_combinations.items():
                entry = entry_of(n, f"Combination ({combo.type})")
                try:
                    entry["frame_forces"] = [row for f in self.model.frames for row in self.frame_forces(f, n).table()]
                except Exception as exc:
                    entry.setdefault("not_available", {})["frame_forces"] = str(exc)
                if shells and len(self.am.shells):
                    try:
                        entry["shell_forces"] = _table_rows(self.shell_forces_table(n))
                    except Exception as exc:
                        entry.setdefault("not_available", {})["shell_forces"] = str(exc)
                out["combinations"][n] = entry
        return out


def _table_rows(table) -> list:
    """The rows of an array-backed result table (ShellForcesTable) as dicts of plain values."""
    out = []
    for r in range(len(table)):
        row = {}
        for c in table.columns(r):
            v = table.value(r, c)
            row[c] = float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, np.integer) else v)
        out.append(row)
    return out
