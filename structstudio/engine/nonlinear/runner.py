"""Run nonlinear static and time history load cases of a :class:`Model`."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..station_envelope import StationEnvelope
from ..drift_pairs import DriftEnvelope
from ..results import ShellEnvelope
import numpy as np
from scipy import sparse

from ...model.base import ModelError
from ..results import CaseResult
from ..solvers import _scale_load
from . import monitor as MON
from .analysis import (ConvergenceTest, Damping, GroundMotion, StaticAnalysis, StepFailed, TimeLoad, TransientAnalysis,
                       rayleigh_period_pair, EVENT_HALVINGS)
from ..springs import SpringEnvelope, SpringRows, SupportLink, support_links
from .elements import ElementNonConvergence
from .builder import NonlinearBuilder
from .domain import NonlinearDomain

_DOF = {"UX": 0, "UY": 1, "UZ": 2, "RX": 3, "RY": 4, "RZ": 5, "U1": 0, "U2": 1, "U3": 2, "R1": 3, "R2": 4, "R3": 5}


def _capacity_points(steps, on=0.0, way=0.0):
    """Where a pushover curve peaks and where it has failed.

    ``on``: the share of the case's own load that is on when it starts (left by the case it goes on from): the load is that
    and the load factor, "total" of each point (24 Dec 2026, Codex X1: the load factor alone is what the case adds - a hinge
    that failed in a second case was not seen, and a way back was no loss of strength).  ``way``: with ``on``, the sign of the
    control's movement under the load: strength is lost only while the structure goes on the way it is pushed.

    ``peak``: the step of the largest load factor (the capacity); ``strength_loss_20``: the
    first later step whose load factor is at or below 80 % of the peak (the conventional
    ultimate / failure point; None while the strength is kept); ``first_branch_hold``:
    the first step recorded after the arc-length solver held softening hinges on their
    loading branch (None if it never did); ``last``: the final step.  Each is a dict
    step / lambda / control (the monitored displacement, internal units) or None."""
    if not steps:
        return {"peak": None, "strength_loss_20": None, "first_branch_hold": None, "last": None}

    def pt(st):
        return {"step": st["step"], "lambda": float(st["lambda"]), "total": on + float(st["lambda"]), "control": st["control"]}
    lam = [abs(on + float(st["lambda"])) for st in steps]
    k = max(range(len(lam)), key=lam.__getitem__)
    loss = next((steps[j] for j in range(k + 1, len(steps)) if lam[j] <= 0.8 * lam[k] and _pushed_on(steps, k, j, on, way)),
                None) if lam[k] > 1e-12 else None
    hold = next((st for st in steps if st.get("branch_hold")), None)
    return {"peak": pt(steps[k]), "strength_loss_20": pt(loss) if loss else None,
            "first_branch_hold": pt(hold) if hold else None, "last": pt(steps[-1])}


def _pushed_on(steps, k, j, on, way) -> bool:
    """Whether step ``j`` is further along the way the load at step ``k`` pushes (a case that starts with load on it)."""
    if not on:
        return True
    a, b = steps[k]["control"], steps[j]["control"]
    return a is not None and b is not None and way * (on + float(steps[k]["lambda"])) * (b - a) > 0.0


ENERGIES = ("external_work", "internal_work", "damping_work", "kinetic")  # (kept step by step: ``energies`` of a history)
ENERGY_BALANCE_WARN = 0.05  # relative energy balance error of a time history above which it is warned


@dataclass
class NLState:
    """End state of a nonlinear case, used by cases that continue from it."""

    dom: NonlinearDomain
    factors: Dict[str, float]  # pattern multipliers applied at the end of the case
    ref_vector: Optional[np.ndarray] = None  # extra constant load (free) carried over


LOOP_POINTS = 20_000_000  # (hinges x saved steps kept of a time history: 160 MB; save fewer steps for more)
OUT_OF_BALANCE_AT, OUT_OF_BALANCE_WARN = 200, 0.05  # FNA: steps at which what its vectors leave out is measured; the share said


def _peaks(p: dict, x: np.ndarray, t: float) -> None:
    """The largest and the least of each component of x so far, and when (23 Dec 2026)."""
    x = np.array(x, float)
    if "max" not in p:
        p.update(max=x.copy(), min=x.copy(), t_max=np.full(x.shape, float(t)), t_min=np.full(x.shape, float(t)))
        return
    for k, better in (("max", x > p["max"]), ("min", x < p["min"])):
        p[k] = np.where(better, x, p[k])
        p["t_" + k] = np.where(better, float(t), p["t_" + k])


def _is_corot(g) -> bool:
    return (g or "").lower().replace("-", "").replace(" ", "").replace("_", "") in (
        "corotational", "corot", "largedisplacement", "largedisplacements", "pdeltalargedisplacements")


class NonlinearRunner:
    def __init__(self, engine):
        self.engine = engine
        self.model = engine.model
        self.am = engine.am
        self.asm = engine.asm
        self.states: Dict[str, NLState] = {}
        self.failures: Dict[str, str] = {}  # (22 Dec 2026) cases that stopped before their end: why
        self.live = None  # (progress inside a case: callback(fraction, text); raises to cancel)
        self.builder = NonlinearBuilder(self.model, self.am, self.asm)

    # ---------------------------------------------------------------- domain
    def _new_domain(self, geometry: str) -> NonlinearDomain:
        b = NonlinearBuilder(self.model, self.am, self.asm)
        frames = b.frames()
        links = b.links() + support_links(self.am, b, False)
        from .elements import AxialLimitFrame, ElasticHingeFrame, LimitedHingeFrame
        for fe in self.engine._limited_frames():  # tension / compression limits: an element of the domain
            e = frames.get(fe.el.id)
            if e is None:
                frames[fe.el.id] = AxialLimitFrame(fe, geometry)
            elif not isinstance(e, LimitedHingeFrame):  # (24 Dec 2026, Codex P0-02: before, left out with a warning)
                raise ModelError("UNSUPPORTED_TC_LIMITS",
                                 f"Frame {fe.el.object}: a tension / compression limit with fibers - remove the limit, or the "
                                 "fiber hinge or section")
        if _is_corot(geometry):
            # large displacements: every frame becomes an element of the domain
            for fe in self.asm.frames:
                if fe.el.id not in frames:
                    frames[fe.el.id] = ElasticHingeFrame(fe, [])
            if self.asm.shells:
                b.warnings.append("Corotational analysis: shell elements stay small-displacement (linear geometry)")
        walls = b.walls()
        dom = NonlinearDomain(self.asm, frames, links, geometry=geometry, walls=walls)
        for w in b.warnings:
            if w not in self.am.warnings:
                self.am.warnings.append(w)
        return dom

    def _check_initial(self, case) -> None:
        """(22 Dec 2026, Codex P0-2) A case does not continue from a case that stopped before its end: its loads
        are not all on the structure (a pushover on 55 % of the gravity load read as a result)."""
        why = self.failures.get(case.initial_case or "")
        if why:
            raise ModelError("INITIAL_CASE_STOPPED", f"Case {case.name} not run: its starting case {case.initial_case} "
                                                     f"stopped before its end ({why})")

    def _start(self, case, geometry: str) -> Tuple[NonlinearDomain, Dict[str, float], Optional[np.ndarray]]:
        if case.initial_case:
            self._check_initial(case)
            if case.initial_case not in self.states:
                raise ModelError("CASE_ORDER", f"Case {case.name!r}: initial case {case.initial_case!r} has not been "
                                               "run or is not a nonlinear case")
            st = self.states[case.initial_case]
            dom = st.dom.snapshot()
            dom.start_case()  # (P-M3 wall hinges: Table 10-19 at the axial force the case starts from)
            const = dict(st.factors)
            ref0 = None if st.ref_vector is None else st.ref_vector.copy()
        else:
            dom = self._new_domain(geometry)
            const, ref0 = {}, None
        dom.set_geometry(geometry)
        # (22 Dec 2026) the interacting hinges' forces are known to the case's equilibrium tolerance (their
        # comparison with the forces of a two-column table at one force: pmm_hinge.table_share)
        tol = float(getattr(case, "tolerance", 0.0) or 1e-6)
        for e in dom.nl_frames.values():
            for ch in getattr(e, "chinges", ()):
                ch.eq_tol = min(max(tol, 1e-9), 1e-3)
        return dom, const, ref0

    # ------------------------------------------------------------ recording
    def _base_reaction(self, reactions: Dict[int, np.ndarray], u_full: Optional[np.ndarray] = None) -> np.ndarray:
        tot = np.zeros(6)
        for nid, r in reactions.items():
            x = np.asarray(self.am.nodes[nid].xyz, float)
            tot[:3] += r[:3]
            tot[3:] += r[3:] + np.cross(x, r[:3])
        if u_full is not None:
            dist = self._distributed_reaction(u_full)
            if dist is not None:
                tot += dist
        return tot

    def _distributed_reaction(self, u_full: np.ndarray) -> Optional[np.ndarray]:
        """Resultant of the distributed supports (frame foundations), global, about the origin."""
        dist = None
        for fe in self.asm.frames:
            if getattr(fe.el, "foundation", None) is None:
                continue
            fr = fe.foundation_reaction_global(u_full[self.asm._element_dofs(fe.el.nodes)])
            if fr is not None:
                dist = fr.copy() if dist is None else dist + fr
        return dist

    def _state(self, dom: NonlinearDomain):
        u = dom.u
        uf = dom.full(u)
        R = dom.resisting_full(u)
        react = dom.reactions(uf, R, dom.F_full)
        return uf, react

    def _final_result(self, case, kind: str, dom: NonlinearDomain, history: dict) -> CaseResult:
        uf, react = self._state(dom)
        ef = dom.frame_end_forces(uf)
        res = CaseResult(case.name, kind, uf.reshape(-1, 6), react, ef, dom.frame_loads_scaled(),
                         dom.shell_resultants(uf))
        res.distributed_reaction = self._distributed_reaction(uf)
        res.diagnostics["nonlinear"] = True
        res.diagnostics["end_forces_exact"] = True
        res.history = history
        return res

    def _spring_memory(self, dom) -> dict:
        """The forces of the springs with memory at this state (those without follow from the displacements)."""
        if not any(isinstance(lk, SupportLink) for lk in dom.links):
            return {}
        if getattr(self, "_spring_rows", None) is None:
            self._spring_rows = SpringRows(self.am, self.asm)
        return {"spring_memory": self._spring_rows.memory_of(dom.links)}

    def _push_pattern(self, case, dom) -> Optional[dict]:
        """(22 Dec 2026) the push's reference lateral load and the lumped mass, summed per level (z), in the
        monitored direction (SI: N, kg, m): what EN 1998-1 Annex B (B.1-B.3) needs (normalised forces
        F_i = m_i Phi_i).  Joint loads of the patterns, acceleration and mode loads (member span loads are
        not in it: said by the user of it)."""
        d = str(case.monitored_dof or "UX").upper()
        if d not in ("UX", "UY", "UZ"):
            return None
        k = ("UX", "UY", "UZ").index(d)
        P = np.zeros(dom.n_full)
        for pat, sc in case.loads.items():
            try:
                P += sc * dom._pattern_vector(pat)
            except Exception:  # noqa: BLE001 (a pattern not in the model: refused elsewhere)
                pass
        M = np.asarray(dom.M_full, float)
        for dd, sc in case.acceleration_loads.items():
            if dd.upper() == d:
                e = np.zeros(dom.n_full)
                e[k::6] = 1.0
                P += -M * e * sc * self.am.gravity
        for mc, mode, sc in case.mode_loads:
            r = self.engine.results.get(mc)
            if r is None or r.modal is None:
                continue
            md = int(mode)
            kd = None
            if md <= 0:
                kd = k
                md = int(np.argmax(r.modal.mass_ratios[:, k])) + 1
            if not 1 <= md <= r.modal.n_modes:
                continue
            phi = r.modal.shapes[:, md - 1].copy()
            if kd is not None and r.modal.participation[md - 1, kd] < 0:
                phi = -phi
            phi /= max(np.abs(phi.reshape(-1, 6)[:, :3]).max(), 1e-300)
            P += sc * M * phi
        xyz = np.asarray(self.am.coords(), float)
        Pk, Mk = P[k::6], M[k::6]
        if not np.any(Pk) or not np.any(Mk):
            return None
        tol = 1e-6 * max(float(np.ptp(xyz[:, 2])), 1.0)
        levels: list = []
        for z, f, m in sorted(zip(xyz[:, 2], Pk, Mk)):
            if levels and abs(z - levels[-1][0]) <= tol:
                levels[-1][1] += f
                levels[-1][2] += m
            else:
                levels.append([float(z), float(f), float(m)])
        levels = [lv for lv in levels if lv[1] != 0.0 or lv[2] != 0.0]
        span = any(dom._elem_loads_cache.get(pat) for pat in case.loads) if hasattr(dom, "_elem_loads_cache") else False
        return {"direction": d, "z": [lv[0] for lv in levels], "force": [lv[1] for lv in levels],
                "mass": [lv[2] for lv in levels], "span_loads": bool(span)}

    def _rigid_modes(self, dom) -> np.ndarray:
        """Unit motions of the whole structure along and about the global axes, free coordinates (n, 6)."""
        asm = self.asm
        return np.array([asm.influence_vector_reduced(d)[asm.dofs.free] for d in ("UX", "UY", "UZ", "RX", "RY", "RZ")]).T

    # ===================================================== nonlinear static
    def nonlinear_static(self, case) -> CaseResult:
        U = self.model.units
        self._reject_prescribed(case, case.loads)
        dom, const, ref0 = self._start(case, case.geometric_nonlinearity)
        unload = (getattr(case, "hinge_unloading", None) or "Redistribute").lower()
        redistribute = unload.startswith("redis")
        dom.set_drop_mode("redistribute" if redistribute else "regularise")
        test = ConvergenceTest("Relative", case.tolerance, case.max_iterations)
        # extra reference loads (acceleration / mode)
        ref_vec = np.zeros(dom.n)
        for d, sc in case.acceleration_loads.items():
            ref_vec += -(dom.M @ dom.influence(d.upper())) * sc * self.am.gravity
        for mc, mode, sc in case.mode_loads:
            r = self.engine.results.get(mc)
            if r is None or r.modal is None:
                raise ModelError("CASE_ORDER", f"Case {case.name!r}: modal case {mc!r} must be run first")
            k_dir = None
            if int(mode) <= 0:
                # (20 Dec 2026) mode 0: the fundamental mode in the monitored direction - the one
                # of the largest mass ratio in it (DPT 1303-57 5.3.3.2.4: the push load follows the
                # fundamental mode shape in the direction considered), its sign the one of a
                # positive participation in that direction
                k_dir = ("UX", "UY", "UZ").index(case.monitored_dof.upper()) \
                    if case.monitored_dof.upper() in ("UX", "UY", "UZ") else 0
                mode = int(np.argmax(r.modal.mass_ratios[:, k_dir])) + 1
            if not 1 <= int(mode) <= r.modal.n_modes:
                raise ModelError("MODE_LOAD", f"Case {case.name!r}: mode {int(mode)} of {mc!r}, which found "
                                              f"{r.modal.n_modes} modes")
            phi = r.modal.shapes[:, int(mode) - 1].copy()
            if k_dir is not None and r.modal.participation[int(mode) - 1, k_dir] < 0:
                phi = -phi
            tr = phi.reshape(-1, 6)[:, :3]
            phi /= max(np.abs(tr).max(), 1e-300)
            ref_vec += sc * (dom.AfreeT @ (dom.M_full * phi))
        sa = StaticAnalysis(dom, const, case.loads, test=test, max_subdivisions=case.max_subdivisions,
                            ref_vector=ref_vec if np.any(ref_vec) else None, const_vector=ref0)
        sa._set_lambda(0.0)
        push_pattern = self._push_pattern(case, dom)
        P, F0 = sa.ref_load(), None
        sa._set_lambda(0.0)
        F0 = sa._F
        PP = float(P @ P)
        on = float(F0 @ P) / PP if case.initial_case and PP > 0.0 else 0.0  # (of this case's load, on already)
        on = 0.0 if abs(on) < 1e-9 else on
        steps = []
        disps = []
        ctrl_c = None
        if case.monitored_point:
            nid = self.am.point_to_node.get(case.monitored_point)
            if nid is None:
                raise ModelError("UNKNOWN_POINT", f"Case {case.name!r}: monitored point {case.monitored_point!r}")
            ctrl_c = dom.free_row(nid, _DOF[case.monitored_dof.upper()])
        way = 1.0  # (the control's movement under the load: by the load on it, else by the load's resultant that way)
        if on and ctrl_c is not None:
            w = float(ctrl_c @ P)
            if w == 0.0:
                w = float(dom.influence(case.monitored_dof.upper()) @ P)
            way = -1.0 if w < 0.0 else 1.0
        failed = None
        failure = None
        n = max(int(case.n_steps), 1)
        # (23 Dec 2026, Codex P1-01) what the case asked for, kept with what it came to
        disp = case.control.lower().startswith("disp")
        asked = {"control": "displacement" if disp else "load", "steps": n, "target": float(case.target_displacement) if disp else 1.0,
                 "start": float(ctrl_c @ dom.u) if ctrl_c is not None else None}
        asked["resultant"] = [float(dom.influence(d) @ P) for d in ("UX", "UY", "UZ")]  # (of the case's own load, at 1)
        mon = dom.monitor = MON.Monitor(case.name, n, self.live)

        held = [0]

        def state_now(k):
            uf, react = self._state(dom)
            return uf, {"step": k, "lambda": sa.lam, **self._spring_memory(dom),
                        "control": float(ctrl_c @ dom.u) if ctrl_c is not None else None,
                        "base_reaction": self._base_reaction(react, uf), "hinges": dom.hinge_results(),
                        "walls": dom.wall_results()}

        # (24 Dec 2026, Codex X1) the state the case starts from, as it is: at the end of the case before, along this case's
        # own control direction
        start_state = state_now(0)[1]

        def record():
            uf, st = state_now(len(steps) + 1)
            if len(sa.branch_events) > held[0]:  # this step follows an arc-length branch hold
                held[0] = len(sa.branch_events)
                st["branch_hold"] = True
            steps.append(st)
            if case.save_steps.lower().startswith("mult"):
                disps.append(uf.reshape(-1, 6).copy())
                # (21 Dec 2026) the frame elements' local end forces at the step (Performance Check: the
                # shear of each member at a step)
                try:
                    st["end_forces"] = dom.frame_end_forces(uf).astype(np.float32)
                except Exception:  # noqa: BLE001 (kept without: the check says so)
                    pass

        n_released = [0]

        def release_drops(disp_control: bool):
            """CSI-style vertical strength drops: hinges that passed a drop in the last
            step keep their strength; release it now in sub-steps (25 % to start,
            halved on failure) with the control displacement (or the load) held,
            so the structure redistributes / sheds the load."""
            if not redistribute:
                return
            dl = 0.25
            for _ in range(2000):
                pend = dom.pending_drops()
                if not pend:
                    return
                lam0 = sa.lam
                for m, pt, key, lev in pend:
                    m.set_level(pt, key, min(1.0, lev + dl))
                ok = False
                for alg in ("Newton", "AcceleratedNewton"):
                    try:
                        if disp_control:
                            sa._disp_increment(ctrl_c, 0.0, alg)
                        else:
                            sa._load_increment(0.0, alg)
                        ok = True
                        break
                    except (StepFailed, ElementNonConvergence, np.linalg.LinAlgError, FloatingPointError):
                        dom.revert()
                        sa.lam = lam0
                        sa._set_lambda(lam0)
                if ok:
                    dom.commit()
                    n_released[0] += 1
                    record()
                    dl = min(2.0 * dl, 1.0)
                else:
                    for m, pt, key, lev in pend:
                        m.set_level(pt, key, lev)
                    dl *= 0.5
                    if dl < 1.0 / 512:
                        raise ModelError("NONCONVERGENCE", "the structure cannot redistribute the load released by "
                                                           "a hinge strength drop (mechanism)")
            raise ModelError("NONCONVERGENCE", "hinge strength drops: too many redistribution sub-steps")

        events = []

        def note(kind, hinges):
            """(24 Dec 2026, Codex P1-3) What happened and where on the curve, whatever the number of steps."""
            uf, react = self._state(dom)
            events.append({"kind": kind, "lambda": sa.lam, "control": float(ctrl_c @ dom.u) if ctrl_c is not None else None,
                           "base_reaction": self._base_reaction(react, uf),
                           "hinges": [dict(h, frame=self.am.frames[h["element"]].object) for h in hinges]})

        def on_yield():
            note("first yield", dom.yielded(trial=True))

        if dom.yielded():  # (in the case it goes on from)
            events.append({"kind": "first yield", "before": True})
        else:
            sa.on_yield = on_yield

        def on_drop():
            """A hinge at a drop within the step: that state kept, the drop let go there."""
            record()
            try:
                release_drops(disp)
            except ModelError as exc:
                exc.final = True  # (no way on: not to be followed by arc length)
                raise

        def yielded_late():
            """Yielded where it could not be found (a step followed by its arc length): at the end of that step."""
            if sa.on_yield is not None and dom.yielded():
                note("first yield", dom.yielded())
                events[-1]["within_step"] = True
                sa.on_yield = None

        if redistribute:
            sa.on_drop = on_drop
        try:
            if case.control.lower().startswith("disp"):
                if ctrl_c is None:
                    raise ModelError("MONITORED_POINT", f"Case {case.name!r}: displacement control needs a monitored point")
                target = case.target_displacement * U.factor("length" if case.monitored_dof.upper().startswith("U")
                                                             else "dimensionless")
                start = float(ctrl_c @ dom.u)
                du = (target - start) / n
                sa.on_substep = record  # arc-length steps through strength drops are recorded too
                for k_step in range(n):
                    mon.step = k_step + 1
                    before = len(steps)
                    # (23 Dec 2026, Codex P1-01) to the step's own displacement: where the last one had to stop past its
                    # own (arc-length), every later step, the target too, was past it by as much
                    left = start + (k_step + 1) * du - float(ctrl_c @ dom.u)
                    if left * du <= 1e-9 * du * du:
                        continue
                    sa.disp_step(ctrl_c, du if abs(left - du) <= 1e-9 * abs(du) else left)
                    if len(steps) == before or abs(float(ctrl_c @ dom.u) - steps[-1]["control"]) > 1e-12:
                        record()
                    release_drops(True)
                    yielded_late()
            else:
                for k_step in range(n):
                    mon.step = k_step + 1
                    sa.load_step(1.0 / n)
                    record()
                    release_drops(False)
                    yielded_late()
        except ModelError as exc:
            if exc.code != "NONCONVERGENCE":
                if case.stop_on_failure or not steps:
                    raise
                failed = exc.message
            else:
                mon.callback = None
                dom.revert()
                disp = case.control.lower().startswith("disp")
                fl = U.factor("length") if case.monitored_dof.upper().startswith("U") else 1.0
                last = steps[-1]["lambda"] if steps else 0.0
                if abs(sa.lam - last) > 1e-9 * max(1.0, abs(last)) and not disp:
                    record()  # (the part of the step that converged: how far the load came)
                failure = MON.failure(dom, mon, load_control=not disp, lam=sa.lam,
                                      control=float(ctrl_c @ dom.u) / fl if ctrl_c is not None else None,
                                      target=case.target_displacement if disp else 1.0,
                                      iterations=int(sum(sa.iterations)), tolerance=case.tolerance,
                                      P=sa.ref_load(), reason=exc.message)
                failed = MON.message(failure, U.length if case.monitored_dof.upper().startswith("U") else "rad")
                if case.stop_on_failure or not steps:
                    raise ModelError("NONCONVERGENCE", f"Case {case.name}: stopped at {failed} [{exc.message}]") from exc
        finally:
            dom.monitor = None
        history = {"kind": "NonlinearStatic", "start": start_state, "steps": steps, "control_dof": case.monitored_dof,
                   "push_pattern": push_pattern,
                   "monitored_point": case.monitored_point, "failed": failed, "failure": failure, "log": sa.log[-20:],
                   "events": events, "iterations": sa.iterations, "hinge_unloading": "Redistribute" if redistribute else "Regularised",
                   "drop_substeps": n_released[0], "asked": asked, "tolerance": case.tolerance, "halvings": sa.halvings,
                   "arc_steps": sum("arc-length: control" in x for x in sa.log)}
        try:  # (the unbalance of the last state, over the forces in it)
            R = dom.resisting(dom.u, tangent=False)[0]
            history["unbalance"] = float(np.linalg.norm(sa._F - R) / max(np.linalg.norm(sa._F) + np.linalg.norm(R), 1e-300))
        except Exception:  # noqa: BLE001 (a state it cannot give)
            history["unbalance"] = None
        if disps:
            history["displacements"] = np.array(disps)
        history.update(self._spring_memory(dom))
        res = self._final_result(case, "NonlinearStatic", dom, history)
        if failed:
            res.warnings.append(f"Case {case.name}: stopped before the end - {failed}")
            self.failures[case.name] = failed
        fell = sorted({(self.am.frames[x["element"]].object, x["name"]) for st in steps for x in st["hinges"]
                       if x.get("fell")})
        if fell:  # (22 Dec 2026, Codex P0-04)
            res.warnings.append(
                f"Case {case.name}: {len(fell)} hinge(s) lost strength within one step, where the member unloads into them "
                f"faster than their curve falls (snap-back) - the steps have no point on that part of the curve: "
                + ", ".join(f"{a} ({b})" for a, b in fell[:4]) + (" ..." if len(fell) > 4 else ""))
        cap = _capacity_points(steps, on, way)
        history["capacity_points"], history["load_on_at_start"] = cap, on
        history["fibers"] = dom.fiber_states()
        if cap.get("peak") and steps and abs(cap["peak"]["total"]) > 0:
            # (23 Dec 2026, Codex's retest) held at its displacement a structure without strength is still "in balance" - with
            # no load on it: the case goes on to its target, but that is no capacity
            none = 1e-6 * abs(cap["peak"]["total"])
            k = len(steps)
            while k > 0 and abs(on + steps[k - 1]["lambda"]) <= none:
                k -= 1
            if cap["peak"]["step"] <= k < len(steps) and _pushed_on(steps, cap["peak"]["step"] - 1, k, on, way):
                st = steps[k]
                history["no_strength"] = {"step": k + 1, "control": st["control"]}
                res.warnings.append(f"Case {case.name}: nothing carries the load from step {k + 1} on - a collapse, "
                                    "though the target displacement was reached")
        if cap.get("peak") and (cap.get("strength_loss_20") or cap.get("first_branch_hold")):
            is_u = case.monitored_dof.upper().startswith("U")
            fl = U.factor("length") if is_u else 1.0
            unit = U.length if is_u and hasattr(U, "length") else ""

            def at(pt):
                d = "" if pt["control"] is None else f", displacement {pt['control'] / fl:.4g} {unit}".rstrip()
                more = f" ({pt['total']:.4g} with the load on at the start)" if on else ""
                return f"step {pt['step']}{d}, load factor {pt['lambda']:.4g}{more}"
            msg = f"Case {case.name}: peak capacity at {at(cap['peak'])}"
            if cap.get("strength_loss_20"):
                msg += (f"; the strength has dropped to 80% of the peak at {at(cap['strength_loss_20'])} - the usual "
                        "definition of the ultimate (failure) point; the curve beyond it is post-failure response")
            if cap.get("first_branch_hold"):
                msg += (f"; from {at(cap['first_branch_hold'])} the curve rests on the solver's branch hold "
                        "(see the next warning)")
            res.warnings.append(msg)
        if sa.shared:  # (24 Dec 2026, Codex D2)
            history["shared"] = True
            res.warnings.append(f"Case {case.name}: members in line with each other are all at their limits - how the movement is shared "
                                "between them is not unique (taken by their elastic stiffness); the forces are")
        if sa.branch_events:
            history["branch_events"] = list(sa.branch_events)
            res.warnings.append(f"Case {case.name}: in {len(sa.branch_events)} arc-length substep(s) after a strength "
                                "drop the softening hinges were held on their loading branch (no unloading) so that "
                                "the continuation could converge - a branch choice of the solver, not of the hinge "
                                "law; check the capacity curve around these steps")
        res.diagnostics["iterations"] = int(sum(sa.iterations))
        # state for dependent cases: all loads now constant at their final value
        final = dict(const)
        for p, s in case.loads.items():
            final[p] = final.get(p, 0.0) + sa.lam * s
        extra = None
        if np.any(ref_vec) or ref0 is not None:
            extra = (ref0 if ref0 is not None else 0.0) + sa.lam * ref_vec
        dom.v_fna = np.zeros(dom.n)  # a static case ends at rest
        dom.a_dyn = np.zeros(dom.n)
        self.states[case.name] = NLState(dom, final, extra)
        return res

    # ======================================================= time history
    def _reject_prescribed(self, case, patterns) -> None:
        """Ground (support) displacements are applied by the linear static solver only:
        a nonlinear / time-history case of such a pattern is refused, not run without them."""
        pats = {p for p in patterns if p}
        for node in self.am.nodes:
            for pat, dg in (node.ground_disp or {}).items():
                if pat in pats and dg is not None and np.any(np.asarray(dg) != 0):
                    raise ModelError("NOT_IMPLEMENTED",
                                     f"Case {case.name!r}: load pattern {pat!r} has a ground (support) displacement "
                                     f"at {node.point or f'node {node.id}'}; prescribed displacements are applied "
                                     "by linear static cases only - this case type cannot use them yet")

    def _ground_and_loads(self, case):
        U = self.model.units
        ground, tloads = [], []
        self._reject_prescribed(case, [ld.name for ld in case.loads if not ld.type.lower().startswith("acc")])
        for ld in case.loads:
            fn = self.model.functions.get(ld.function)
            if fn is None or not hasattr(fn, "times"):
                raise ModelError("UNKNOWN_FUNCTION", f"Case {case.name!r}: time function {ld.function!r} not found")
            t = np.asarray(fn.times, float)
            v = np.asarray(fn.values, float)
            if t.size > 1 and getattr(case, "dt", None):
                dts = np.diff(t)
                dts = dts[dts > 0]
                if dts.size and float(case.dt) > 1.000001 * float(dts.min()):
                    self.am.warnings.append(f"Case {case.name}: time step {float(case.dt):g} s is larger than the "
                                            f"sampling interval {float(dts.min()):g} s of function {ld.function}; "
                                            "the record between steps is not followed (peaks can be missed)")
            if ld.type.lower().startswith("acc"):
                a = math.radians(ld.angle)
                s = ld.scale * U.factor("acceleration")
                name = ld.name.upper()
                if name in ("U1", "UX"):
                    comps = {"UX": math.cos(a) if name == "U1" else 1.0, "UY": math.sin(a) if name == "U1" else 0.0}
                elif name in ("U2", "UY"):
                    comps = {"UX": -math.sin(a) if name == "U2" else 0.0, "UY": math.cos(a) if name == "U2" else 1.0}
                elif name in ("U3", "UZ"):
                    comps = {"UZ": 1.0}
                else:
                    raise ModelError("TH_DIRECTION", f"Unknown acceleration direction {ld.name!r}")
                for d, c in comps.items():
                    if abs(c) > 1e-14:
                        ground.append(GroundMotion(d, t, v, s * c))
            else:
                if ld.name not in self.model.load_patterns:
                    raise ModelError("UNKNOWN_PATTERN", f"Case {case.name!r}: load pattern {ld.name!r}")
                tloads.append(TimeLoad(ld.name, t, v, ld.scale))
        return ground, tloads

    def _modes(self, dom: NonlinearDomain, n_modes: int):
        """Eigenpairs of the domain (initial stiffness), free coordinates, mass normalised."""
        K = dom.initial_stiffness()
        w2, phi = self.engine.kernel.eigen(K, dom.M, n_modes)
        bad = ~np.isfinite(w2) | (w2 < 0)
        if np.any(bad):  # never turned into zero-frequency (rigid) modes for damping / FNA
            raise ModelError("NEGATIVE_EIGENVALUE",
                             f"{int(bad.sum())} eigenvalue(s) of the initial stiffness are negative or not finite "
                             f"(lowest {float(np.min(w2)):.4g} rad^2/s^2): the stiffness or the mass is not positive")
        return np.sqrt(w2), phi

    def _auto_pair(self, case, periods, second: int):
        """The two periods of automatic Rayleigh damping (rayleigh_period_pair), what was
        done about equal ones said with the case."""
        T1, T2, why = rayleigh_period_pair(periods, second)
        if why:
            note = f"Case {case.name}: {why}"
            if note not in self.am.warnings:
                self.am.warnings.append(note)
        return T1, T2

    def _damping(self, case, dom: NonlinearDomain) -> Damping:
        kind = (case.damping or "None").lower()
        if kind == "none":
            return Damping()
        z = case.damping_ratio
        if kind == "modal":
            nm = 12
            if case.modal_case and case.modal_case in self.model.load_cases:
                nm = getattr(self.model.load_cases[case.modal_case], "max_modes", 12)
            om, phi = self._modes(dom, nm)
            keep = om > 0
            return Damping(modal_ratio=z, modal_shapes=phi[:, keep], modal_omegas=om[keep])
        if case.mass_coefficient is not None or case.stiffness_coefficient is not None:
            return Damping(case.mass_coefficient or 0.0, case.stiffness_coefficient or 0.0, *self._damping_stiffness(case))
        if case.damping_periods:
            T1, T2 = case.damping_periods
        else:
            om, phi = self._modes(dom, 12)
            keep = om > 0
            om, phi = om[keep], phi[:, keep]
            if len(om) < 2:
                T1, T2, why = rayleigh_period_pair(2 * math.pi / om, 1)
            else:
                T = 2 * math.pi / om
                # second period: the mode where 90 % of the lateral mass participates
                rx, ry = dom.influence("UX"), dom.influence("UY")
                mx = float(rx @ (dom.M @ rx)) or 1.0
                my = float(ry @ (dom.M @ ry)) or 1.0
                cx = np.cumsum((phi.T @ (dom.M @ rx)) ** 2) / mx
                cy = np.cumsum((phi.T @ (dom.M @ ry)) ** 2) / my
                c = np.minimum(cx, cy) if my > 1.0 and mx > 1.0 else np.maximum(cx, cy)
                k = int(np.argmax(c >= 0.9)) if np.any(c >= 0.9) else len(T) - 1
                # (the two must be two periods: a structure alike in X and Y has its first
                # modes at one - CS03)
                T1, T2, why = rayleigh_period_pair(T, max(k, 1))
            if why:
                self._damping_note = f"Case {case.name}: {why}"
                if self._damping_note not in self.am.warnings:
                    self.am.warnings.append(self._damping_note)
        d = Damping.rayleigh_from_periods(z, T1, z, T2)
        d.stiffness, d.mix = self._damping_stiffness(case)
        return d

    def _damping_stiffness(self, case) -> Tuple[str, float]:
        """The stiffness of the stiffness-proportional damping: the case's, or - with frame hinges - the model's (Analysis
        Model for Nonlinear Hinges, 23 Dec 2026)."""
        o = self.model.options
        kind = getattr(o, "hinge_damping", "") if any(f.hinges for f in self.model.frames.values()) else ""
        return {"initial": "initial", "tangent": "current", "mixed": "mixed"}.get(kind, case.rayleigh_stiffness), float(
            getattr(o, "hinge_damping_f0", 0.5))

    def time_history(self, case) -> CaseResult:
        meth = case.method.lower().replace(" ", "").replace("-", "")
        if getattr(case, "dt_check", False) and meth.startswith("direct"):
            return self._time_history_dt_check(case)
        if meth in ("fna", "fastnonlinear", "fastnonlinearanalysis"):
            return self.fna_time_history(case)
        if meth.startswith("modal"):
            return self.modal_time_history(case)
        geom = case.geometric_nonlinearity if case.nonlinear else "None"
        dom, const, ref0 = self._start(case, geom)
        dom.set_drop_mode("regularise")  # time cannot be held: drops keep a finite slope
        if not case.nonlinear:
            # linear direct integration: elastic members, zero initial conditions (CSI linear cases)
            if case.initial_case:
                self.am.warnings.append(f"Case {case.name}: a linear time history starts from zero initial "
                                        "conditions; initial case ignored")
            b = NonlinearBuilder(self.model, self.am, self.asm)
            dom = NonlinearDomain(self.asm, {}, b.linear_links() + support_links(self.am, b, True), geometry="None",
                                  linear_springs=True)
            const, ref0 = {}, None
        ground, tloads = self._ground_and_loads(case)
        damp = self._damping(case, dom)
        test = ConvergenceTest("Relative", case.tolerance, case.max_iterations)
        ta = TransientAnalysis(dom, const, ground, tloads, damp, integrator=case.integrator, gamma=case.gamma,
                               beta=case.beta, alpha=case.alpha, test=test, max_subdivisions=case.max_subdivisions,
                               const_vector=ref0)
        if case.nonlinear and case.initial_case:  # continue the motion of a dynamic initial case
            v0 = getattr(dom, "v_fna", None)
            if v0 is not None and len(v0) == dom.n:
                ta.v = np.array(v0, float)
                ta.a = ta._initial_acceleration(ta._F_prev)  # equilibrium with that velocity
                ta.energy["kinetic"] = ta.energy["_kinetic0"] = 0.5 * float(ta.v @ (ta.M @ ta.v))
        # monitors
        mon = []
        for p in case.monitor_points:
            nid = self.am.point_to_node.get(p)
            if nid is None:
                raise ModelError("UNKNOWN_POINT", f"Case {case.name!r}: monitor point {p!r}")
            mon.append(nid)
        if not mon:
            mon = [c.master for c in self.am.constraints] if self.am.constraints else []
            if self.am.n_nodes <= 400:
                mon = sorted(set(mon) | set(range(self.am.n_nodes)))
        mon = np.array(mon, dtype=int)
        n_full_nodes = self.am.n_nodes
        times, D, V, A, BR, AG = [], [], [], [], [], []
        dmax = np.full((n_full_nodes, 6), -np.inf)
        dmin = np.full((n_full_nodes, 6), np.inf)
        fmax = fmin = None
        rmax: Dict[int, np.ndarray] = {}
        rmin: Dict[int, np.ndarray] = {}
        sta = StationEnvelope(self.asm, self.am)  # section forces at every step
        drifts = DriftEnvelope(self.model, self.am, mon)  # story drifts at every step (not only the saved ones)
        shl = ShellEnvelope(self.asm, case.n_steps, dom.shell_resultants)  # shell resultants at every step (budget)
        spr = SpringEnvelope(self.am, self.asm, linear=not case.nonlinear)
        bpk = {}  # base resultant at every step (not only the saved ones)
        dt = float(case.dt)
        every = max(int(case.save_every), 1)
        loops, n_hinges = [], len(dom.hinge_points())  # (each hinge's force and deformation at the saved steps)
        keep_loops = 0 < n_hinges * (int(case.n_steps) // every + 1) <= LOOP_POINTS
        failed = failure = None

        rigid = self._rigid_modes(dom) if damp.alpha_m or damp.beta_k or damp.modal_shapes is not None else None
        BD, dpk, cpk, EN = [], {}, {}, []

        def record(k):
            """``k`` None: within a step (its peaks only)."""
            uf, react = self._state(dom)
            u6 = uf.reshape(-1, 6)
            nonlocal fmax, fmin
            np.maximum(dmax, u6, out=dmax)
            np.minimum(dmin, u6, out=dmin)
            drifts.update(u6)
            shl.update(uf)
            spr.update(uf, dom.links)
            ef = dom.frame_end_forces(uf)
            fmax = ef.copy() if fmax is None else np.maximum(fmax, ef)
            fmin = ef.copy() if fmin is None else np.minimum(fmin, ef)
            sta.update(ef, dom.frame_loads_scaled())
            for nid, r in react.items():
                rmax[nid] = np.maximum(rmax.get(nid, r), r)
                rmin[nid] = np.minimum(rmin.get(nid, r), r)
            br = self._base_reaction(react, uf)
            _peaks(bpk, br, ta.t)
            bd = None
            if rigid is not None:  # (the supports' share of the damping: with the reactions it balances the inertia)
                bd = -(rigid.T @ ta.damping_force())
                _peaks(dpk, bd + br, ta.t)
                _peaks(cpk, bd, ta.t)
            if k is not None and k % every == 0:
                if bd is not None:
                    BD.append(bd)
                times.append(ta.t)
                EN.append([ta.energy[x] for x in ENERGIES])
                D.append(u6[mon].copy())
                V.append(dom.full(ta.v).reshape(-1, 6)[mon].copy())
                A.append(dom.full(ta.a).reshape(-1, 6)[mon].copy())
                BR.append(br)
                AG.append([ta.ground_accel(ta.t).get(d, 0.0) for d in ("UX", "UY", "UZ")])
                if keep_loops:
                    loops.append(dom.hinge_points())

        record(0)
        ta.on_substep = lambda: record(None)
        watch = dom.monitor = MON.Monitor(case.name, int(case.n_steps), self.live)
        try:
            for k in range(1, int(case.n_steps) + 1):
                watch.step = k
                try:
                    ta.step(dt, k * dt)
                except ModelError as exc:
                    failed, failure = exc.message, MON.failure_in_time(dom, ta.t, exc.message)
                    self.failures[case.name] = f"t = {ta.t:.4g} s"
                    break
                record(k)
        finally:
            dom.monitor = None
        hist = {"kind": "TimeHistory", "time": np.array(times), "monitor_nodes": mon.tolist(),
                "displacements": np.array(D), "velocities": np.array(V), "accelerations": np.array(A),
                "ground_acceleration": np.array(AG), "base_reaction": np.array(BR),
                "envelope": {"disp_max": dmax, "disp_min": dmin, "frame_max": fmax, "frame_min": fmin,
                             "react_max": rmax, "react_min": rmin, "stations": sta.as_dict(),
                             "base_max": bpk.get("max"), "base_min": bpk.get("min"),
                             "base_t_max": bpk.get("t_max"), "base_t_min": bpk.get("t_min"), "steps": "all",
                             **drifts.as_dict(), **shl.as_dict(), **spr.as_dict()},
                **self._spring_memory(dom),
                "hinges": dom.hinge_results(), "fibers": dom.fiber_states(), "hinge_loops": np.array(loops) if loops else None,
                "walls": dom.wall_results(), "failed": failed, "failure": failure, "log": ta.log[-20:],
                "iterations": ta.iterations,
                "damping": {"alpha_m": damp.alpha_m, "beta_k": damp.beta_k, "stiffness": damp.stiffness,
                            "modal_ratio": damp.modal_ratio},
                "integrator": {"requested": case.integrator, "effective": ta.integrator, "gamma": ta.gamma,
                               "beta": ta.beta, "alpha": ta.alpha},
                "algorithm_stats": {k: (len(v) if isinstance(v, list) else v) for k, v in ta.stats.items()},
                "equilibrium": "converged at every step" if not failed else "stopped (not converged)",
                "energy_balance": ta.energy_balance(), "energies": np.array(EN),
                "base_damping": np.array(BD) if BD else None, "base_total": dpk or None, "base_damping_peaks": cpk or None, "halved": ta.events, "halvings": ta.halvings,
                "asked": {"control": "time", "steps": int(case.n_steps), "dt": dt}, "tolerance": case.tolerance,
                "temporal_check": {"status": "not checked (set dt_check to compare with dt/2)"}}
        kind = "NonlinearTimeHistory" if case.nonlinear else "LinearTimeHistory"
        res = self._final_result(case, kind, dom, hist)
        for w in ta.integrator_warnings:
            res.warnings.append(f"Case {case.name}: {w}")
        eb = hist["energy_balance"]["relative_error"]
        if eb is not None and eb > ENERGY_BALANCE_WARN and not failed:
            res.warnings.append(f"Case {case.name}: energy balance error {100 * eb:.1f}% of the largest energy term "
                                "(kinetic + internal + damping work - external work) - numerical dissipation of "
                                "the integrator or a time step too coarse for the nonlinear response; compare "
                                "with a smaller dt")
        if failed:
            res.warnings.append(f"Case {case.name}: stopped at t = {ta.t:.4f} s ({failed})")
        final = dict(const)
        for tl in tloads:
            final[tl.pattern] = final.get(tl.pattern, 0.0) + tl(ta.t)
        dom.v_fna = np.array(ta.v, float)  # velocity / acceleration at the end: a following
        dom.a_dyn = np.array(ta.a, float)  # dynamic case continues the motion
        self.states[case.name] = NLState(dom, final, ref0)
        return res

    def _time_history_dt_check(self, case) -> CaseResult:
        """Run the case, then again with dt/2 (same duration, results at the same times),
        and report the difference of the monitored translations: an estimate of the
        time-step error that equilibrium convergence does not measure.  The case's own
        results are those of the given dt; nothing about the model is changed."""
        import dataclasses
        main = self.time_history(dataclasses.replace(case, dt_check=False))
        state = self.states.get(case.name)
        half_case = dataclasses.replace(case, dt_check=False, dt=case.dt / 2.0, n_steps=2 * int(case.n_steps),
                                        save_every=2 * max(int(case.save_every), 1))
        try:
            half = self.time_history(half_case)
        finally:
            if state is not None:
                self.states[case.name] = state
        h0, h1 = main.history, half.history
        n = min(len(h0["time"]), len(h1["time"]))
        check = {"dt_s": float(case.dt), "dt_half_s": float(case.dt) / 2.0, "compared_samples": int(n),
                 "tolerance": float(case.dt_check_tolerance)}
        if h0.get("failed") or h1.get("failed") or n == 0:
            check.update(status="not available (a run stopped)", relative_difference=None)
        else:
            d0 = np.asarray(h0["displacements"])[:n, :, :3]
            d1 = np.asarray(h1["displacements"])[:n, :, :3]
            if not np.allclose(np.asarray(h0["time"])[:n], np.asarray(h1["time"])[:n], rtol=0, atol=1e-9 * case.dt * n):
                check.update(status="not available (output times differ)", relative_difference=None)
            else:
                scale = float(np.max(np.abs(d1))) if d1.size else 0.0
                diff = float(np.max(np.abs(d0 - d1))) if d1.size else 0.0
                rel = diff / scale if scale > 0 else None
                check.update(max_abs_difference=diff, peak_abs_displacement=scale, relative_difference=rel,
                             status=("N/A (no displacement)" if rel is None else
                                     "within tolerance" if rel <= case.dt_check_tolerance else "above tolerance"))
                if rel is not None and rel > case.dt_check_tolerance:
                    main.warnings.append(f"Case {case.name}: dt = {case.dt:g} s and dt/2 differ by {100 * rel:.2f}% "
                                         f"of the peak monitored displacement (tolerance "
                                         f"{100 * case.dt_check_tolerance:g}%) - the time step is too coarse for "
                                         "this accuracy")
        h0["temporal_check"] = check
        return main

    # ------------------------------------------------- FNA (Wilson 2002)
    def _fna_basis(self, dom: NonlinearDomain, K0, n_modes: int, ground):
        """Load-dependent basis: eigenvectors of the initial stiffness plus the static
        response to unit deformations of every nonlinear link DOF and to the ground
        inertia loads, orthonormalised by a Rayleigh-Ritz solution (CSI recommends
        Ritz vectors started from the link deformation loads)."""
        from scipy.sparse.linalg import splu
        om, phi = self._modes(dom, n_modes)
        cols = [phi]
        lu = None
        try:
            lu = splu(sparse.csc_matrix(K0))
        except RuntimeError:
            lu = None
        if lu is not None:
            loads = []
            for e in dom.links:
                for i in e.dofs_used:
                    f = np.zeros(dom.n)
                    np.add.at(f, e._cols, e._E.T @ e.Tg[i])
                    if np.any(f):
                        loads.append(f)
            for g in ground:
                loads.append(dom.M @ dom.influence(g.direction))
            if loads:
                X = lu.solve(np.array(loads).T)
                X = X if X.ndim == 2 else X[:, None]
                # Gram-Schmidt in the mass metric (twice): M-orthonormal to the eigenvectors and to
                # each other; vectors without mass of their own (inside the span) are dropped
                basis = phi
                Mb = dom.M @ basis
                for j in range(X.shape[1]):
                    x = X[:, j]
                    x0 = float(np.sqrt(max(x @ (dom.M @ x), 0.0)))
                    if x0 <= 0.0:
                        continue
                    for _ in range(2):
                        x = x - basis @ (Mb.T @ x)
                    nx = float(np.sqrt(max(x @ (dom.M @ x), 0.0)))
                    if nx > 1e-6 * x0:
                        x = x / nx
                        basis = np.column_stack([basis, x])
                        Mb = np.column_stack([Mb, dom.M @ x])
                if basis.shape[1] > phi.shape[1]:
                    cols.append(basis[:, phi.shape[1]:])
        Psi = np.hstack(cols)  # M-orthonormal
        Kr = Psi.T @ (K0 @ Psi)
        w2, Y = np.linalg.eigh(0.5 * (Kr + Kr.T))
        Phi = Psi @ Y
        return np.sqrt(np.maximum(w2, 0.0)), Phi, int(phi.shape[1])

    def _fna_basis_hinges(self, dom: NonlinearDomain, K0, n_modes: int, ground, patterns, dt: float):
        """(23 Dec 2026) The basis with frame hinges: eigenvectors, the static response to a unit deformation of every
        hinge and link DOF, to the ground inertia and to the load patterns - all of it kept: a Rayleigh-Ritz solution
        gives vectors with a period, and those with (almost) no mass, whose response is static at every step (a hinge at a
        joint without mass turns without moving one: left out, it could not yield).  (circular frequencies - inf: static -,
        vectors - normalised by the mass, the static ones by the stiffness -, number of eigenvectors)."""
        from scipy.sparse.linalg import splu
        om, phi = self._modes(dom, n_modes)
        try:
            lu = splu(sparse.csc_matrix(K0))
        except RuntimeError as exc:
            raise ModelError("UNSTABLE", f"FNA: the structure is not stable ({exc})") from None
        loads = []

        def add(e, p):
            f = np.zeros(dom.n)
            np.add.at(f, e._cols, e._E.T @ p)
            if np.any(f):
                loads.append(f)
        for e in dom.links:
            for i in e.dofs_used:
                add(e, e.Tg[i])
        for e in dom.nl_frames.values():
            for p in (e.hinge_loads() if hasattr(e, "hinge_loads") else ()):
                add(e, p)
        for g in ground:
            loads.append(dom.M @ dom.influence(g.direction))
        for p in patterns:
            dom._pattern_vector(p)
            if np.any(dom._total_cache[p]):
                loads.append(dom._total_cache[p])
        X = phi
        if loads:
            S = lu.solve(np.array(loads).T)
            X = np.hstack([phi, S if S.ndim == 2 else S[:, None]])
        KX = K0 @ X
        X = X / np.sqrt(np.maximum(np.einsum("ij,ij->j", X, KX), 1e-300))[None, :]
        Kr = X.T @ (K0 @ X)
        w, V = np.linalg.eigh(0.5 * (Kr + Kr.T))
        ok = w > 1e-10 * w.max()  # (the same vector twice: once)
        Psi = X @ (V[:, ok] / np.sqrt(w[ok])[None, :])
        Mr = Psi.T @ (dom.M @ Psi)
        lam, Y = np.linalg.eigh(0.5 * (Mr + Mr.T))
        lam, Y = np.maximum(lam[::-1], 0.0), Y[:, ::-1]
        Phi = Psi @ Y
        dyn = np.sqrt(lam) * 2 * np.pi > dt / 20.0  # (periods under a twentieth of the step: static)
        om = np.where(dyn, 1.0 / np.sqrt(np.where(dyn, lam, 1.0)), np.inf)
        return om, Phi * np.where(dyn, om, 1.0)[None, :], int(phi.shape[1])

    def fna_time_history(self, case) -> CaseResult:
        """Fast nonlinear analysis (Wilson; CSI "FNA"): the structure is linear
        except for the links and the frame hinges (23 Dec 2026; Analysis Model for Nonlinear Hinges); the equations are projected on a load-dependent
        basis, each modal equation is integrated exactly for piecewise linear
        loads, and the link forces are found at every step by Newton iteration
        on the modal link forces (Jacobian I + Phi^T (Kt - K0) Phi D)."""
        from .analysis import Damping, TransientAnalysis
        hinged = bool(self.model.options.hinges_in_fna) and any(f.hinges for f in self.model.frames.values())
        if case.initial_case and not hinged:
            st = self.states.get(case.initial_case)
            if st is None or not getattr(st, "fna", False):
                raise ModelError("CASE_ORDER", f"Case {case.name!r}: an FNA case can only continue from another FNA "
                                               "case (apply gravity as a ramped load in the FNA case)")
        const = {}
        if hinged:
            # the domain of the direct integration: every nonlinear frame, P-Delta, started from any nonlinear case
            geom = case.geometric_nonlinearity
            if _is_corot(geom):
                self.am.warnings.append(f"Case {case.name}: FNA has no large displacements - P-Delta used")
                geom = "PDelta"
            dom, const, ref0 = self._start(case, geom)
            if ref0 is not None and np.any(ref0):
                raise ModelError("CASE_ORDER", f"Case {case.name!r}: an FNA case cannot start from a push by modes or "
                                               "accelerations")
            dom.set_drop_mode("regularise")
            if dom.walls:
                self.am.warnings.append(f"Case {case.name}: FNA with wall hinges is approximate - direct integration is not")
        else:
            links = NonlinearBuilder(self.model, self.am, self.asm).links()
            if case.initial_case:
                self._check_initial(case)
                dom = self.states[case.initial_case].dom.snapshot()
                const = dict(self.states[case.initial_case].factors)
            else:
                dom = NonlinearDomain(self.asm, {}, links, geometry="None")
            if any(f.hinges for f in self.model.frames.values()):
                self.am.warnings.append(f"Case {case.name}: frame hinges are linear in FNA (Analyze > Analysis Model for "
                                        "Nonlinear Hinges)")
            if any(getattr(f, "nonlinear", None) for f in self.model.frames.values()) or any(
                    getattr(a, "wall_hinge", None) for a in self.model.areas.values()):
                self.am.warnings.append(f"Case {case.name}: FNA treats fiber members and wall hinges as linear")
        if not dom.links and not hinged:
            self.am.warnings.append(f"Case {case.name}: FNA without nonlinear links is a linear modal time history")
        ground, tloads = self._ground_and_loads(case)
        ta = TransientAnalysis(dom, const, ground, tloads, Damping())
        K0 = dom.initial_stiffness()
        nm = 12
        if case.modal_case and case.modal_case in self.model.load_cases:
            nm = int(getattr(self.model.load_cases[case.modal_case], "max_modes", 12))
        nm = max(1, min(nm, dom.n - 1))
        dt = float(case.dt)
        if hinged:
            om, Phi, n_eig = self._fna_basis_hinges(dom, K0, nm, ground, sorted({tl.pattern for tl in tloads} | set(const)), dt)
        else:
            om, Phi, n_eig = self._fna_basis(dom, K0, nm, ground)
        static = ~np.isfinite(om)  # (vectors without mass: static at every step)
        om_all, om = om, np.where(static, 1.0, om)
        m = Phi.shape[1]
        kind = (case.damping or "None").lower()
        if kind == "none":
            z = np.zeros(m)
        elif kind == "modal":
            z = np.full(m, case.damping_ratio)
        else:
            if case.mass_coefficient is not None or case.stiffness_coefficient is not None:
                a0, a1 = case.mass_coefficient or 0.0, case.stiffness_coefficient or 0.0
            else:
                pos = np.sort(om[(om > 1e-9) & ~static])
                T = 2 * np.pi / pos if len(pos) else np.array([1.0])
                T1, T2 = case.damping_periods or self._auto_pair(case, T, 2)
                d = Damping.rayleigh_from_periods(case.damping_ratio, T1, case.damping_ratio, T2)
                a0, a1 = d.alpha_m, d.beta_k
            z = a0 / (2 * np.maximum(om, 1e-12)) + a1 * om / 2
        z = np.where(static, 0.0, z)
        _check_modal_damping(case.name, z)
        coef = {}

        def coefficients(h):
            """Exact for under-, critically and over-damped modes (no cap on the damping); a static vector follows its load."""
            if h not in coef:
                coef[h] = [np.where(static, float(k == 3), c) for k, c in enumerate(_modal_step_coefficients(om, z, h))]
            return coef[h]
        rigid = om <= 1e-9
        tol, max_it = float(case.tolerance), max(int(case.max_iterations), 4) * 2

        def link_force(u, v, tangent=True):
            R, K, C = dom.resisting(u, v, tangent=tangent)
            return R - K0 @ u, K, C

        u = dom.u.copy()
        q = np.where(static, Phi.T @ (K0 @ u), Phi.T @ (dom.M @ u))
        qv = Phi.T @ (dom.M @ (getattr(dom, "v_fna", np.zeros(dom.n))))
        F0 = Phi.T @ ta._external(0.0)  # (first: it sets the loads within the members with hinges)
        rN, _, _ = link_force(u, Phi @ qv, tangent=False)
        pN = Phi.T @ rN
        ta.t = 0.0
        ta.v = Phi @ qv
        ta.a = Phi @ np.where(static, 0.0, F0 - pN - 2 * z * om * qv - om * om * q)
        dom.u = u
        dom.commit()
        mon = []
        for pnt in case.monitor_points:
            nid = self.am.point_to_node.get(pnt)
            if nid is None:
                raise ModelError("UNKNOWN_POINT", f"Case {case.name!r}: monitor point {pnt!r}")
            mon.append(nid)
        if not mon:
            mon = [c.master for c in self.am.constraints] if self.am.constraints else []
            if self.am.n_nodes <= 400:
                mon = sorted(set(mon) | set(range(self.am.n_nodes)))
        mon = np.array(mon, dtype=int)
        times, D, V, A, BR, AG, LK, EN = [], [], [], [], [], [], [], []
        dmax = np.full((self.am.n_nodes, 6), -np.inf)
        dmin = np.full((self.am.n_nodes, 6), np.inf)
        env = {"frame_max": None, "frame_min": None}
        rmax: Dict[int, np.ndarray] = {}
        rmin: Dict[int, np.ndarray] = {}
        sta = StationEnvelope(self.asm, self.am)
        drifts = DriftEnvelope(self.model, self.am, mon)
        shl = ShellEnvelope(self.asm, case.n_steps, dom.shell_resultants)
        bpk = {}
        every = max(int(case.save_every), 1)
        loops, n_hinges = [], len(dom.hinge_points())  # (each hinge's force and deformation at the saved steps)
        keep_loops = 0 < n_hinges * (int(case.n_steps) // every + 1) <= LOOP_POINTS
        iters = []
        failed = failure = None

        def record(k):
            uf, react = self._state(dom)
            u6 = uf.reshape(-1, 6)
            np.maximum(dmax, u6, out=dmax)
            np.minimum(dmin, u6, out=dmin)
            drifts.update(u6)
            shl.update(uf)
            ef = dom.frame_end_forces(uf)
            env["frame_max"] = ef.copy() if env["frame_max"] is None else np.maximum(env["frame_max"], ef)
            env["frame_min"] = ef.copy() if env["frame_min"] is None else np.minimum(env["frame_min"], ef)
            sta.update(ef, dom.frame_loads_scaled())
            for nid, r in react.items():
                rmax[nid] = np.maximum(rmax.get(nid, r), r)
                rmin[nid] = np.minimum(rmin.get(nid, r), r)
            br = self._base_reaction(react, uf)
            _peaks(bpk, br, ta.t)
            if k is not None and k % every == 0:
                times.append(ta.t)
                EN.append([en[x] for x in ENERGIES])
                D.append(u6[mon].copy())
                V.append(dom.full(ta.v).reshape(-1, 6)[mon].copy())
                A.append(dom.full(ta.a).reshape(-1, 6)[mon].copy())
                BR.append(br)
                AG.append([ta.ground_accel(ta.t).get(d, 0.0) for d in ("UX", "UY", "UZ")])
                if keep_loops:
                    loops.append(dom.hinge_points())
                LK.append([(lk.d.copy(), lk.f.copy()) for lk in dom.links])

        en = {"external_work": 0.0, "internal_work": 0.0, "damping_work": 0.0, "kinetic": 0.5 * float(qv[~static] @ qv[~static]), "error": 0.0, "max_abs_error": 0.0,
              "_R": rN + K0 @ u, "_scale": 0.0, "_kinetic0": 0.5 * float(qv[~static] @ qv[~static])}
        record(0)
        Pk = F0 - pN
        # (23 Dec 2026, Codex's retest) what the vectors leave out: the forces out of balance in the structure itself, not on
        # them - at up to OUT_OF_BALANCE_AT of the steps, of the largest force there was
        check = max(int(case.n_steps) // OUT_OF_BALANCE_AT, 1)
        out_of = {"r": 0.0, "f": 0.0}

        def left_out(t, qv):
            F, R = ta._external(t), dom.resisting(dom.u, ta.v, tangent=False)[0]
            inertia = dom.M @ ta.a
            r = F - R - inertia - dom.M @ (Phi @ np.where(static, 0.0, 2 * z * om * qv))
            dom.revert()
            out_of["r"] = max(out_of["r"], float(np.linalg.norm(r)))
            out_of["f"] = max(out_of["f"], float(np.linalg.norm(F)), float(np.linalg.norm(R)), float(np.linalg.norm(inertia)))
        norm = np.where(static | rigid, 1.0, 1.0 / np.maximum(om, 1e-12)) if hinged else np.ones(m)  # (energy, not force)

        # (23 Dec 2026, Codex P0-06) the share of the mass the vectors with a period move, in the directions the ground does
        shares = {}
        for d in dict.fromkeys(g.direction for g in ground):
            Mr = dom.M @ dom.influence(d)
            tot = float(dom.influence(d) @ Mr)
            shares[d] = float(np.sum((Phi[:, ~static].T @ Mr) ** 2) / tot) if tot > 0 else 1.0
            if shares[d] < 0.9:
                self.am.warnings.append(f"Case {case.name}: FNA's vectors carry {100 * shares[d]:.0f} % of the mass in {d} (under 90 %) - "
                                        "more modes in its modal case")

        def advance(t0, t1, state, depth=0):
            """The modal state at t1 from that at t0; with hinges, in halves where the forces do not converge."""
            q, qv, pN, Pk = state
            F1 = Phi.T @ ta._external(t1)
            cA, cB, cC, cD, cAp, cBp, cCp, cDp = coefficients(dt if depth == 0 else t1 - t0)
            q_r = cA * q + cB * qv + cC * Pk + cD * F1
            qv_r = cAp * q + cBp * qv + cCp * Pk + cDp * F1
            # (23 Dec 2026, Codex P0-06) the structure's own elastic forces too: where the ground's acceleration passes zero
            # there was nothing left to measure the unbalance by, and an elastic frame stopped there
            scale = float(np.abs(norm * F1).max() + np.abs(norm * pN).max()
                          + np.abs(norm * np.where(static, 1.0, om * om) * q).max()) + 1e-300

            def solve(downhill: bool):
                """The hinges' and links' modal forces at the end of the step by Newton iteration; ``downhill``: a hinge that
                loses strength faster than what holds it unloads has no state of balance near by - the negative curvatures
                of the step's potential are turned over, which leads on to the next stable one."""
                p_hat, last, p_last, cut = pN.copy(), np.inf, pN, 0
                for it in range(1, max_it * (3 if downhill else 1) + 1):
                    qn = np.where(rigid, 0.0, q_r - cD * p_hat)
                    qvn = np.where(rigid, 0.0, qv_r - cDp * p_hat)
                    un, vn = Phi @ qn, Phi @ qvn
                    rN, Kt, Ct = link_force(un, vn)
                    g = p_hat - Phi.T @ rN
                    e = float(np.abs(norm * g).max())
                    if e <= tol * max(scale, float(np.abs(norm * p_hat).max())) and it > 1:
                        return it, qn, qvn, un, vn, rN
                    dK = Phi.T @ ((Kt - K0) @ Phi)
                    if downhill:
                        sD = np.sqrt(cD)
                        E = np.eye(m) + sD[:, None] * dK * sD[None, :]
                        lam, V = np.linalg.eigh(0.5 * (E + E.T))
                        p_hat = p_hat - (V @ ((V.T @ (sD * g)) / np.maximum(np.abs(lam), 1e-6))) / sD
                        continue
                    if hinged and e > 0.99 * last and cut < 6:  # (hinges between two branches: half the step back)
                        cut += 1
                        p_hat = 0.5 * (p_hat + p_last)
                        continue
                    last, p_last, cut = e, p_hat, 0
                    J = np.eye(m) + dK * cD[None, :]
                    if Ct is not None:
                        J += (Phi.T @ (Ct @ Phi)) * cDp[None, :]
                    try:
                        p_hat = p_hat - np.linalg.solve(J, g)
                    except np.linalg.LinAlgError:
                        p_hat = Phi.T @ rN
                return None
            got = None
            for downhill in ((False, True) if hinged else (False,)):
                try:
                    got = solve(downhill)
                except (ElementNonConvergence, np.linalg.LinAlgError):
                    if not hinged:
                        raise
                if got is not None:
                    break
                dom.revert()
            ok = got is not None
            it, qn, qvn, un, vn, rN = got if ok else (max_it, None, None, None, None, None)
            iters.append(it)
            if not ok:
                if not hinged or depth >= max(int(case.max_subdivisions), 0):
                    raise ElementNonConvergence(f"FNA iteration did not converge at t = {t1:.4f} s")
                dom.revert()
                tm = 0.5 * (t0 + t1)
                return advance(tm, t1, advance(t0, tm, state, depth + 1), depth + 1)
            if depth < min(EVENT_HALVINGS, int(case.max_subdivisions)) and dom.breaking():
                # (23 Dec 2026, Codex P0-02) a force-controlled hinge breaks at the instant it reaches its strength
                dom.revert()
                tm = 0.5 * (t0 + t1)
                mid = advance(t0, tm, state, depth + 1)
                record(None)
                return advance(tm, t1, mid, depth + 1)
            du_, F0_ = un - dom.u, Pk + pN
            en["external_work"] += 0.5 * float((F0_ + F1) @ (qn - q))
            RN = rN + K0 @ un
            en["internal_work"] += 0.5 * float((en["_R"] + RN) @ du_)
            en["damping_work"] += float((z * om * (qv + qvn)) @ (qn - q))
            en["kinetic"] = 0.5 * float(qvn[~static] @ qvn[~static])
            en["_R"] = RN
            err = en["kinetic"] - en["_kinetic0"] + en["internal_work"] + en["damping_work"] - en["external_work"]
            en["_scale"] = max(en["_scale"], abs(en["external_work"]), abs(en["internal_work"]), en["kinetic"], abs(en["damping_work"]))
            en["error"], en["max_abs_error"] = err, max(en["max_abs_error"], abs(err))
            q, qv, pN = qn, qvn, Phi.T @ rN
            Pk = F1 - pN
            dom.u = un
            dom.v_fna = vn
            dom.commit()
            ta.t = t1
            ta.v = vn
            ta.a = Phi @ np.where(rigid | static, 0.0, Pk - 2 * z * om * qv - om * om * q)
            return q, qv, pN, Pk
        state = (q, qv, pN, Pk)
        for k in range(1, int(case.n_steps) + 1):
            try:
                state = advance((k - 1) * dt, k * dt, state)
            except (ElementNonConvergence, np.linalg.LinAlgError, FloatingPointError) as exc:
                failed, failure = str(exc), MON.failure_in_time(dom, ta.t, str(exc))
                self.failures[case.name] = f"t = {ta.t:.4g} s"
                break
            if k % check == 0:
                left_out(k * dt, state[1])
            record(k)
        share_out = out_of["r"] / out_of["f"] if out_of["f"] > 0 else 0.0
        if share_out > OUT_OF_BALANCE_WARN:
            self.am.warnings.append(f"Case {case.name}: FNA's vectors leave {100 * share_out:.0f} % of the forces out of balance - "
                                    "more modes in its modal case, or Direct integration")
        hist = {"kind": "TimeHistory", "time": np.array(times), "monitor_nodes": mon.tolist(),
                "displacements": np.array(D), "velocities": np.array(V), "accelerations": np.array(A),
                "ground_acceleration": np.array(AG), "base_reaction": np.array(BR),
                "envelope": {"disp_max": dmax, "disp_min": dmin, "frame_max": env["frame_max"],
                             "frame_min": env["frame_min"], "react_max": rmax, "react_min": rmin,
                             "stations": sta.as_dict(), "base_max": bpk.get("max"), "base_min": bpk.get("min"),
                             "base_t_max": bpk.get("t_max"), "base_t_min": bpk.get("t_min"),
                             "steps": "all", **drifts.as_dict(), **shl.as_dict()},
                "hinges": dom.hinge_results(), "fibers": dom.fiber_states(), "hinge_loops": np.array(loops) if loops else None, "failed": failed, "failure": failure, "log": [],
                "iterations": iters,
                "fna": {"n_vectors": m, "n_eigen": n_eig, "n_static": int(static.sum()), "mass_share": shares, "out_of_balance": share_out,
                        "n_hinges": n_hinges, "n_links": len(dom.links),
                        "periods": [float(2 * np.pi / x) if np.isfinite(x) and x > 1e-9 else None for x in om_all],
                        "damping_ratios": z.tolist()},
                "links": {"names": [lk.name for lk in dom.links],
                          "deformation": np.array([[d for d, _ in row] for row in LK]) if dom.links else None,
                          "force": np.array([[f for _, f in row] for row in LK]) if dom.links else None},
                "asked": {"control": "time", "steps": int(case.n_steps), "dt": dt}, "tolerance": tol,
                "energy_balance": {**{k: v for k, v in en.items() if not k.startswith("_")},
                                   "relative_error": en["max_abs_error"] / en["_scale"] if en["_scale"] > 0 else None},
                "energies": np.array(EN), "damping": {"modal_ratios": z.tolist()}}
        res = self._final_result(case, "NonlinearTimeHistory", dom, hist)
        res.diagnostics["method"] = "FNA"
        if failed:
            res.warnings.append(f"Case {case.name}: stopped ({failed})")
        final = dict(const)
        for tl in tloads:
            final[tl.pattern] = final.get(tl.pattern, 0.0) + tl(ta.t)
        st = NLState(dom, final, None)
        st.fna = True
        self.states[case.name] = st
        return res

    # ------------------------------------------------------- modal (linear)
    def modal_time_history(self, case) -> CaseResult:
        eng = self.engine
        if not case.modal_case or case.modal_case not in eng.results:
            raise ModelError("CASE_ORDER", f"Case {case.name!r}: modal case {case.modal_case!r} must be run first")
        modal = eng.results[case.modal_case].modal
        phi = modal.shapes  # (n_full, m) mass normalised
        om = modal.omega
        m = phi.shape[1]
        asm = self.asm
        M = eng._case_mass(case.modal_case)
        ground, tloads = self._ground_and_loads(case)
        n = int(case.n_steps)
        dt = float(case.dt)
        t = np.arange(n + 1) * dt
        # modal loads p_n(t) = phi_n^T F(t)
        P = np.zeros((n + 1, m))
        for g in ground:
            r = asm.influence_vector_full(g.direction)
            r = asm.without_restrained(r, M)  # (CA04: with the masses, as the spectrum's)
            gam = phi.T @ (M * r)
            ag = np.array([g(tt) for tt in t])
            P -= np.outer(ag, gam)
        for tl in tloads:
            f = phi.T @ asm.load_vector_full(tl.pattern)
            P += np.outer(np.array([tl(tt) for tt in t]), f)
        # damping per mode
        kind = (case.damping or "None").lower()
        if kind == "modal" or kind == "none":
            z = np.full(m, case.damping_ratio if kind == "modal" else 0.0)
        else:
            if case.mass_coefficient is not None or case.stiffness_coefficient is not None:
                a0, a1 = case.mass_coefficient or 0.0, case.stiffness_coefficient or 0.0
            else:
                T1, T2 = case.damping_periods or self._auto_pair(case, modal.periods, 2)
                d = Damping.rayleigh_from_periods(case.damping_ratio, T1, case.damping_ratio, T2)
                a0, a1 = d.alpha_m, d.beta_k
            z = a0 / (2 * np.maximum(om, 1e-12)) + a1 * om / 2
        _check_modal_damping(case.name, z)
        Q = _piecewise_exact(om, z, P, dt)  # exact for any damping ratio >= 0
        # outputs
        U = Q @ phi.T  # (n+1, n_full)
        n_nodes = self.am.n_nodes
        mon = [self.am.point_to_node[p] for p in case.monitor_points if p in self.am.point_to_node]
        if not mon:
            mon = sorted(set([c.master for c in self.am.constraints]) | (set(range(n_nodes)) if n_nodes <= 400 else set()))
        mon = np.array(mon, dtype=int)
        U6 = U.reshape(n + 1, n_nodes, 6)
        # per-mode frame end forces and reactions, superposed
        # (the stiffness the modes were found with: a P-Delta stiffness when the modal case uses one)
        stiff = getattr(self.model.load_cases.get(case.modal_case), "stiffness_from", None)
        K_full = eng._pdelta_K_full[stiff] if stiff else asm.stiffness_full()
        ef_m = np.zeros((m, len(self.am.frames), 12))
        rm: Dict[int, np.ndarray] = {}
        dist_m = np.zeros((m, 6))  # distributed supports (frame foundations) of each mode
        for k in range(m):
            react, ef, _, _ = eng._recover(phi[:, k], {}, np.zeros(asm.dofs.n_full), K_full,
                                           slack=eng._pdelta_slack.get(stiff) if stiff else None,
                                           geo=eng._geo_of(stiff))
            ef_m[k] = ef
            for nid, r in react.items():
                rm.setdefault(nid, np.zeros((m, 6)))[k] = r
            if eng._last_distributed is not None:
                dist_m[k] = eng._last_distributed
        EF = np.einsum("tm,mfk->tfk", Q, ef_m)
        RE = {nid: Q @ arr for nid, arr in rm.items()}
        DIST = Q @ dist_m
        # the loads of the patterns: fixed-end actions of the loaded members and the static
        # response of the DOFs without mass (which the modes follow only through the
        # stiffness: u_z = K_zz^-1 (F_z - K_zm u_m)); both at the instantaneous load factor
        final_loads: Dict[int, list] = {}
        pattern_loads = []  # (factor history, {eid: loads}) of each loaded pattern
        if tloads:
            stiff = getattr(self.model.load_cases.get(case.modal_case), "stiffness_from", None)
            K_red = eng._pdelta_K[stiff] if stiff else eng.K_reduced()
            dofs = asm.dofs
            Kf = eng._free_matrix(K_red)
            T = dofs.T
            Mf = eng._free_matrix((T.T @ sparse.diags(M) @ T).tocsr())
            zz = np.where(np.asarray(abs(Mf).sum(axis=1)).ravel() <= 0)[0]
            lu_zz = None
            if zz.size:
                from scipy.sparse.linalg import splu
                try:
                    lu_zz = splu(Kf[zz][:, zz].tocsc())
                except RuntimeError:
                    lu_zz = None
            for tl in tloads:
                F_full = asm.load_vector_full(tl.pattern)
                u_c = np.zeros(dofs.n_full)
                if lu_zz is not None:
                    F_free = (T.T @ F_full)[dofs.free]
                    u_red = np.zeros(T.shape[1])
                    sol = np.zeros(len(dofs.free))
                    sol[zz] = lu_zz.solve(F_free[zz])
                    u_red[dofs.free] = sol
                    u_c = T @ u_red
                react_p, ef_p, el_p, _ = eng._recover(u_c, {tl.pattern: 1.0}, F_full, K_full,
                                                      slack=eng._pdelta_slack.get(stiff) if stiff else None,
                                                      geo=eng._geo_of(stiff))
                fac = np.array([tl(tt) for tt in t])
                if eng._last_distributed is not None:
                    DIST = DIST + np.outer(fac, eng._last_distributed)
                pattern_loads.append((fac, el_p))
                for eid, lds in el_p.items():  # span loads of the final step (station forces)
                    if lds and fac[-1]:
                        final_loads.setdefault(eid, []).extend(_scale_load(ld, float(fac[-1])) for ld in lds)
                if np.any(u_c):
                    U = U + np.outer(fac, u_c)
                EF = EF + fac[:, None, None] * ef_p[None]
                for nid, rv in react_p.items():
                    RE[nid] = RE.get(nid, np.zeros((n + 1, 6))) + np.outer(fac, rv)
            U6 = U.reshape(n + 1, n_nodes, 6)
        sta = StationEnvelope(asm, self.am)  # section forces at every step
        drifts = DriftEnvelope(self.model, self.am, mon)
        drifts.update_many(U6.reshape(len(U6), -1))
        shl = ShellEnvelope(asm, len(U6) - 1)
        spr = SpringEnvelope(self.am, self.asm, linear=True)
        for k in range(len(U6)):
            shl.update(U6[k])
            spr.update(U6[k])
        for k in range(EF.shape[0]):
            lk = {}
            for fac, el_p in pattern_loads:
                if fac[k]:
                    for eid, lds in el_p.items():
                        if lds:
                            lk.setdefault(eid, []).extend(_scale_load(ld, float(fac[k])) for ld in lds)
            sta.update(EF[k], lk)
        BR = DIST.copy()  # supports, springs and distributed supports
        for nid, r in RE.items():
            x = np.asarray(self.am.nodes[nid].xyz, float)
            BR[:, :3] += r[:, :3]
            BR[:, 3:] += r[:, 3:] + np.cross(x, r[:, :3])
        hist = {"kind": "TimeHistory", "time": t, "monitor_nodes": mon.tolist(), "displacements": U6[:, mon],
                "base_reaction": BR, "modal_coordinates": Q,
                "ground_acceleration": np.array([[sum(g(tt) for g in ground if g.direction == d) for d in ("UX", "UY", "UZ")]
                                                 for tt in t]),
                "envelope": {"disp_max": U6.max(0), "disp_min": U6.min(0), "frame_max": EF.max(0),
                             "frame_min": EF.min(0), "react_max": {k: v.max(0) for k, v in RE.items()},
                             "react_min": {k: v.min(0) for k, v in RE.items()}, "stations": sta.as_dict(),
                             "base_max": BR.max(0), "base_min": BR.min(0), "steps": "all", **drifts.as_dict(),
                             **shl.as_dict(), **spr.as_dict()},
                "modal_damping": z}
        react_end = {nid: r[-1] for nid, r in RE.items()}
        res = CaseResult(case.name, "LinearModalTimeHistory", U6[-1], react_end, EF[-1], final_loads, {})
        res.geo_axial = eng._geo_of(getattr(self.model.load_cases.get(case.modal_case), "stiffness_from", None))
        res.distributed_reaction = DIST[-1] if np.any(DIST) else None
        res.diagnostics["end_forces_exact"] = True
        res.history = hist
        return res


def _check_modal_damping(name: str, z: np.ndarray) -> None:
    if np.any(~np.isfinite(z)) or np.any(z < 0):
        raise ModelError("INVALID_DAMPING", f"Case {name!r}: modal damping ratios must be finite and >= 0 "
                                            f"(got min {float(np.nanmin(z)):.4g})")


def _modal_step_coefficients(omega: np.ndarray, zeta: np.ndarray, dt: float):
    """Exact one-step coefficients of unit-mass oscillators q'' + 2 zeta w q' + w^2 q = p(t)
    for a load linear over the step, any zeta >= 0 (under-, critically and over-damped):
    matrix exponential of the augmented state [q, q', p0, s].  Returns
    (A, B, C, D, A', B', C', D'): q1 = A q0 + B v0 + C p0 + D p1, v1 = A' q0 + B' v0 + C' p0 + D' p1."""
    from scipy.linalg import expm
    m = len(omega)
    out = np.zeros((8, m))
    for k in range(m):
        w = float(max(omega[k], 0.0))
        z = float(zeta[k])
        Mx = np.zeros((4, 4))
        Mx[0, 1] = 1.0
        Mx[1, 0] = -w * w
        Mx[1, 1] = -2.0 * z * w
        Mx[1, 2] = 1.0
        Mx[2, 3] = 1.0
        E = expm(Mx * dt)
        G1, G2 = E[:2, 2], E[:2, 3] / dt
        c0, c1 = G1 - G2, G2
        out[:, k] = [E[0, 0], E[0, 1], c0[0], c1[0], E[1, 0], E[1, 1], c0[1], c1[1]]
    return tuple(out)


def _piecewise_exact(omega: np.ndarray, zeta: np.ndarray, P: np.ndarray, dt: float) -> np.ndarray:
    """Exact response of unit-mass modal oscillators to piecewise linear loads
    (Nigam & Jennings 1969; Chopra, Dynamics of Structures, Table 5.2.1)."""
    nt, m = P.shape
    Q = np.zeros((nt, m))
    qv = np.zeros(m)
    q = np.zeros(m)
    A, B, C, D, Ap, Bp, Cp, Dp = _modal_step_coefficients(omega, zeta, dt)
    rigid = omega <= 1e-9
    for i in range(nt - 1):
        q_new = A * q + B * qv + C * P[i] + D * P[i + 1]
        qv = Ap * q + Bp * qv + Cp * P[i] + Dp * P[i + 1]
        q = np.where(rigid, 0.0, q_new)
        qv = np.where(rigid, 0.0, qv)
        Q[i + 1] = q
    return Q
