"""Build nonlinear elements from the object model's nonlinear assignments."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ...mesh.geometry import frame_axes
from ...model.base import ModelError
from . import hinges as H
from . import sections as S
from .elements import (DispBeamColumn, ElasticHingeFrame, ForceBeamColumn, FrameHinge, LimitedHingeFrame, Link, NLFrame,
                       SeriesHingeFrame)
from .materials import (BoucWen, Elastic, ElasticPP, HingeMaterial, UniaxialMaterial, Viscous, make_material,
                        Parallel)

_DOF_INDEX = {"U1": 0, "U2": 1, "U3": 2, "R1": 3, "R2": 4, "R3": 5}


def held_up(points):
    """A backbone whose force never falls below what it reached (Hinge Overwrites: no drop)."""
    out, top = [], 0.0
    for d, f in points:
        top = max(top, abs(f))
        out.append((d, math.copysign(top, f) if f else top))
    return out


def grid_fibers(polys, n: int):
    """(y, z, area) of about n x n fibers of an outline (loops: the outside counterclockwise, holes clockwise; m)."""
    P = np.vstack([np.asarray(p, float) for p in polys])
    y0, y1, z0, z1 = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
    dy, dz = (y1 - y0) / n, (z1 - z0) / n
    ys, zs = np.meshgrid(y0 + dy * (np.arange(n) + 0.5), z0 + dz * (np.arange(n) + 0.5), indexing="ij")
    ys, zs = ys.ravel(), zs.ravel()
    inside = np.zeros(len(ys), int)
    for p in polys:
        inside += _inside(np.asarray(p, float), ys, zs).astype(int)
    ok = inside % 2 == 1
    return ys[ok], zs[ok], np.full(int(ok.sum()), dy * dz)


def last_slope(points) -> float:
    """The slope of a curve's last segment (deformation, force); 0 for a vertical one or a single point."""
    if len(points) < 2:
        return 0.0
    (d0, f0), (d1, f1) = points[-2], points[-1]
    return (f1 - f0) / (d1 - d0) if d1 - d0 > 1e-12 * max(abs(d1), 1e-12) else 0.0


def beyond_e(points):
    """(23 Dec 2026) What a curve does after E when it does not drop: its last segment extended.  (the points - with the
    one where a falling segment comes to no force -, the slope of a rising one from the last point on)."""
    points, k = [(float(d), abs(float(f))) for d, f in points], 0.0
    k = last_slope(points)
    if k < 0.0 and points[-1][1] > 0.0:
        return points + [(points[-1][0] + points[-1][1] / -k, 0.0)], 0.0
    return points, max(k, 0.0)


def extended(points):
    """``beyond_e`` as a list of points of the same number for every curve: one more, far out (or at no force)."""
    pts, k = beyond_e(points)
    if len(pts) > len(points):
        return pts
    far = 100.0 * max(pts[-1][0], 1e-3)
    return pts + [(pts[-1][0] + far, pts[-1][1] + k * far)]


def member_fibers(model, frame_obj, n: int = 24):
    """(concrete, bar material, (y, z, area) of the concrete less the bars, the bars [y, z, area]) (m) of a concrete column
    from its section and bars - what a fiber hinge from the member is made of; ValueError when it cannot."""
    from ...design.interaction import NotSupported, column_section
    try:
        cs = column_section(model, frame_obj.name)
    except NotSupported as exc:
        raise ValueError(str(exc)) from None
    sec = model.frame_sections.get(frame_obj.section)
    r = getattr(frame_obj, "rebar", None) or getattr(frame_obj, "reinforcement", None)
    if isinstance(r, str):
        r = model.design.column_reinforcement.get(r)
    cmat = model.materials.get(sec.material) if sec is not None else None
    smat = model.materials.get(getattr(r, "long_material", "") or "")
    ys, zs, a = grid_fibers([cs.outline], n)
    bars = np.asarray(cs.bars, float).reshape(-1, 3)
    if len(a) and len(bars):  # (the concrete less the bars)
        a = a * max(1.0 - bars[:, 2].sum() / a.sum(), 0.0)
    return cmat, smat, (ys, zs, a), bars


class NonlinearBuilder:
    def __init__(self, model, am, asm):
        self.model, self.am, self.asm = model, am, asm
        self.U = model.units
        self._mat: Dict[str, UniaxialMaterial] = {}
        self._sec: Dict[str, S.FiberSection3D] = {}
        self.warnings: List[str] = []
        self._member_fiber_notes: set = set()
        # load drops (CSI C-D, after E) are given a slope of k_member / drop_regularisation
        self.drop_regularisation = 10.0

    def _warn_once(self, text: str):
        if text not in self.warnings:
            self.warnings.append(text)

    # ---------------------------------------------------------------- pieces
    def material(self, name: str) -> UniaxialMaterial:
        if name not in self._mat:
            nm = self.model.nonlinear_materials.get(name)
            if nm is None:
                raise ModelError("UNKNOWN_NL_MATERIAL", f"Nonlinear material {name!r} is not defined")
            self._mat[name] = make_material(nm.type, nm.si_params(self.U))
            w = getattr(self._mat[name], "warning", None)
            if w:
                self.warnings.append(f"Material {name}: {w}")
        return self._mat[name]

    def fiber_section(self, name: str, fe=None) -> S.FiberSection3D:
        key = (name, None if fe is None else id(fe))
        if name in self._sec and fe is None:
            return self._sec[name]
        d = self.model.fiber_sections.get(name)
        if d is None:
            raise ModelError("UNKNOWN_FIBER_SECTION", f"Fiber section {name!r} is not defined")
        L = self.U.factor("length")
        A2 = L * L
        fs = self.model.frame_sections.get(d.frame_section) if d.frame_section else None

        def dim(v, attr):
            if v is not None:
                return v * L
            if fs is not None and getattr(fs, attr, None) is not None:
                return getattr(fs, attr) * L
            raise ModelError("FIBER_SECTION_DIM", f"Fiber section {name!r}: {attr} is not given")

        if d.GJ is not None:
            GJ = d.GJ * self.U.factor("flexural_rigidity")
        elif fs is not None:
            mat = self.model.materials[fs.material]
            GJ = mat.shear_modulus * self.U.factor("stress") * fs.J * self.U.factor("inertia") * fs.modifiers.J
        elif fe is not None:
            GJ = fe.el.G * fe.el.J
        else:
            GJ = 0.0
        shape = d.shape.lower()
        ny, nz = d.mesh
        if shape == "rcrectangle":
            sec = S.rc_rectangle(dim(d.depth, "t3"), dim(d.width, "t2"), d.cover * L, self.material(d.core_material),
                                 self.material(d.cover_material or d.core_material), self.material(d.steel_material),
                                 d.n_top, d.n_bottom, d.bar_area * A2, d.n_side,
                                 None if d.side_bar_area is None else d.side_bar_area * A2, GJ, ny, nz, name)
        elif shape == "rccircle":
            D = d.diameter * L if d.diameter is not None else dim(None, "t3")
            sec = S.rc_circle(D, d.cover * L, self.material(d.core_material),
                              self.material(d.cover_material or d.core_material), self.material(d.steel_material),
                              d.n_bars, d.bar_area * A2, GJ, max(ny * 2, 16), max(nz, 4), 2, name)
        elif shape == "steeli":
            sec = S.steel_i(dim(d.depth, "t3"), dim(d.width, "t2"), dim(d.tf, "tf"), dim(d.tw, "tw"),
                            self.material(d.steel_material), GJ, max(ny // 3, 2), ny, nz, name=name)
        elif shape == "steelbox":
            sec = S.steel_box(dim(d.depth, "t3"), dim(d.width, "t2"), dim(d.tf, "tf"), dim(d.tw, "tw"),
                              self.material(d.steel_material), GJ, name=name)
        elif shape == "steelpipe":
            D = d.diameter * L if d.diameter is not None else dim(None, "t3")
            sec = S.steel_pipe(D, dim(d.tw, "tw"), self.material(d.steel_material), GJ, name=name)
        elif shape == "custom":
            sets = {}
            for y, z, a, m in d.fibers:
                sets.setdefault(m, ([], [], []))
                sets[m][0].append(y * L)
                sets[m][1].append(z * L)
                sets[m][2].append(a * A2)
            sec = S.FiberSection3D([S.FiberSet(self.material(m), np.array(v[0]), np.array(v[1]), np.array(v[2]))
                                    for m, v in sets.items()], GJ, name)
        else:
            raise ModelError("FIBER_SECTION_SHAPE", f"Fiber section {name!r}: unknown shape {d.shape!r}")
        self._sec[name] = sec
        return sec

    # -------------------------------------------------------------- frames
    def frames(self) -> Dict[int, NLFrame]:
        out: Dict[int, NLFrame] = {}
        for name, fr in self.model.frames.items():
            eids = self.am.object_to_frames.get(name, [])
            if not eids:
                continue
            if fr.nonlinear:
                prop = self.model.frame_nonlinear.get(fr.nonlinear)
                if prop is None:
                    raise ModelError("UNKNOWN_FRAME_NONLINEAR", f"Frame {name}: nonlinear property {fr.nonlinear!r} "
                                                                "is not defined")
                # A fiber member with end releases is not modelled: refuse it rather than
                # silently substituting an elastic member (audit G03).
                if any(np.any(self.asm.frames[eid].el.releases_i) or np.any(self.asm.frames[eid].el.releases_j)
                       for eid in eids):
                    raise ModelError("UNSUPPORTED_FIBER_RELEASE",
                                     f"Frame {name}: end releases are not supported on fiber members "
                                     f"(nonlinear property {fr.nonlinear!r}). Remove the releases or the "
                                     "fiber assignment before running the nonlinear case.")
                for k, eid in enumerate(eids):
                    fe = self.asm.frames[eid]
                    out[eid] = self._fiber_element(fe, prop, first=(k == 0), last=(k == len(eids) - 1))
            if fr.hinges:
                placed = self._hinge_targets(name, fr, eids)
                for eid, items in placed.items():
                    fe = self.asm.frames[eid]
                    pmm = [(p, e) for p, e, _x in items if p.is_pmm]
                    inter = [(p, e, x) for p, e, x in items if getattr(p, "is_interacting", False)]
                    lumped = [(p, e, x) for p, e, x in items if not p.is_pmm and not getattr(p, "is_interacting", False)]
                    core = self._pmm_element(fe, pmm, fr) if pmm else out.get(eid)
                    try:
                        if core is None:
                            limited = fe.el.tension_limit is not None or fe.el.compression_limit is not None
                            out[eid] = (LimitedHingeFrame if limited else ElasticHingeFrame)(
                                fe, [self.hinge(p, fe, e, fr, x) for p, e, x in lumped],
                                coupled=[self._placed(self.coupled_hinge(p, fe, e, fr), x) for p, e, x in inter])
                        elif lumped or np.any(fe.el.releases_i) or np.any(fe.el.releases_j):
                            # (24 Dec 2026, Codex P0-01) fibers and hinges in series; an end release with them
                            out[eid] = SeriesHingeFrame(fe, core, [self.hinge(p, fe, e, fr, x) for p, e, x in lumped])
                        else:
                            out[eid] = core
                    except ValueError as exc:
                        raise ModelError("HINGE_INTERACTING", f"Frame {name}: {exc}") from None
                    pcl = self._column_pcl(name, fr, fe, [p for p, _e, _x in items])
                    if pcl is not None:
                        out[eid].pcl, out[eid].pcl_k = pcl
        return out

    def _column_pcl(self, name, fr, fe, props):
        """(22 Dec 2026) (PCL N, K) of a steel column with flexural hinges, or None: ASCE 41-13 9.4.2.4.3 item 2 -
        columns with an axial load of 50 % of PCL or more at the target displacement are force controlled (also
        Table 9-6 note b); PCL by 9.4.2.3.2 item 2: AISC 360 with phi 1 and the lower-bound yield strength (fy)
        - hinges_steel41.pcl_360_10 (E3, E7), K the largest buckling_k of the frame's hinges over its length."""
        if not fr.is_column or not any(p.dof.upper() not in ("P", "V2", "V3", "T") for p in props):
            return None
        sec = self.model.frame_sections.get(fr.section)
        mat = self.model.materials.get(sec.material) if sec is not None else None
        if mat is None or (getattr(mat, "type", "") or "").lower() != "steel" or not mat.fy:
            return None
        cache = self.__dict__.setdefault("_pcl_cache", {})
        if name not in cache:
            from types import SimpleNamespace
            K = max(float(getattr(p, "buckling_k", 1.0) or 1.0) for p in props)
            try:
                cache[name] = (self._steel_buckling(SimpleNamespace(name=props[0].name, buckling_k=K), sec, mat,
                                                    mat.fy * self.U.factor("stress"), fr, fe), K)
            except ModelError as exc:
                self._warn_once(f"Frame {name}: P/PCL (ASCE 41-13 9.4.2.4.3) not checked - {exc}")
                cache[name] = None
        return cache[name]

    def _pmm_element(self, fe, pmm, frame_obj) -> NLFrame:
        """Force-based member with fiber P-M2-M3 hinges at the assigned ends."""
        L = self.U.factor("length")
        el = fe.el
        Lf = fe.kin.Lf
        secE = S.ElasticSection3D(el.E * el.A, el.E * el.I33, el.E * el.I22, el.G * el.J)
        sec = {"I": secE, "J": secE}
        lp = {"I": 0.0, "J": 0.0}
        info = []
        for prop, end in pmm:
            if not prop.fiber_section and getattr(prop, "fiber_from_member", False):
                sec[end] = self.member_fiber_section(frame_obj, fe)
            elif not prop.fiber_section and getattr(prop, "fibers", None):
                sec[end] = self.typed_fiber_section(prop, fe)
            elif not prop.fiber_section:
                raise ModelError("PMM_HINGE", f"Hinge {prop.name}: a fiber hinge needs its fibers")
            else:
                sec[end] = self.fiber_section(prop.fiber_section, fe)
            if prop.dof.upper() == "FPM3":  # (CSI Fiber P-M3: P and M3 from the fibers, M2 elastic)
                sec[end] = sec[end].pm3(el.E * el.I22)
            lpe = prop.hinge_length * L
            rule = getattr(prop, "hinge_length_rule", "") or ""
            if rule == "REL":  # (22 Dec 2026: Relative Length, of the clear length)
                lpe = float(prop.curve_length_rel) * self._clear_length(prop.name, frame_obj, fe)
                info_note = f"{prop.curve_length_rel:g} L"
            elif rule:
                lpe, why = self._rule_hinge_length(prop, rule, frame_obj, Lf)
                info_note = why
            else:
                info_note = ""
            if lpe <= 0.0:
                fs = self.model.frame_sections.get(frame_obj.section) if frame_obj is not None else None
                depth = (fs.t3 * L) if fs is not None and getattr(fs, "t3", None) else 0.1 * Lf
                lpe = 0.5 * depth
            lp[end] = lpe
            info.append({"end": end, "name": prop.name, "acceptance": prop.acceptance, "lp_note": info_note,
                         "dof": "FPM3" if prop.dof.upper() == "FPM3" else "PMM"})
        if lp["I"] + lp["J"] > Lf * (1.0 + 1e-9):  # (nothing left to take it: said with the lengths)
            # (24 Dec 2026, Codex P0-02: before, cut to it with a warning not to use the result)
            u = f" {self.U.length}"
            raise ModelError("HINGE_LENGTH", f"Frame {frame_obj.name if frame_obj else el.object}: its fiber hinges are "
                             f"{(lp['I'] + lp['J']) / L:.3g}{u} long and the piece they are on {Lf / L:.3g}{u} - shorter hinges, or "
                             "fewer joints on the member")
        if 4.0 * (lp["I"] + lp["J"]) >= 0.9 * Lf:
            bi = S.hinge_ends(lp["I"], lp["J"], Lf)
        else:
            bi = S.hinge_radau(lp["I"], lp["J"], Lf)
        # (23 Dec 2026, Codex P0-04) with the member's shear deformation, as the linear analysis and the other hinges have it
        e = ForceBeamColumn(fe, [sec["I"], *[secE] * (bi.n - 2), sec["J"]], bi, shear=(el.G * el.As2, el.G * el.As3))
        for h in info:
            h["lp"] = lp[h["end"]]
            h["max"] = 0.0
        e.fiber_hinges = info
        e.EIz, e.EIy = el.E * el.I33, el.E * el.I22
        return e

    def _rule_hinge_length(self, prop, rule, frame_obj, Lf):
        """(22 Dec 2026) the hinge length of a fiber hinge by a rule (hinges.plastic_hinge_length) from
        the member's longitudinal bars: the largest bar, its material's fy (and fu); LC = lc_ratio x Lf."""
        from ...design.interaction import NotSupported, column_section
        name = prop.name
        if not getattr(prop, "fiber_from_member", False) or prop.fiber_section or frame_obj is None:
            raise ModelError("PMM_HINGE", f"Hinge {name}: a hinge length rule needs the fiber section from the "
                                          "member (its bars)")
        try:
            cs = column_section(self.model, frame_obj.name)
        except NotSupported as exc:
            raise ModelError("PMM_HINGE", f"Hinge {name}: hinge length rule: {exc}") from None
        sizes = self.model.rebar_sizes
        Lu = self.U.factor("length")
        db = max((sizes[z].diameter * Lu for z in cs.sizes if z in sizes), default=0.0)
        r = getattr(frame_obj, "reinforcement", None)
        r = self.model.design.column_reinforcement.get(r) if isinstance(r, str) else r
        if r is None:
            from ...model.column_rebar import own_bars
            r = own_bars(frame_obj)
        bm = self.model.materials.get(getattr(r, "long_material", "") or "")
        fu = (bm.fu or 0.0) * self.U.factor("stress") if bm is not None else 0.0
        try:
            lp, why = H.plastic_hinge_length(rule, float(prop.lc_ratio) * Lf, db, cs.fy, fu,
                                             float(prop.fye_ratio) * cs.fy)
        except ValueError as exc:
            raise ModelError("PMM_HINGE", f"Hinge {name} (frame {frame_obj.name}): {exc}") from None
        return lp, why + f"; LC = {prop.lc_ratio:g} x {Lf:.3g} m"

    def _fiber_law(self, mat, who: str):
        """The stress - strain law of a project's material in a fiber hinge of ``who``: its nonlinear curve when it has one;
        otherwise (said) unconfined concrete (Kent-Park, f'c at 2 f'c / E, 0.2 f'c at 0.005 - the program's "unconfined"
        curve), Menegotto-Pinto steel (b = 0.01) for bars and structural steel (its Fye when given)."""
        from ...model.nonlinear import NonlinearMaterial
        m, U = self.model, self.U
        name = getattr(mat, "nonlinear", None) if mat is not None else None
        nm = m.nonlinear_materials.get(name) if name else None
        if nm is None:
            t = (getattr(mat, "type", "") or "").lower()
            if t == "concrete" and mat.fc:
                Ec = mat.E or 4700e6 * math.sqrt(mat.fc * U.factor("stress") / 1e6) / U.factor("stress")
                nm = NonlinearMaterial.unconfined_concrete(f"{mat.name} (fiber hinge)", mat.fc,
                                                           min(max(2.0 * mat.fc / Ec, 1e-4), 0.01), 0.005)
                nm.notes = (f"{mat.name}: unconfined concrete for the fibers (no curve given; the core's confinement not "
                            "counted)")
            elif mat is not None and mat.fy:
                fy = (getattr(mat, "fye", None) or mat.fy) if t == "steel" else mat.fy
                nm = NonlinearMaterial.rebar(f"{mat.name} (fiber hinge)", fy, mat.E or 200e9 / U.factor("stress"), 0.01)
                nm.notes = f"{mat.name}: Menegotto-Pinto steel, b = 0.01 (no curve given)"
            else:
                raise ModelError("PMM_HINGE", f"Fiber hinge of {who}: material {getattr(mat, 'name', '?')} has no f'c, fy or "
                                              "nonlinear curve")
            if nm.name not in self._member_fiber_notes:
                self._member_fiber_notes.add(nm.name)
                self.warnings.append(f"Fiber hinge of {who}: {nm.notes}")
        law = make_material(nm.type, nm.si_params(U))
        law.label = getattr(mat, "name", "") or nm.name
        law.curve = nm.name
        return law

    def typed_fiber_section(self, prop, fe) -> S.FiberSection3D:
        """(23 Dec 2026) The section of the fibers typed in a hinge property."""
        L = self.U.factor("length")
        sets: Dict[str, List[List[float]]] = {}
        for y, z, a, mat in prop.fibers:
            if not float(a) > 0:
                raise ModelError("PMM_HINGE", f"Hinge {prop.name}: a fiber's area must be over 0")
            row = sets.setdefault(str(mat), [[], [], []])
            for r, v in zip(row, (float(y) * L, float(z) * L, float(a) * L * L)):
                r.append(v)
        same = len(prop.fibers) - len({(round(float(f[0]), 9), round(float(f[1]), 9), str(f[3])) for f in prop.fibers})
        if same:  # (23 Dec 2026: a list pasted twice)
            self._warn_once(f"Hinge {prop.name}: {same} of its fibers are at the place of another of the same material")
        out = []
        for name, (y, z, a) in sets.items():
            if name in self.model.nonlinear_materials and name not in self.model.materials:
                law = self.material(name)
                law.label = name
            elif name in self.model.materials:
                law = self._fiber_law(self.model.materials[name], prop.name)
            else:
                raise ModelError("PMM_HINGE", f"Hinge {prop.name}: the material {name!r} of its fibers is not defined")
            out.append(S.FiberSet(law, np.array(y), np.array(z), np.array(a)))
        ys, zs, As = (np.concatenate([getattr(s_, k) for s_ in out]) for k in ("y", "z", "A"))
        A = float(As.sum())
        if min(float(As @ ys ** 2 - (As @ ys) ** 2 / A), float(As @ zs ** 2 - (As @ zs) ** 2 / A)) <= 1e-12 * A * A and \
                not (prop.dof.upper() == "FPM3" and np.ptp(ys) > 0):
            raise ModelError("PMM_HINGE", f"Hinge {prop.name}: its fibers are on one line - no bending strength about the "
                                          "other axis")
        el = fe.el
        if abs(A / el.A - 1.0) > 0.10 and el.A > 0:  # (fibers of another section than the member's: said)
            self._warn_once(f"Hinge {prop.name}: its fibers' area is {A / el.A:.2f} of the member's")
        return S.FiberSection3D(out, el.G * el.J, f"{prop.name} (typed fibers)")

    def member_fiber_section(self, frame_obj, fe, n: int = 24) -> S.FiberSection3D:
        """(21 Dec 2026) the fiber section of a steel member from its section, or of a concrete column from its own section and bars:
        the concrete outline cut into about n x n fibers (less the bars' area), a fiber at each bar.
        Materials: the concrete's and the bars' nonlinear curves when they have one; otherwise
        unconfined concrete (Kent-Park, f'c at 2 f'c / E, 0.2 f'c at 0.005 - the program's
        "unconfined" curve) and Menegotto-Pinto steel (b = 0.01) - no confinement of the core."""
        if frame_obj is None:
            raise ModelError("PMM_HINGE", "a fiber hinge from the member needs its frame")
        sec = self.model.frame_sections.get(frame_obj.section)
        mat = self.model.materials.get(sec.material) if sec is not None else None
        if (getattr(mat, "type", "") or "").lower() == "steel":  # (23 Dec 2026: only concrete columns before)
            from .fiber_fill import fibers_of_section
            try:
                f = np.array([r[:3] for r in fibers_of_section(self.model, sec.name, n)], float)
            except ValueError as exc:
                raise ModelError("PMM_HINGE", f"Frame {frame_obj.name}: fiber hinge from the member: {exc}") from None
            L = self.U.factor("length")
            return S.FiberSection3D([S.FiberSet(self._fiber_law(mat, frame_obj.name), f[:, 0] * L, f[:, 1] * L, f[:, 2] * L * L)],
                                    fe.el.G * fe.el.J, f"{frame_obj.name} (member)")
        try:
            cmat, smat, (ys, zs, a_c), bars = member_fibers(self.model, frame_obj, n)
        except ValueError as exc:
            raise ModelError("PMM_HINGE", f"Frame {frame_obj.name}: fiber hinge from the member: {exc}") from None
        mc = self._fiber_law(cmat, frame_obj.name)
        sets = [S.FiberSet(mc, ys, zs, a_c)]
        if len(bars):
            sets.append(S.FiberSet(self._fiber_law(smat, frame_obj.name), bars[:, 0], bars[:, 1], bars[:, 2]))
        if not len(bars) or not bars[:, 2].sum() > 0:  # (22 Dec 2026: their size not in the project)
            self._warn_once(f"Fiber hinge of {frame_obj.name}: the member has no bars (or no bar size) - plain concrete")
        return S.FiberSection3D(sets, fe.el.G * fe.el.J, f"{frame_obj.name} (member)")

    def _place_hinges(self, name, fr, eids) -> Dict[int, List[FrameHinge]]:
        return {eid: [self.hinge(p, self.asm.frames[eid], e, fr, x) for p, e, x in items]
                for eid, items in self._hinge_targets(name, fr, eids).items()}

    def _fiber_element(self, fe, prop, first: bool, last: bool) -> NLFrame:
        U = self.U
        sec_i = self.fiber_section(prop.section, fe)
        sec_j = self.fiber_section(prop.section_j, fe) if prop.section_j else sec_i
        kind = prop.integration.lower()
        Lf = fe.kin.Lf
        if kind == "hingeradau":
            lpI = prop.hinge_length_i * U.factor("length") if first else 0.0
            lpJ = prop.hinge_length_j * U.factor("length") if last else 0.0
            if 4 * (lpI + lpJ) >= Lf:
                raise ModelError("HINGE_LENGTH", f"Element of frame {fe.el.object}: 4 (lpI + lpJ) must be below the "
                                                 "member length")
            bi = S.hinge_radau(lpI, lpJ, Lf)
            el = fe.el
            secE = S.ElasticSection3D(el.E * el.A, el.E * el.I33, el.E * el.I22, el.G * el.J)
            secs = [sec_i, secE, secE, secE, secE, sec_j]
        else:
            bi = S.make_integration(prop.integration, prop.n_points)
            secs = [sec_i] * bi.n
        if prop.formulation.lower().startswith("disp"):
            return DispBeamColumn(fe, secs, bi)
        return ForceBeamColumn(fe, secs, bi, max_iters=prop.max_iterations)

    def _hinge_targets(self, name, fr, eids):
        """Element and place of every hinge assignment: {eid: [(property, "I" | "J", xi)]} (22 Dec 2026: hinge_place -
        the place on the clear length, or from an end offset face; ``xi`` None: at the element's end)."""
        from ...design.hinge_limits import assigned
        from .hinge_place import conflicts, targets
        out = {}
        for asg in fr.hinges:
            if self.model.hinge_properties.get(asg.property) is None:
                raise ModelError("UNKNOWN_HINGE", f"Frame {name}: hinge property {asg.property!r} is not defined")
        clash = conflicts(self.model, self.am, name, [self.model.hinge_properties[a.property] for a in fr.hinges])
        if clash:
            raise ModelError("HINGE_CONFLICT", "; ".join(c["message"] for c in clash))
        for t in targets(self.model, self.am, name):
            try:
                prop = assigned(self.model, fr.hinges[t["index"]], self.am, name)
            except ValueError as exc:
                raise ModelError("HINGE_LIMITS", f"Frame {name}: hinge {fr.hinges[t['index']].property}: {exc}") from None
            if t["moved"]:
                L = max(t["length"], 1e-12)
                self.warnings.append(f"Frame {name}: hinge {prop.name} at {t['x'] / L:.3f} is in the rigid part of its end "
                                     f"offset - placed at {t['at'] / L:.3f}")
            out.setdefault(t["element"], []).append((prop, t["end"], t["xi"]))
        return out

    def _negative_limit(self, prop, frame_obj) -> Optional[float]:
        """The limiting negative stiffness ratio of a frame's hinges (Hinge Overwrites), None: none given.  Not over a
        half: at the member's own stiffness its state is no longer one (it snaps back within itself)."""
        r = getattr(frame_obj, "hinge_negative_stiffness", None) if frame_obj is not None else None
        if not r:
            return None
        if float(r) > 0.5:
            self._warn_once(f"Frame {frame_obj.name}: limiting negative stiffness ratio {float(r):g} - 0.5 used")
        return min(float(r), 0.5)

    @staticmethod
    def _placed(h, xi):
        h.xi = xi
        return h

    def hinge(self, prop, fe, end: str, frame_obj=None, xi: Optional[float] = None) -> FrameHinge:
        """``xi``: the hinge's place within the element's flexible length (0..1), None at its ``end``."""
        U = self.U
        dof = prop.dof.upper()
        el = fe.el
        Lf = fe.kin.Lf
        if dof == "M3":
            k_el = 6.0 * el.E * el.I33 / Lf
            fq, dq = U.factor("moment"), 1.0
        elif dof == "M2":
            k_el = 6.0 * el.E * el.I22 / Lf
            fq, dq = U.factor("moment"), 1.0
        elif dof == "P":
            k_el = el.E * el.A / fe.kin.L
            fq, dq = U.factor("force"), U.factor("length")
        elif dof == "T":  # (20 Dec 2026) torsion: on the twist of the member
            k_el = el.G * el.J / fe.kin.L
            fq, dq = U.factor("moment"), 1.0
        elif dof in ("V2", "V3"):  # shear: on the end shear, slip in series
            EI = el.I33 if dof == "V2" else el.I22
            k_el = 12.0 * el.E * EI / Lf ** 3
            fq, dq = U.factor("force"), U.factor("length")
        else:
            raise ModelError("HINGE_DOF", f"Hinge {prop.name}: unsupported DOF {prop.dof!r}")
        labels = [x.upper() for x in (prop.point_labels or [])]
        brittle = None
        member_P = limits_from = None
        if prop.auto:
            pts, acc = self._auto_hinge(prop, fe, frame_obj, k_el)
            pts_n, acc_n = None, None
        else:
            kind = getattr(prop, "curve_kind", "") or ""
            if kind == "curvature" and dof not in ("M2", "M3", "T"):  # (T: twist per length)
                raise ModelError("HINGE_TYPE", f"Hinge {prop.name}: Moment-Curvature is for M2, M3 and T hinges")
            if kind == "strain" and dof not in ("P", "V2", "V3"):
                raise ModelError("HINGE_TYPE", f"Hinge {prop.name}: Stress-Strain is for P / V2 / V3 hinges")
            if kind == "strain":  # the curve in stress: forces of the section's area
                fq = U.factor("stress")
            if kind == "curvature":
                dq = 1.0 / U.factor("length")
            steel_y = None
            if getattr(prop, "yield_from_member", False) or getattr(prop, "use_yield_deformation", False):
                steel_y = self._steel_yield(prop, fe, frame_obj)  # (My SI, the yield stress) or None
            if getattr(prop, "yield_from_member", False):
                if steel_y is not None:
                    my_p = my_n = (steel_y[1] if kind == "strain" else steel_y[0])
                    if kind != "strain" and len(steel_y) > 2 and steel_y[2]:
                        my_n = steel_y[2]  # (P: the expected buckling strength on the compression side)
                elif kind == "strain":
                    raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: Use Yield Stress is for steel members")
                elif self._by_member(prop):
                    my_p = my_n = 1.0  # (worked out with the curve below)
                else:
                    my_p, my_n = self._member_yield(prop, fe, frame_obj, end)
                sf_f, sf_fn = my_p, my_n
            else:
                sf_f = prop.force_sf * fq if prop.force_sf else fq
                sf_fn = prop.force_sf_neg * fq if getattr(prop, "force_sf_neg", 0.0) else sf_f
                if not prop.force_sf and getattr(prop, "behavior", "ductile") != "brittle":
                    # (22 Dec 2026, Codex E2) as before, but said: no SF is 1 model unit
                    self._warn_once(f"Hinge {prop.name}: no force scale factor - 1 {U.label(_fq_name(dof, kind))} "
                                    "(one model unit) used; set it or Use Yield Force")
            if getattr(prop, "use_yield_deformation", False):
                if steel_y is None or dof not in ("M2", "M3", "P", "V2", "V3", "T") or kind:
                    raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: Use Yield Rotation / Displacement is for M2, "
                                                    "M3, P, V2, V3 and T hinges (Moment-Rotation, Force-Displacement) "
                                                    "of steel members")
                # (Eq. 9-1 / FEMA 273 Eq. 5-1 with P = 0: Z Fye L / (6 E I); P: A Fye L / (E A); V: Vy / (12 E I / L^3);
                # T: Ty / (G J / L))
                # - L the member's, however many analysis elements it has
                Lw, Lfm = self._member_flexible(frame_obj, fe)
                k_y = k_el * ((Lf / Lfm) if dof in ("M2", "M3") else (Lf / Lfm) ** 3 if dof in ("V2", "V3") else
                              fe.kin.L / Lw)
                sf_d = sf_dn = steel_y[0] / k_y
                if len(steel_y) > 2 and steel_y[2]:
                    sf_dn = steel_y[2] / k_y  # (P in compression: Pcr / (E A / L))
            else:
                sf_d = prop.deformation_sf * dq if prop.deformation_sf else dq
                sf_dn = prop.deformation_sf_neg * dq if getattr(prop, "deformation_sf_neg", 0.0) else sf_d
                if not prop.deformation_sf and not prop.auto:
                    self._warn_once(f"Hinge {prop.name}: no deformation scale factor - 1 "
                                    f"{U.label('length') if dof in ('P', 'V2', 'V3') else 'rad'} (one model unit) "
                                    "used")
            if kind:
                Lp = self._curve_length(prop, frame_obj, fe)
                sf_d, sf_dn = sf_d * Lp, sf_dn * Lp
            if kind == "strain":
                area = el.A if dof == "P" else (el.As2 if dof == "V2" else el.As3)
                if not area:
                    raise ModelError("HINGE_TYPE", f"Hinge {prop.name}: Stress-Strain needs the section's area")
                sf_f, sf_fn = sf_f * area, sf_fn * area
            if getattr(prop, "behavior", "ductile") == "brittle":
                # force controlled: rigid up to Fmax, then all lost (lose_at_max) or elastic
                fmax = prop.max_force * fq if prop.max_force else prop.max_force_ratio * sf_f
                fmax_n = (prop.max_force_neg * fq if prop.max_force_neg else
                          (prop.max_force_ratio_neg * sf_fn if prop.max_force_ratio_neg else
                           (fmax if prop.max_force else prop.max_force_ratio * sf_fn)))
                if fmax <= 0 or fmax_n <= 0:
                    raise ModelError("HINGE_POINTS", f"Hinge {prop.name}: a force-controlled hinge needs its maximum "
                                                     "force (or the yield force and a ratio)")
                if prop.lose_at_max:
                    pts, pts_n = [(0.0, fmax), (0.0, 0.0)], [(0.0, fmax_n), (0.0, 0.0)]
                else:
                    pts, pts_n = [(0.0, 1e6 * fmax)], [(0.0, 1e6 * fmax_n)]
                acc = prop.acceptance
                acc_n = prop.acceptance_neg
                brittle = {"fmax": fmax, "fmax_neg": fmax_n, "lose": bool(prop.lose_at_max)}
            else:
                if not prop.points:
                    raise ModelError("HINGE_POINTS", f"Hinge {prop.name}: no backbone points")
                for side, typed in (("", prop.points), ("negative side: ", prop.points_neg or ())):
                    wrong = H.curve_problem(typed) if typed and not getattr(prop, "yield_from_member", False) else ""
                    if wrong:
                        raise ModelError("HINGE_POINTS", f"Hinge {prop.name}: {side}{wrong}")
                pts = [(d * sf_d, f * sf_f) for d, f in prop.points]
                if prop.points_neg is not None:
                    pts_n = [(abs(d) * sf_dn, abs(f) * sf_fn) for d, f in prop.points_neg]
                elif (sf_fn, sf_dn) != (sf_f, sf_d):
                    pts_n = [(d * sf_dn, f * sf_fn) for d, f in prop.points]
                else:
                    pts_n = None
                acc = None if prop.acceptance is None else tuple(a * sf_d for a in prop.acceptance)
                acc_n = None if prop.acceptance_neg is None else tuple(a * sf_dn for a in prop.acceptance_neg)
                if acc_n is None and pts_n is not None and acc is not None and sf_dn != sf_d:
                    acc_n = tuple(a * sf_dn for a in prop.acceptance)
        if brittle is None and not prop.auto and getattr(prop, "yield_from_member", False):
            from ...design.hinges_dpt1303 import MEMBER_STANDARDS, member_based
            if (prop.table or {}).get("standard") in MEMBER_STANDARDS:
                # (22 Dec 2026) this member's own values: a table for its material, or its section's analysis
                from ...design import hinge_limits as HL
                try:
                    (sf_f, lp_), (sf_fn, ln_), member_P, _src = HL.member_hinge(
                        self.model, self.am, frame_obj.name, self._frame_end(fe, end), dof, prop.table,
                        prop.yield_factor)
                except ValueError as exc:
                    raise ModelError("HINGE_LIMITS", f"Frame {frame_obj.name}: hinge {prop.name}: {exc} - choose "
                                                     "another source, type the curve or remove the hinge") from None
                for w in {x.warn for x in (lp_, ln_)} - {""}:
                    self._warn_once(f"Hinge {prop.name} (frame {frame_obj.name}): rotations from the section - {w}")
                pts, pts_n = ([(0.0, my), (v.C, my * (1.0 + v.hard)), (v.C, my * v.c), (max(v.E, v.C), my * v.c)]
                              for my, v in ((sf_f, lp_), (sf_fn, ln_)))
                acc, acc_n = tuple(lp_[3:6]), tuple(ln_[3:6])
                limits_from = (lp_.text, ln_.text)
                if np.allclose(pts, pts_n, rtol=1e-9, atol=0.0) and np.allclose(acc, acc_n, rtol=1e-9, atol=0.0):
                    pts_n = acc_n = None  # (the same both ways)
            elif member_based(prop.table):
                # (21 Dec 2026) EN 1998-3 Annex A: the curve and the limits of this member end
                from ...design import hinges_en1998_3 as EN
                try:
                    src = self.am.frames[fe.el.id]
                except (AttributeError, IndexError, TypeError, KeyError):
                    src = fe.el
                rd = getattr(src, "rel_start", 0.0) if end == "I" else getattr(src, "rel_end", 1.0)
                try:
                    sp, sn = EN.member_hinge(self.model, frame_obj.name, "I" if rd <= 0.5 else "J", dof, prop.table)
                except ValueError as exc:
                    raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {prop.name}: {exc}") from None
                from ...design.hinge_limits import en_limits, points_of
                (sf_f, lp_), (sf_fn, ln_) = en_limits((sp, sn), prop.table.get("set"))
                pts, pts_n = points_of(sf_f, lp_), points_of(sf_fn, ln_)
                acc, acc_n = tuple(lp_[3:6]), tuple(ln_[3:6])
        no_drop = brittle is None and frame_obj is not None and getattr(frame_obj, "hinge_no_drop", False)
        if no_drop:  # (Hinge Overwrites: the strength never falls)
            pts, pts_n = (None if side is None else held_up(side) for side in (pts, pts_n))
        kh = prop.rigid_factor * k_el
        # member stiffness seen by the hinge (4EI/L or EA/L): a load drop steeper than half
        # of it would make the member snap back; CSI's vertical drops C-D and after E are
        # regularised to that slope (event-to-event solvers jump instead)
        k_mem = (4.0 / 6.0) * k_el if dof in ("M3", "M2") else k_el
        if xi is not None and dof in ("M2", "M3"):  # (the member's stiffness at a hinge within it)
            k_mem *= 1.0 - 3.0 * xi * (1.0 - xi)
        reg = getattr(prop, "drop_regularisation", None) or self.drop_regularisation
        limit = self._negative_limit(prop, frame_obj)
        if limit is not None:  # (Hinge Overwrites)
            reg = 1.0 / limit

        extend = brittle is None and not prop.drop_after_e and not no_drop

        def total(points, vertical=False):
            """Total-deformation backbone; ``vertical``: drops as vertical slivers,
            returns (points, [(deformation at drop, force loss, sliver width)])."""
            out, drops, last_d, last_f = [], [], 0.0, None
            points, slope = beyond_e(points) if extend else (points, 0.0)
            for dp, f in points:
                f = abs(f)
                d = dp + f / kh
                if last_f is not None and f < last_f:
                    # (as typed when it falls less steeply than half the member's stiffness: 22 Dec 2026, Codex P0-04 -
                    # any fall steeper than a tenth was made vertical at C)
                    need = (2.0 if vertical else reg) * (last_f - f) / k_mem
                    if d - last_d < need:
                        if vertical:
                            eps = 1e-9 * max(last_d, 1e-12)
                            drops.append((last_d, last_f - f, eps))
                            out.append((last_d + eps, f))
                            last_d, last_f = last_d + eps, f
                            if d <= last_d * (1 + 1e-6):
                                continue
                        else:
                            d = last_d + need
                if d <= last_d:
                    d = last_d * (1 + 1e-9) + 1e-12
                out.append((d, f))
                last_d, last_f = d, f
            if prop.drop_after_e and not no_drop and out and out[-1][1] > 0:
                fres = prop.residual * out[-1][1]
                if vertical:
                    eps = 1e-9 * max(out[-1][0], 1e-12)
                    drops.append((out[-1][0], out[-1][1] - fres, eps))
                    out.append((out[-1][0] + eps, fres))
                else:
                    out.append((out[-1][0] + reg * (out[-1][1] - fres) / k_mem, fres))
            if out:  # flat beyond the last point, or its last segment extended
                far = out[-1][0] * 9.0 + 1.0
                out.append((out[-1][0] + far + slope * far / kh, out[-1][1] + slope * far))
            return (out, drops) if vertical else out

        pos = total(pts)
        neg = total(pts_n) if pts_n else None
        vpos, dpos = total(pts, True)
        vneg, dneg = total(pts_n, True) if pts_n else (None, None)
        if dneg is None:
            dneg = list(dpos)
        vertical = None
        if (dpos or dneg) and limit is None:
            vertical = {"pos": vpos, "neg": vneg, "drops_pos": dpos, "drops_neg": dneg}
        hp = dict(getattr(prop, "hyst_params", {}) or {})
        if prop.hysteresis.lower() == "brb hardening" and not prop.auto and brittle is None:
            hp.setdefault("d_sf_pos", sf_d)
            hp.setdefault("d_sf_neg", sf_dn)
        if prop.hysteresis.lower() == "degrading" and not prop.auto and brittle is None:
            hp.setdefault("d_sf_pos", sf_d)
            hp.setdefault("d_sf_neg", sf_dn)
        try:
            # (23 Dec 2026: a force-controlled hinge is rigid until it fails - no loops, whatever the hysteresis stored)
            rule = prop.hysteresis if brittle is None else "Fuse" if brittle["lose"] else "Kinematic"
            mat = HingeMaterial(pos, neg, rule, drop=False, vertical=vertical,
                                hparams=hp if brittle is None else {})
        except ValueError as exc:
            raise ModelError("HINGE_HYSTERESIS", f"Hinge {prop.name}: {exc}") from None
        if neg is not None and brittle is None and prop.hysteresis.lower() in ("kinematic", "brb hardening", "degrading") \
                and not getattr(mat, "iwan_paired", True):
            self.warnings.append(f"Hinge {prop.name}: the {prop.hysteresis} hysteresis pairs the points of the two "
                                 "sides - the sides have another number of hardening segments, so it is built on the "
                                 "positive side")

        def state_pts(points):
            """Total deformations of B, C, D, E when the curve has extra points between them."""
            if not labels or points is None or len(labels) != len(points):
                return None
            out = []
            for name in ("B", "C", "D", "E"):
                if name in labels:
                    dp, f = points[labels.index(name)]
                    out.append(dp + abs(f) / kh)
            return out
        pm = None
        if getattr(prop, "pm_interaction", False) and dof in ("M2", "M3") and brittle is None:
            # (21 Dec 2026) the yield moment follows the axial force (the member's P-M curve)
            from ...design.hinges_dpt1303 import pm_curve, pm_reference
            if frame_obj is None:
                raise ModelError("HINGE_PM", f"Hinge {prop.name}: P-M interaction needs its column")
            try:
                pref = pm_reference(self.model, frame_obj.name, prop) if member_P is None else member_P
                pm = pm_curve(self.model, frame_obj.name, dof, pref,
                              strength=tuple(getattr(prop, "pm_strength", (1.0, 1.0)) or (1.0, 1.0)))
            except ValueError as exc:
                raise ModelError("HINGE_PM", f"Frame {frame_obj.name}: hinge {prop.name}: P-M interaction: {exc}") \
                    from None
        fh = FrameHinge(dof, end, mat, name=prop.name, acceptance=acc, yield_deformation=pos[0][0],
                        backbone_points=pos, acceptance_neg=acc_n,
                        yield_deformation_neg=neg[0][0] if neg else None, backbone_points_neg=neg,
                        state_points=state_pts(pts), state_points_neg=state_pts(pts_n), brittle=brittle, pm=pm)
        fh.xi = xi

        def typed_pts(points):
            """Total deformations of B, C, D, E as typed (what a case with vertical drops follows)."""
            if points is None:
                return None
            at = {n: dp + abs(f) / kh for n, (dp, f) in zip(labels if len(labels) == len(points) else "BCDE", points)}
            return [at[n] for n in "BCDE" if n in at]
        fh.typed_points, fh.typed_points_neg = typed_pts(pts), typed_pts(pts_n)
        # (22 Dec 2026) what this hinge was built with - (plastic deformation, force) in SI, the limits,
        # the scale factors - for the generated hinges window (read only; nothing reads it back)
        here = locals()
        fh.used = {"points": [tuple(map(float, p)) for p in pts],
                   "points_neg": [tuple(map(float, p)) for p in pts_n] if pts_n else None,
                   "acceptance": None if acc is None else tuple(map(float, acc)),
                   "acceptance_neg": None if acc_n is None else tuple(map(float, acc_n)),
                   "force_sf": here.get("sf_f"), "force_sf_neg": here.get("sf_fn"),
                   "def_sf": here.get("sf_d"), "def_sf_neg": here.get("sf_dn"),
                   "brittle": brittle, "force_unit": fq, "def_unit": dq, "pm": pm is not None,
                   "stiffness": float(np.max(fh.material.initial_tangent))}
        if limits_from is not None:
            fh.used.update(limits_from=limits_from, gravity_P=float(member_P))
        return fh

    def coupled_hinge(self, prop, fe, end: str, frame_obj=None):
        """(23 Dec 2026) An interacting P-M hinge (pmm_hinge.CoupledHinge) from its property: the surface by
        ``pm_surface`` with the member's strengths or the typed ones, the curves, the hinge's elastic stiffness
        rigid_factor x the member's (E A / L, 6 E I / L)."""
        from . import pmm_hinge as PH
        U = self.U
        el = fe.el
        dof = prop.dof.upper()
        if dof in ("PARS", "PARC"):
            return self._parametric_hinge(prop, fe, end, frame_obj)
        dims = {"P-M2": ("P", "M2"), "P-M3": ("P", "M3"), "M2-M3": ("M2", "M3"), "IPMM": ("P", "M2", "M3")}[dof]
        fixed = {"P-M2": 0.0, "P-M3": 90.0}.get(dof)
        kind = (prop.pm_surface or "AISC H1").upper()
        F, M = U.factor("force"), U.factor("moment")
        name = prop.name
        by_material = kind.startswith("BY MATERIAL")
        if by_material:
            # (23 Dec 2026) the surface of the member's material, its own strengths: concrete by ACI 318, steel by AISC 342-22
            sec = self.model.frame_sections.get(frame_obj.section) if frame_obj is not None else None
            mat = self.model.materials.get(sec.material) if sec is not None else None
            t = (getattr(mat, "type", "") or "").lower()
            if t not in ("steel", "concrete"):
                raise ModelError("HINGE_INTERACTING", f"Hinge {name}: the surface by material is for steel and concrete "
                                                      "members - choose a surface")
            kind = "AISC 342-22" if t == "steel" else "ACI 318 PHI 1"

        def strengths():
            if getattr(prop, "yield_from_member", False) or by_material:
                sec = self.model.frame_sections.get(frame_obj.section) if frame_obj is not None else None
                mat = self.model.materials.get(sec.material) if sec is not None else None
                if mat is None or (getattr(mat, "type", "") or "").lower() != "steel" or not mat.fy:
                    raise ModelError("HINGE_YIELD", f"Hinge {name}: the strengths from the member are for steel "
                                                    "members (a concrete member: the ACI surface) - type them")
                fye = (mat.fy if self._lower(prop) else mat.fye if getattr(mat, "fye", None) else
                       mat.fy * float(prop.yield_factor or 1.0)) * U.factor("stress")
                from ...model.section_shapes import section_properties
                sp = section_properties(sec, torsion=False)
                if sp is None or not sp.Z33 or not sp.Z22:
                    raise ModelError("HINGE_YIELD", f"Hinge {name}: no plastic moduli for section {sec.name}")
                Py = sec.A * U.factor("area") * fye
                L3 = U.factor("length") ** 3
                return Py, Py, sp.Z22 * L3 * fye, sp.Z33 * L3 * fye
            Pc, Pt, M2, M3 = (float(v) for v in prop.pm_strengths)
            if min(Pc, Pt) <= 0 or ("M2" in dims and M2 <= 0) or ("M3" in dims and M3 <= 0):
                raise ModelError("HINGE_INTERACTING", f"Hinge {name}: give the strengths Pc, Pt, M2, M3 (all over 0) "
                                                      "or take them from the member")
            return Pc * F, Pt * F, (M2 or M3) * M, (M3 or M2) * M

        if kind.startswith("AISC 342"):
            Pc, _Pt, M2p, M3p = strengths()
            sec = self.model.frame_sections.get(frame_obj.section) if frame_obj is not None else None
            wide = self._wide_flange(sec)
            from ...model.section_shapes import section_properties
            sp = section_properties(sec, torsion=False) if sec is not None else None
            if sp is not None and (abs(sp.S33 * 0.5 * sp.depth - sp.I33) > 1e-6 * sp.I33 or
                                   abs(sp.S22 * 0.5 * sp.width - sp.I22) > 1e-6 * sp.I22 or sp.I23):
                self._warn_once(f"Hinge {name}: section {sec.name} is not symmetric about both axes - AISC 342-22 Eq. "
                                "C3-4 gives one strength for both directions; Section plastic gives each its own")
            surf = PH.Surface(PH.aisc342_c34(Pc, M2p, M3p, wide), (Pc, M2p, M3p), PH.COMP,
                              "AISC 342-22 C3-4" + (" (wide flange)" if wide else ""))
        elif kind.startswith("SECTION"):
            # (22 Dec 2026) the section's own fully plastic surface: its outline and Fye, nothing fitted
            if not getattr(prop, "yield_from_member", False):
                raise ModelError("HINGE_INTERACTING", f"Hinge {name}: the Section plastic surface is the member's own - "
                                                      "take the strengths from the member")
            Pc, Pt, M2p, M3p = strengths()
            sec = self.model.frame_sections[frame_obj.section]
            L1 = U.factor("length")
            pts = self._plastic_points(sec)
            if pts is None:
                raise ModelError("HINGE_INTERACTING", f"Hinge {name}: section {sec.name} has no outline for the Section "
                                                      "plastic surface")
            fye = Pc / (sec.A * U.factor("area"))
            Ao = float(pts[0, 0]) * L1 ** 2
            if abs(Ao * fye / Pc - 1.0) > 0.01:
                self._warn_once(f"Hinge {name}: section {sec.name}'s area is {Pc / fye / Ao - 1.0:+.1%} off its "
                                "outline's - the Section plastic surface is the outline's")
            surf = PH.Surface(pts * np.array([L1 ** 2, L1 ** 3, L1 ** 3]) * fye, (Ao * fye, M2p, M3p), PH.COMP,
                              "Section plastic")
        elif kind.startswith("AISC"):
            Pc, Pt, M2p, M3p = strengths()
            surf = PH.Surface(PH.aisc_h1(Pc, Pt, M2p, M3p), (Pc, M2p, M3p), PH.COMP, "AISC H1 (phi 1)")
        elif kind.startswith("ASCE 41-17"):
            # (23 Dec 2026) Eq. 9-7 about each axis; between the axes a straight line at each P (Eq. 9-10, 9-11 with m 1)
            Pc, _Pt, M2p, M3p = strengths()
            surf = PH.Surface(PH.aisc342_c34(Pc, M2p, M3p, False), (Pc, M2p, M3p), PH.COMP, "ASCE 41-17 Eq. 9-7")
        elif kind.startswith("ASCE"):
            if dof not in ("P-M2", "P-M3"):
                raise ModelError("HINGE_INTERACTING", f"Hinge {name}: ASCE 41-13 Eq. 9-4 is a P-M curve of one "
                                                      "plane - for P-M2 or P-M3 hinges (P-M2-M3: AISC 342-22 "
                                                      "or Section plastic)")
            Pc, _Pt, M2p, M3p = strengths()
            ax = "M2" if dof == "P-M2" else "M3"
            Mp = M2p if ax == "M2" else M3p
            surf = PH.Surface(PH.asce41_eq94(Pc, Mp, ax), (Pc, M2p, M3p), ("P", ax), "ASCE 41-13 Eq. 9-4")
        elif kind.startswith("ACI"):
            if frame_obj is None:
                raise ModelError("HINGE_INTERACTING", f"Hinge {name}: the ACI surface needs the member")
            try:
                k = tuple(getattr(prop, "pm_strength", (1.0, 1.0)) or (1.0, 1.0))
                if self._by_member(prop) and ((prop.table or {}).get("inputs") or {}).get("strength"):
                    from ...design.hinge_limits import concrete_factors  # (with its rotations: one set of strengths)
                    k = concrete_factors(prop.table["inputs"])
                elif not self._by_member(prop) and (prop.par or {}).get("strength"):  # (a member's curve made user-defined)
                    from ...design.hinge_limits import concrete_factors
                    k = concrete_factors(prop.par)
                pts, ref = PH.aci_points(self.model, frame_obj.name, k)
            except ValueError as exc:
                raise ModelError("HINGE_INTERACTING", f"Frame {frame_obj.name}: hinge {name}: {exc}") from None
            surf = PH.Surface(pts, ref, PH.COMP, "ACI 318 (phi 1)")
        elif kind.startswith("USER"):
            par = prop.par or {}
            sf = [float(v) for v in par.get("surf_sf") or (1.0, 1.0, 1.0)]
            if min(sf) <= 0.0:
                raise ModelError("HINGE_INTERACTING", f"Hinge {name}: the scale factors of its surface (P, M2, M3) must be over 0")
            pts = [(a * F, b * M, c * M) for a, b, c in PH.user_points(prop.pm_user_surface, par.get("surf_symmetry", ""),
                                                                       par.get("surf_sf") or (1.0, 1.0, 1.0))]
            if len(pts) < 4:
                raise ModelError("HINGE_INTERACTING", f"Hinge {name}: the user surface needs its curves")
            arr = np.array(pts)
            sd = tuple(c for k, c in enumerate(PH.COMP) if np.ptp(arr[:, k]) > 0)
            ref = tuple(float(np.abs(arr[:, k]).max()) or 1.0 for k in range(3))
            surf = PH.Surface(pts, ref, sd, "User")
            if surf.pushed_in:
                self.warnings.append(f"Hinge {name}: the user surface is not convex - {len(surf.pushed_in)} point(s) "
                                     "pushed out to the convex surface")
        else:
            raise ModelError("HINGE_INTERACTING", f"Hinge {name}: unknown interaction surface {prop.pm_surface!r}")
        if getattr(prop, "behavior", "ductile") == "brittle":
            return self._brittle_coupled(prop, PH, surf, dims, fixed, fe, end, self._negative_limit(prop, frame_obj))
        dsf = float(prop.deformation_sf or 1.0)
        par = prop.par or {}
        # (22 Dec 2026, owner: no fewer choices than ETABS's form) Moment - Curvature: x the hinge length
        curved = getattr(prop, "curve_kind", "") == "curvature" and not self._by_member(prop)
        if curved:
            dsf *= U.factor("inverse_length") * self._curve_length(prop, frame_obj, fe)
        own, own_P = None, 0.0
        if self._by_member(prop):
            # (22 Dec 2026) each member's own rotations (a table for its material, or its section's analysis)
            from ...design import hinge_limits as HL
            if frame_obj is None:
                raise ModelError("HINGE_LIMITS", f"Hinge {name}: the rotations from the member need the frame")
            axes = [c for c in dims if c != "P"]
            try:
                own, own_P = HL.member_rotations(self.model, self.am, frame_obj.name, axes, prop.table,
                                                 prop.yield_factor, float(getattr(prop, "buckling_k", 1.0) or 1.0))
            except ValueError as exc:
                raise ModelError("HINGE_LIMITS", f"Frame {frame_obj.name}: hinge {name}: {exc} - choose another "
                                                 "source, type the curve or remove the hinge") from None
            for w in {v.warn for v in own.values()} - {""}:
                self._warn_once(f"Hinge {name} (frame {frame_obj.name}): rotations from the section - {w}")
        curves = [dict(c, P=float(c.get("P", 0.0)) * F,
                       points=[(float(r) * dsf, float(f)) for r, f in c["points"]],
                       acceptance=None if c.get("acceptance") is None else tuple(float(a) * dsf
                                                                                  for a in c["acceptance"]))
                  for c in prop.pm_curves]
        if own is not None:
            curves = [{"P": 0.0, "angle": a, "acceptance": tuple(own[ax][3:6]),
                       "points": [(0.0, 1.0), (own[ax].C, 1.0 + own[ax].hard if "hard" in (prop.table.get("set") or {}) else 1.0), (own[ax].C, own[ax].c),
                                  (max(own[ax].E, own[ax].C), own[ax].c)]}
                      for a, ax in ((0.0, "M2"), (90.0, "M3"), (180.0, "M2"), (270.0, "M3")) if ax in own]
        if not curves:
            if not prop.points:
                raise ModelError("HINGE_POINTS", f"Hinge {name}: no moment-rotation curve")
            curves = [{"P": 0.0, "angle": fixed if fixed is not None else 0.0,
                       "points": [(float(r) * dsf, float(f)) for r, f in prop.points],
                       "acceptance": None if prop.acceptance is None else tuple(float(a) * dsf
                                                                               for a in prop.acceptance)}]
        if own is None and getattr(prop, "behavior", "") != "brittle":
            for c in curves:
                wrong = H.curve_problem(c["points"])
                if wrong:
                    raise ModelError("HINGE_POINTS", f"Hinge {name}: the curve at {float(c.get('angle') or 0.0):g} deg, P {float(c.get('P') or 0.0):g}: "
                                                     f"{wrong}")
        shapes, yield_rot = [], None
        if own is None and not curved and getattr(prop, "use_yield_deformation", False):
            shapes = curves
            curves, yield_rot = self._yield_rotations(prop, frame_obj, curves, dims)
        no_drop = frame_obj is not None and getattr(frame_obj, "hinge_no_drop", False)
        if no_drop:
            curves, shapes = ([dict(c, points=held_up(c["points"])) for c in cs] for cs in (curves, shapes))
        elif not prop.drop_after_e and any(last_slope(c["points"]) for c in curves):
            curves, shapes = ([dict(c, points=extended(c["points"])) for c in cs] for cs in (curves, shapes))
        Lf = fe.kin.Lf
        kmap = {"P": el.E * el.A / fe.kin.L, "M2": 6.0 * el.E * el.I22 / Lf, "M3": 6.0 * el.E * el.I33 / Lf}
        kh = [prop.rigid_factor * kmap[c] for c in dims]
        h = PH.CoupledHinge(dims, end, surf, curves, kh, name=name, axial_hardening=bool(prop.pm_axial_hardening)
                            and own is None, residual=float(prop.residual or 0.0), fixed_angle=fixed, label=prop.dof,
                            drop_after_e=bool(prop.drop_after_e) and not no_drop, by_rotation=own is not None or par.get("measure") == "rotation",
                            symmetric=own is None and {"double": True, "circular": "circular"}.get(par.get("symmetry"), False),
                            names=(prop.point_labels if own is None else None) or ("B", "C", "D", "E"),
                            P=0.0 if "P" in dims else -own_P if own is not None else
                            float(par.get("P_fixed", 0.0) or 0.0) * F)
        h.shapes, h.yield_rot = shapes, yield_rot
        if par.get("loops") == "takeda":  # (24 Dec 2026: the member's yield rotation, My LC / (3 EI))
            lc = float((prop.table or {}).get("lv_ratio", 0.5) or 0.5) if own is not None else 0.5
            h.takeda = tuple(abs(surf.ref[PH.COMP.index(c)]) / kmap[c] * 2.0 * lc for c in ("M2", "M3"))
        limit = self._negative_limit(prop, frame_obj)
        if limit is not None:
            h.fall_k = (limit * kmap["M2"] * 4.0 / 6.0, limit * kmap["M3"] * 4.0 / 6.0)
        if h.P:
            try:
                h._G(1.0)
            except ValueError as exc:
                raise ModelError("HINGE_INTERACTING", f"Frame {frame_obj.name if frame_obj is not None else '?'}: {exc}") from None
        if own is not None:
            h.own, h.gravity_P = own, own_P
        return h

    def _brittle_coupled(self, prop, PH, surf, dims, fixed, fe, end, limit=None):
        """(23 Dec 2026) A force-controlled interacting hinge: rigid up to the surface x the capacity factor; there it loses
        all its force (``lose_at_max``: every component), else it stays elastic - judged only."""
        phi = float(prop.max_force_ratio or 0.0)
        if phi <= 0.0:
            raise ModelError("HINGE_INTERACTING", f"Hinge {prop.name}: the capacity factor must be over 0")
        surf.ref = surf.ref * phi
        el, Lf = fe.el, fe.kin.Lf
        kmap = {"P": el.E * el.A / fe.kin.L, "M2": 6.0 * el.E * el.I22 / Lf, "M3": 6.0 * el.E * el.I33 / Lf}
        P = 0.0 if "P" in dims else float((prop.par or {}).get("P_fixed", 0.0) or 0.0) * self.U.factor("force")
        h = PH.CoupledHinge(dims, end, surf, [{"P": 0.0, "angle": 0.0, "points": [(0.0, 1.0), (0.0, 0.0)],
                                               "acceptance": None}],
                            [prop.rigid_factor * kmap[c] for c in dims], name=prop.name, axial_hardening=True,
                            residual=0.0, fixed_angle=fixed, label=prop.dof, names=("B", "E"), P=P)
        h.FLOOR = 0.001  # (at a thousandth of its strength it is broken: no force after that step)
        if limit is not None:  # (Hinge Overwrites)
            h.fall_k = (limit * kmap["M2"] * 4.0 / 6.0, limit * kmap["M3"] * 4.0 / 6.0)
        h.brittle = {"lose": bool(prop.lose_at_max),
                     "acceptance": None if prop.acceptance is None else tuple(float(a) for a in prop.acceptance)}
        if P:
            try:
                h._G(1.0)
            except ValueError as exc:
                raise ModelError("HINGE_INTERACTING", str(exc)) from None
        return h

    def _yield_rotations(self, prop, frame_obj, curves, dims):
        """(22 Dec 2026) (the curves of an interacting hinge at their angles with the rotations x the yield rotation of a
        steel member in double curvature, Z Fye L / (6 E I) (FEMA 356 Eq. 5-1; one curve for all angles: at the axes),
        the yield rotations about axes 2 and 3).  Between the axes the ellipse (CoupledHinge.yield_rotation): the two
        axes' ratios added as squares - no standard gives a yield rotation there."""
        L = None
        if frame_obj is not None:
            a, b = self.model.points[frame_obj.point_i], self.model.points[frame_obj.point_j]
            L = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * self.U.factor("length")
        sec = self.model.frame_sections.get(frame_obj.section) if frame_obj is not None else None
        mat = self.model.materials.get(sec.material) if sec is not None else None
        if mat is None or (getattr(mat, "type", "") or "").lower() != "steel" or not mat.fy:
            raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: Use Yield Rotation is for steel members")
        from ...model.section_shapes import section_properties
        sp = section_properties(sec, torsion=False)
        if sp is None or not sp.Z33 or not sp.Z22:
            raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: no plastic moduli for section {sec.name}")
        fye = mat.fye if getattr(mat, "fye", None) else mat.fy * float(prop.yield_factor or 1.0)
        L1 = self.U.factor("length")
        th = {"M2": sp.Z22 / sp.I22 * fye / mat.E * L / L1 / 6.0, "M3": sp.Z33 / sp.I33 * fye / mat.E * L / L1 / 6.0}
        if len({float(c["angle"]) % 360.0 for c in curves}) == 1 and "M2" in dims and "M3" in dims:
            curves = [dict(c, angle=x) for c in curves for x in (0.0, 90.0, 180.0, 270.0)]
        out = []
        for c in curves:
            t = math.radians(float(c["angle"]))
            k = 1.0 / math.hypot(math.cos(t) / th["M2"], math.sin(t) / th["M3"])
            out.append(dict(c, points=[(r * k, f) for r, f in c["points"]],
                            acceptance=None if c["acceptance"] is None else tuple(v * k for v in c["acceptance"])))
        return out, (th["M2"], th["M3"])

    @staticmethod
    def _wide_flange(sec) -> bool:
        """An I section with equal flanges (AISC 342-22 C3-7, C3-8: wide-flange sections)."""
        if sec is None or getattr(sec, "shape", "") != "I" or getattr(sec, "geometry", None):
            return False
        b2, tf2 = getattr(sec, "t2b", None), getattr(sec, "tfb", None)
        return (not b2 or abs(b2 - sec.t2) < 1e-9 * sec.t2) and (not tf2 or abs(tf2 - sec.tf) < 1e-9 * sec.tf)

    _plastic: Dict[str, object] = {}

    def _plastic_points(self, sec):
        """section_shapes.plastic_surface of a steel section (model length units; kept by its outline)."""
        from ...model import section_shapes as SS
        key = SS._key(sec)
        if key not in self._plastic:
            lo = SS.section_loops(sec)
            if len(self._plastic) > 200:
                self._plastic.clear()
            self._plastic[key] = None if lo is None else SS.plastic_surface(
                [P if SS.signed_area(P) > 0 else P[::-1] for P in lo[0]] +
                [P if SS.signed_area(P) < 0 else P[::-1] for P in lo[1]])
        return self._plastic[key]

    def _parametric_hinge(self, prop, fe, end, frame_obj):
        """(24 Dec 2026) A parametric P-M2-M3 hinge: its scale factors from the member (ETABS's Use Yield Forces -
        steel A Fye, Z Fye; concrete the nominal Po, As fy and Mn at the balanced point of the section and its
        bars, PB that point (22 Dec 2026); Use Yield Deformations, steel only - Py L / (E A), My L / (6 E I)) or
        typed."""
        from . import pmm_hinge as PH
        U = self.U
        el = fe.el
        kind = "steel" if prop.dof.upper() == "PARS" else "concrete"
        par = dict(PH.PARAM_DEFAULTS)
        par.update(prop.par or {})
        name = prop.name
        a, b = (self.model.points.get(frame_obj.point_i), self.model.points.get(frame_obj.point_j)) \
            if frame_obj is not None else (None, None)
        Lm = (math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * U.factor("length")
              if a is not None and b is not None else fe.kin.L)
        F, M, L1 = U.factor("force"), U.factor("moment"), U.factor("length")
        sf = {"Pt": float(par.get("sf_Pt", 0.0)) * F, "Pc": float(par.get("sf_Pc", 0.0)) * F,
              "M2": float(par.get("sf_M2", 0.0)) * M, "M3": float(par.get("sf_M3", 0.0)) * M}
        dsf = {"Pt": float(par.get("dsf_Pt", 0.0)) * L1, "Pc": float(par.get("dsf_Pc", 0.0)) * L1,
               "M2": float(par.get("dsf_M2", 0.0)), "M3": float(par.get("dsf_M3", 0.0))}
        lp = None
        if getattr(prop, "curve_kind", "") == "curvature":
            # (22 Dec 2026, Codex P2-9: Moment - Curvature) the bending deformation SFs are curvatures: x the hinge
            # length, the plastic rotation of a uniform plastic curvature over it
            lp = (prop.curve_length_rel * self._clear_length(name, frame_obj, fe, prop.curve_length_of) if prop.curve_length_relative
                  else prop.curve_length_abs * L1)  # (of the clear length: _curve_length)
            if not lp > 0:
                raise ModelError("HINGE_PARAMETRIC", f"Hinge {name}: the hinge length must be over 0")
            dsf["M2"] *= lp / L1
            dsf["M3"] *= lp / L1
        if getattr(prop, "yield_from_member", False):
            if frame_obj is None:
                raise ModelError("HINGE_YIELD", f"Hinge {name}: the yield forces from the member need the frame")
            if kind == "steel":
                sec = self.model.frame_sections.get(frame_obj.section)
                mat = self.model.materials.get(sec.material) if sec is not None else None
                if mat is None or (getattr(mat, "type", "") or "").lower() != "steel" or not mat.fy:
                    raise ModelError("HINGE_YIELD", f"Hinge {name}: a parametric steel hinge on a member not of steel")
                fye = (mat.fye if getattr(mat, "fye", None) else mat.fy * float(prop.yield_factor or 1.0)) \
                    * U.factor("stress")
                from ...model.section_shapes import section_properties
                sp = section_properties(sec, torsion=False)
                if sp is None or not sp.Z33 or not sp.Z22:
                    raise ModelError("HINGE_YIELD", f"Hinge {name}: no plastic moduli for section {sec.name}")
                Py = sec.A * U.factor("area") * fye
                sf = {"Pt": Py, "Pc": Py, "M2": sp.Z22 * L1 ** 3 * fye, "M3": sp.Z33 * L1 ** 3 * fye}
                lb = float(par.get("lb", 0.0) or 0.0)
                if lb > 0 and (par.get("limits") or "typed") != "typed":
                    # (22 Dec 2026) lateral-torsional buckling (AISC 342-22 C2.3a.1): the yield moment M3 is MCE
                    from ...design import hinges_aisc342 as A342
                    from ...design.hinge_limits import cb_linear
                    from ...design.hinges_steel41 import SteelRefused, i_section
                    try:
                        sf["M3"] = min(sf["M3"], A342.flexure(i_section(self.model, sec, mat), fye, "33", lb * Lm,
                                                              cb_linear(float(prop.lc_ratio), lb))[0])
                    except SteelRefused as exc:
                        raise ModelError("HINGE_YIELD", f"Hinge {name}: lateral-torsional buckling: {exc}") from None
                if getattr(prop, "compression_yield", "") == "buckling":
                    # (22 Dec 2026, Codex E1) the compression scale factor at the member's expected buckling
                    # strength (AISC E3, phi 1, Fye, K x the frame's length) - by default A Fye, the Pye of
                    # ASCE 41-13 Eq. 9-4
                    sf["Pc"] = self._steel_buckling(prop, sec, mat, fye, frame_obj, fe)
            else:
                import copy as _copy
                from ...design.hinges_dpt1303 import balanced_point, mn_at
                from ...design.interaction import NotSupported, column_section
                try:
                    cs = _copy.deepcopy(column_section(self.model, frame_obj.name))
                except NotSupported as exc:
                    raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {name}: {exc}") from None
                if not cs.bars:
                    raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {name}: the yield forces from "
                                                    "the member need its bars")
                from ...design.hinge_limits import concrete_factors
                kf = concrete_factors(par.get("inputs"))  # (24 Dec 2026: expected strengths, when asked for)
                cs.fc, cs.fy = cs.fc * kf[0], cs.fy * kf[1]
                Po = 0.85 * cs.fc * (cs.Ag - cs.Ast) + cs.fy * cs.Ast
                # (22 Dec 2026, Codex E1 C1) PB: the section's balanced point (ACI 318-19 21.2.2.1: 0.003 at the
                # extreme fibre as the extreme tension bar reaches fy / Es) about axis 3, not the typed ratio; the
                # moment scale factors: Mn at PB
                PB = min(max(balanced_point(cs, 0.0)[0], 0.0), 0.999 * Po)
                par["pb"] = PB / Po
                sf = {"Pt": cs.fy * cs.Ast, "Pc": Po, "M2": mn_at(cs, PB, math.pi / 2), "M3": mn_at(cs, PB, 0.0)}
        # (22 Dec 2026) the gravity axial force (compression +): typed, or - for rotations from a table or the section
        # - this member's own
        how = par.get("limits") or "typed"
        Pg, Pg_from = float(par.get("stiff_P", 0.0) or 0.0) * F, "typed"
        if how != "typed" and par.get("pg", "auto") != "typed":
            Pg, Pg_from = self.gravity_P(prop, frame_obj)
        if getattr(prop, "use_yield_deformation", False):
            if kind != "steel":
                dsf = self._concrete_yield_deformations(prop, frame_obj, sf, Lm, Pg)
            else:
                dsf = {"Pt": sf["Pt"] * Lm / (el.E * el.A), "Pc": sf["Pc"] * Lm / (el.E * el.A),
                       "M2": sf["M2"] * Lm / (6.0 * el.E * el.I22), "M3": sf["M3"] * Lm / (6.0 * el.E * el.I33)}
        for k in ("PU", "PL", "VU", "VL"):  # (22 Dec 2026) capacities dependent on P (and V): SI forces
            par[k + "f"] = float(par.get("cap" + k, 0.0) or 0.0) * F
        where = f"frame {frame_obj.name}" if frame_obj is not None else "a frame"
        for k, lab in (("Pt", "tension"), ("Pc", "compression"), ("M2", "bending axis 2"), ("M3", "bending axis 3")):
            if not sf[k] > 0:
                raise ModelError("HINGE_PARAMETRIC", f"Hinge {name} ({where}): the force scale factor, {lab}, must be "
                                                     "over 0 - Use Yield Forces or type it")
            if not dsf[k] > 0:
                un = U.label("length") if k[0] == "P" else "rad"
                raise ModelError("HINGE_PARAMETRIC", f"Hinge {name} ({where}): the deformation scale factor, {lab} "
                                                     f"[{un}], must be over 0")
        texts = {}
        if how != "typed":
            texts = self._computed_rotations(prop, how, kind, par, dsf, frame_obj, Pg, Lm)
            texts["P"] = Pg_from
        Lf = fe.kin.Lf
        kh = [prop.rigid_factor * k for k in (el.E * el.A / fe.kin.L, 6.0 * el.E * el.I22 / Lf,
                                              6.0 * el.E * el.I33 / Lf)]
        if frame_obj is not None and getattr(frame_obj, "hinge_no_drop", False):  # (Hinge Overwrites: no loss)
            par.update(loss="none", **{k: 1e9 for k in ("eT", "eC", "e2", "e3")})
        h = PH.ParametricHinge(end, par, sf, dsf, kh, kind=kind, name=name, label=prop.dof.upper())
        h.length = lp
        h.limits_from, h.gravity_P = texts, Pg
        return h

    def gravity_P(self, prop, frame_obj):
        """(22 Dec 2026) the member's axial force under gravity (N, compression +) and where it is from."""
        from ...design.hinge_limits import gravity_P
        if frame_obj is None:
            raise ModelError("HINGE_LIMITS", f"Hinge {prop.name}: the rotations from the member need the frame")
        try:
            P, src = gravity_P(self.model, self.am, frame_obj.name)
        except Exception as exc:  # noqa: BLE001 (the linear analysis stopped: its own message)
            raise ModelError("HINGE_LIMITS", f"Hinge {prop.name}: no gravity axial force for frame {frame_obj.name} "
                                             f"({exc}) - type it") from None
        if src.startswith("no "):
            self._warn_once(f"Hinge {prop.name}: {src} - the gravity axial force taken as 0; type it if there is one")
        return P, src

    def _computed_rotations(self, prop, how, kind, par, dsf, frame_obj, Pg, Lm) -> dict:
        """(22 Dec 2026, owner: worked out besides the table) C, D, E, D / B and IO, LS, CP of a parametric hinge put
        into ``par`` (multiples of the deformation scale factors) from a standard's table or from the member's own
        section (design.hinge_limits: the section's not over the table's unless ``cap_table`` is off, the table's E
        and residual beyond C), and {axis: where from}."""
        from ...design import hinge_limits as HL
        name = prop.name
        if frame_obj is None:
            raise ModelError("HINGE_LIMITS", f"Hinge {name}: the rotations from the member need the frame")
        f = frame_obj.name
        K, lc = float(getattr(prop, "buckling_k", 1.0) or 1.0), float(prop.lc_ratio)
        lb = float(par.get("lb", 0.0) or 0.0)
        Cb = HL.cb_linear(lc, lb)
        got, texts = {}, {}
        try:
            Fye = HL.expected_yield(self.model, f, prop.yield_factor) if kind == "steel" else 0.0
            ax = ""
            for ax in ("M2", "M3"):
                if how == "table":
                    r = HL.with_set(lambda: HL.by_table(self.model, f, ax, Pg, Lm, Fye, K, lb * Lm, Cb, par.get("inputs")),
                                    par.get("set"))
                else:
                    r = HL.with_set(lambda: HL.by_section_held(
                        self.model, f, ax, Pg, Lm, lc, Fye, K, bool(par.get("cap_table", True)), lb * Lm, Cb,
                        par.get("inputs")), par.get("set"))
                got[ax] = min(r, key=lambda v: (v.cp, v.C))  # (one set for both directions: the smaller)
                texts[ax] = got[ax].text
                if got[ax].warn:
                    self._warn_once(f"Hinge {name} (frame {f}): rotations from the section - {got[ax].warn}")
            ax = "axial"
            eT, eC, texts["E"] = HL.axial_E(self.model, f, Pg, Lm, Fye, K)
        except ValueError as exc:
            raise ModelError("HINGE_LIMITS", f"Frame {f}: hinge {name}, {ax}: {exc} - choose another source, type the "
                                             "rotations or remove the hinge") from None
        for ax, n in (("M2", "2"), ("M3", "3")):
            g, sf = got[ax], dsf[ax]
            par["c" + n] = par["u" + n] = g.C / sf
            par["e" + n] = g.E / sf
        par["eT"], par["eC"] = eT / dsf["Pt"], eC / dsf["Pc"]
        a, b = got["M2"], got["M3"]
        par["dc"] = 1.0  # (the drop at C)
        par["loss"] = "independent"
        par["dB_bend"] = min(a.c, b.c)
        par["dB_axial"] = 1.0  # (c is of the moment at the member's P; the axial load is carried up to b)
        par["u"] = 1.0 + min(a.hard, b.hard)
        if "hard" in (par.get("set") or {}):  # (a strength at C set in the property: a rise to it)
            par["curve"] = "trilinear"
        par["cap"], par["cap_dep"] = "independent", []
        par["io"], par["ls"], par["cp"] = (x / dsf["M3"] for x in (b.io, b.ls, b.cp))
        par["ratio2"] = min(((x / dsf["M2"]) / (y / dsf["M3"]) for x, y in ((a.io, b.io), (a.ls, b.ls), (a.cp, b.cp))
                             if y > 0), default=1.0)
        return texts

    def _concrete_yield_deformations(self, prop, frame_obj, sf, Lm, Pg) -> dict:
        """(22 Dec 2026) The yield deformations of a concrete column from its force scale factors: the effective
        rigidities of ASCE 41-17 Table 10-5 (page image checked; Errata 1-4 change its wall row only) - Ec Ag in
        compression, Es As in tension, in flexure 0.3 Ec Ig up to 0.1 Ag f'c of gravity compression and 0.7 from 0.5,
        linear between - and the rotation at yield of a member in double curvature, M L / (6 E I) (as steel's, ASCE
        41-13 Eq. 9-2).  Ag, Ig the gross section, without the property modifiers; f'c the material's."""
        from ...design.interaction import NotSupported, column_section
        from ...model.section_shapes import section_properties
        U = self.U
        name = prop.name
        if frame_obj is None:
            raise ModelError("HINGE_YIELD", f"Hinge {name}: the yield deformations from the member need the frame")
        try:
            cs = column_section(self.model, frame_obj.name)
        except NotSupported as exc:
            raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {name}: {exc}") from None
        sec = self.model.frame_sections[frame_obj.section]
        sp = section_properties(sec, torsion=False)
        if not cs.bars or sp is None:
            raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {name}: the yield deformations from the "
                                            "member need its bars and outline")
        Ec = self.model.materials[sec.material].E * U.factor("stress")
        k = self.column_stiffness_factor(Pg / (cs.Ag * cs.fc))
        L4 = U.factor("length") ** 4
        return {"Pt": sf["Pt"] * Lm / (cs.Es * cs.Ast), "Pc": sf["Pc"] * Lm / (Ec * cs.Ag),
                "M2": sf["M2"] * Lm / (6.0 * k * Ec * sp.I22 * L4), "M3": sf["M3"] * Lm / (6.0 * k * Ec * sp.I33 * L4)}

    @staticmethod
    def column_stiffness_factor(r: float) -> float:
        """ASCE 41-17 Table 10-5, columns: EI / (Ec Ig) at the gravity compression ratio P / (Ag f'c)."""
        return 0.3 + 0.4 * min(max((r - 0.1) / 0.4, 0.0), 1.0)

    def _clear_length(self, hinge: str, frame_obj, fe, of: str = "clear") -> float:
        """The member's length between its end offsets (m); ``of`` "joints": joint to joint (older files)."""
        from .hinge_place import frame_span
        span = frame_span(self.am, frame_obj.name) if frame_obj is not None else None
        if span is None:
            return fe.kin.L
        L, oi, oj = span
        if of == "joints":
            a, b = self.model.points[frame_obj.point_i], self.model.points[frame_obj.point_j]
            return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * self.U.factor("length")
        if frame_obj is not None:  # (offsets typed that leave no clear length: the mesh keeps 1 % of it, a hinge none)
            a = b = 0.0
            if not self.model.frame_auto_end_offsets(frame_obj):
                a, b = (float(getattr(frame_obj, k) or 0.0) * self.U.factor("length") for k in ("end_offset_i", "end_offset_j"))
            if a + b >= L * (1.0 - 1e-9):
                raise ModelError("HINGE_LENGTH", f"Frame {frame_obj.name}: hinge {hinge}: the end offsets leave no clear "
                                                 "length for a relative hinge length")
        return L - oi - oj

    def _member_flexible(self, frame_obj, fe) -> Tuple[float, float]:
        """(whole length, flexible length) of the member of a frame (m) - of all its analysis elements."""
        eids = self.am.object_to_frames.get(frame_obj.name, []) if frame_obj is not None else []
        if len(eids) < 2:
            return fe.kin.L, fe.kin.Lf
        k = [self.asm.frames[e].kin for e in eids]
        return sum(x.L for x in k), sum(x.Lf for x in k)

    def _curve_length(self, prop, frame_obj, fe) -> float:
        """(23 Dec 2026) The hinge length (SI) of a Moment-Curvature / Stress-Strain curve."""
        if getattr(prop, "curve_length_relative", True):
            # (22 Dec 2026, Codex P0-02) of the member's clear length: its length less the end offsets - however many
            # analysis elements it has (before: joint to joint)
            Lp = float(prop.curve_length_rel) * self._clear_length(prop.name, frame_obj, fe, prop.curve_length_of)
        else:
            Lp = float(prop.curve_length_abs) * self.U.factor("length")
        if Lp <= 0:
            raise ModelError("HINGE_TYPE", f"Hinge {prop.name}: the hinge length must be over 0")
        return Lp

    def _steel_yield(self, prop, fe, frame_obj):
        """(23 Dec 2026) A steel member's yield (SI): (Z Fye for M2 / M3, A Fye for P, Vy for V2 / V3; Fye[, the P
        hinge's compression strength]) with the section (model.section_shapes) and the material's Fye (fy x the
        hinge's yield_factor when the material has none); None for a member not of steel.  Vy: FEMA 273 Eq. 5-8
        (0.6 Fye d tw, an I section's web, h/tw <= 418/sqrt(Fy)), else AISC 360-16 Chapter G with Fye
        (hinges_steel41.shear_strength)."""
        if frame_obj is None:
            return None
        sec = self.model.frame_sections.get(frame_obj.section)
        mat = self.model.materials.get(sec.material) if sec is not None else None
        if mat is None or (getattr(mat, "type", "") or "").lower() != "steel":
            return None
        if not mat.fy:
            raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: the steel of frame {frame_obj.name} has no fy")
        S = self.U.factor("stress")
        fye_mat = getattr(mat, "fye", None)
        fy = mat.fy * S if self._lower(prop) else \
            fye_mat * S if fye_mat else mat.fy * S * float(getattr(prop, "yield_factor", 1.0) or 1.0)
        dof = prop.dof.upper()
        if dof == "P":
            py = sec.A * self.U.factor("area") * fy
            if getattr(prop, "compression_yield", "") == "buckling":
                return py, fy, self._steel_buckling(prop, sec, mat, fy, frame_obj, fe)
            return py, fy
        if dof in ("M2", "M3"):
            from ...model.section_shapes import section_properties
            sp = section_properties(sec, torsion=False)
            Z = (sp.Z33 if dof == "M3" else sp.Z22) if sp is not None else 0.0
            if not Z:
                raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: no plastic modulus for section {sec.name}")
            return Z * self.U.factor("length") ** 3 * fy, fy
        if dof in ("V2", "V3"):
            from ...design import hinges_steel41 as S41
            try:
                s41 = S41.i_section(self.model, sec, mat)
                if dof == "V2" and s41.kind == "I":
                    try:
                        return S41.shear_strength("ASCE 41-13", s41, fy, "M3")[0], fy
                    except S41.SteelRefused:
                        pass  # (h/tw over the limit: AISC 360-16 G2.1 with Cv1)
                return S41.shear_strength("ASCE 41-17", s41, fy, "M3" if dof == "V2" else "M2")[0], fy
            except S41.SteelRefused as exc:
                raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: Use Yield Force of a shear hinge: {exc}") from None
        if dof == "T":
            return self._steel_torsion(prop, sec, mat, fy, frame_obj, fe), fy
        raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: Use Yield Force is not done for a {dof} hinge")

    @staticmethod
    def _lower(prop) -> bool:
        """The strength of a force-controlled hinge at the standards' lower bound: the specified fy, not Fye."""
        return bool(getattr(prop, "lower_bound", False)) and getattr(prop, "behavior", "ductile") == "brittle"

    def _steel_torsion(self, prop, sec, mat, fy, frame_obj, fe) -> float:
        """(24 Dec 2026) The yield torque (N m) of a steel member, AISC 360-16 H3 with Fye: rectangular HSS / box
        Tn = Fcr C (H3-1), Fcr by H3-3 to H3-5 (h the flat width of the longer side, B4.1b(d)), C = 2 (B - t) (H
        - t) t - 4.5 (4 - pi) t^3 (the User Note); round HSS / pipe C = pi (D - t)^2 t / 2, Fcr the larger of
        H3-2a (the frame's length) and H3-2b, not over 0.6 Fy; other (open) shapes H3.3(b) shear yielding Fn =
        0.6 Fy with the St. Venant stress T t / J (the thickest plate; warping stresses not included)."""
        U = self.U
        L1 = U.factor("length")
        E = mat.E * U.factor("stress")
        shape = sec.shape or ""
        if shape == "Box":
            H, B = sec.t3 * L1, sec.t2 * L1
            t = min(sec.tf, sec.tw) * L1
            r_in = max((sec.r or 0.0) * L1 - t, 0.0)
            h = max(H, B) - 2 * t - 2 * r_in if sec.r else max(H, B) - 3 * t
            C = 2 * (B - t) * (H - t) * t - 4.5 * (4 - math.pi) * t ** 3
            lim1, lim2 = 2.45 * math.sqrt(E / fy), 3.07 * math.sqrt(E / fy)
            ht = h / t
            if ht <= lim1:
                Fcr = 0.6 * fy
            elif ht <= lim2:
                Fcr = 0.6 * fy * lim1 / ht
            elif ht <= 260:
                Fcr = 0.458 * math.pi ** 2 * E / ht ** 2
            else:
                raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: h/t {ht:.0f} over 260 (AISC 360-16 H3.1)")
            return Fcr * C
        if shape in ("Pipe", "Circular") and sec.tw:
            D, t = sec.t3 * L1, sec.tw * L1
            a, b = self.model.points.get(frame_obj.point_i), self.model.points.get(frame_obj.point_j)
            Lm = (math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * L1 if a is not None and b is not None else fe.kin.L)
            C = math.pi * (D - t) ** 2 * t / 2
            Fcr = min(max(1.23 * E / (math.sqrt(Lm / D) * (D / t) ** 1.25), 0.60 * E / (D / t) ** 1.5), 0.6 * fy)
            return Fcr * C
        tmax = max(sec.tf or 0.0, sec.tw or 0.0) * L1
        J = sec.J * U.factor("length") ** 4
        if tmax <= 0 or J <= 0:
            raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: the section's J and plate thickness are needed for the "
                                            "yield torque")
        return 0.6 * fy * J / tmax

    def _steel_buckling(self, prop, sec, mat, fye, frame_obj, fe) -> float:
        """(23 Dec 2026) The expected buckling strength (N) of a steel P hinge's member: FEMA 273 5.5.2.3 (as
        columns, 5.4.2.3: AISC with phi 1 and Fye) by AISC 360-10 E3 (= AISC LRFD 1993 E2), K about both axes
        over the frame's length - the hinge's ``buckling_k`` (1 by default; 22 Dec 2026, a cantilever: 2.0 in
        theory, AISC 360-16 Commentary Table C-A-7.1); slender walls by E7 (hinges_steel41.pcl_360_10)."""
        import dataclasses as _dc
        from ...design import hinges_steel41 as S41
        a, b = self.model.points.get(frame_obj.point_i), self.model.points.get(frame_obj.point_j)
        L = (math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * self.U.factor("length")
             if a is not None and b is not None else fe.kin.L)
        K = float(getattr(prop, "buckling_k", 1.0) or 1.0)
        if K <= 0:
            raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: the effective length factor K must be over 0")
        try:
            s41 = _dc.replace(S41.i_section(self.model, sec, mat), fy=fye)
            return S41.pcl_360_10(s41, K * L, K * L)[0]
        except S41.SteelRefused as exc:
            raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: the buckling strength of frame {frame_obj.name}: "
                                            f"{exc}") from None

    @staticmethod
    def _by_member(prop) -> bool:
        from ...design.hinges_dpt1303 import MEMBER_STANDARDS
        return (getattr(prop, "table", None) or {}).get("standard") in MEMBER_STANDARDS

    def _frame_end(self, fe, end: str) -> str:
        """The frame's end ("I" / "J") nearest the element end a hinge is on."""
        try:
            src = self.am.frames[fe.el.id]
        except (AttributeError, IndexError, TypeError, KeyError):
            src = fe.el
        rd = getattr(src, "rel_start", 0.0) if end == "I" else getattr(src, "rel_end", 1.0)
        return "I" if rd <= 0.5 else "J"

    def _member_yield(self, prop, fe, frame_obj, end):
        """(My+, My-) in SI of a table hinge taking the yield force from its member's bars."""
        from ...design.hinge_limits import concrete_factors
        from ...design.hinges_dpt1303 import member_yield
        if frame_obj is None:
            raise ModelError("HINGE_YIELD", f"Hinge {prop.name}: the yield force from the member needs a frame")
        # the frame end nearest the element end the hinge is on
        try:
            src = self.am.frames[fe.el.id]
        except (AttributeError, IndexError, TypeError):
            src = fe.el
        rd = getattr(src, "rel_start", 0.0) if end == "I" else getattr(src, "rel_end", 1.0)
        if prop.dof.upper() == "P" and not prop.table:
            # (22 Dec 2026, Codex E2) a concrete axial hinge's Use Yield Force: tension As fy (ACI 318-19
            # 22.4.3.1, Pnt), compression Po = 0.85 f'c (Ag - Ast) + fy Ast (22.4.2.2) of the member's section
            from ...design.interaction import NotSupported, column_section
            try:
                cs = column_section(self.model, frame_obj.name)
            except NotSupported as exc:
                raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {prop.name}: {exc}") from None
            if not cs.bars:
                raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {prop.name}: the yield force from "
                                                "the member needs its bars")
            Po = 0.85 * cs.fc * (cs.Ag - cs.Ast) + cs.fy * cs.Ast
            if self._lower(prop):  # (ACI 318-19 Table 22.4.2.1: Pn,max 0.80 Po with ties, 0.85 Po with spirals)
                Po *= 0.85 if cs.spiral else 0.80
            return cs.fy * cs.Ast, Po
        if prop.dof.upper() in ("V2", "V3") and not prop.table:
            # (23 Dec 2026) ETABS's Use Yield Force of a concrete shear hinge: Vc + Vs of the member's ties
            from ...design.performance import concrete_shear_lower, concrete_shear_yield
            try:
                if self._lower(prop):
                    from ...design.hinge_limits import gravity_P
                    N = gravity_P(self.model, self.am, frame_obj.name)[0] if frame_obj.type == "Column" else 0.0
                    v = concrete_shear_lower(self.model, frame_obj.name, "I" if rd <= 0.5 else "J", prop.dof, N)[0]
                    return v, v
                v = concrete_shear_yield(self.model, frame_obj.name, "I" if rd <= 0.5 else "J", prop.dof)[0]
            except ValueError as exc:
                raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {prop.name}: {exc}") from None
            return v, v
        table = prop.table or {"member": "column" if getattr(frame_obj, "type", "") == "Column" else "beam"}
        try:
            return member_yield(self.model, frame_obj.name, prop.dof.upper(), "I" if rd <= 0.5 else "J", table,
                                concrete_factors(prop.par))
        except ValueError as exc:
            raise ModelError("HINGE_YIELD", f"Frame {frame_obj.name}: hinge {prop.name}: {exc}") from None

    def _auto_hinge(self, prop, fe, frame_obj, k_el):
        """Backbone (plastic deformation, force) in SI and acceptance for automatic hinges."""
        U = self.U
        p = prop.auto_params
        kind = prop.auto.lower()
        sec = self.model.frame_sections.get(frame_obj.section) if frame_obj is not None else None
        if kind in ("asce41-steelbeam", "asce41-steel-beam"):
            if sec is None or sec.shape != "I":
                raise ModelError("AUTO_HINGE", f"Hinge {prop.name}: ASCE 41 steel beam hinges need an I section")
            L = U.factor("length")
            fy = p.get("fy", None)
            if fy is None:
                mat = self.model.materials[sec.material]
                fy = mat.fy
            if fy is None:
                raise ModelError("AUTO_HINGE", f"Hinge {prop.name}: steel yield stress fy is not given")
            fy = fy * U.factor("stress") * p.get("expected_factor", 1.1)
            Z = H.i_plastic_modulus(sec.t3 * L, sec.t2 * L, sec.tf * L, sec.tw * L)
            My = Z * fy
            theta_y = My / k_el  # ASCE 41 Eq. 9-1: Z Fye lb / (6 E I)
            a, b, c, io, ls, cp = H.asce41_steel_beam(theta_y, p.get("compactness", 0.0))
            hard = 0.03 * k_el * a / My  # 3 % strain hardening between B and C
            return H.csi_points_from_abc(My, a, b, c, hard), (io, ls, cp)
        if kind in ("asce41-rcbeam", "asce41-rc-beam"):
            My = p.get("My")
            if My is None:
                fsn = p.get("fiber_section")
                if not fsn:
                    raise ModelError("AUTO_HINGE", f"Hinge {prop.name}: give My or a fiber section for RC beam hinges")
                mc = H.moment_curvature(self.fiber_section(fsn, fe), 0.0, "z", kappa_max=0.08, n=160, eps_cu=0.004)
                My = H.yield_and_ultimate(mc)["My"]
            else:
                My = My * U.factor("moment")
            a, b, c, io, ls, cp = H.asce41_rc_beam(p.get("rho_ratio", 0.0), bool(p.get("conforming", 1)),
                                                   p.get("shear_index", 3.0))
            return H.csi_points_from_abc(My, a, b, c, p.get("hardening", 0.1)), (io, ls, cp)
        raise ModelError("AUTO_HINGE", f"Hinge {prop.name}: unknown automatic hinge {prop.auto!r}")

    # ---------------------------------------------------------------- links
    def walls(self) -> list:
        """(22 Dec 2026) Nonlinear wall elements (wall.NLWallShell) for the elements of wall areas
        with a wall hinge (model.nonlinear.WallHinge): the membrane's vertical stress by the
        concrete's and the vertical bars' curves (see wall.py)."""
        from .wall import NLWallShell
        m, U = self.model, self.U
        areas = {n: a for n, a in m.areas.items() if getattr(a, "wall_hinge", None) is not None}
        if not areas:
            return []
        L = U.factor("length")
        out = []
        notes = set()
        tall = set()

        def law(mat, make, what):
            name = getattr(mat, "nonlinear", None) if mat is not None else None
            nm = m.nonlinear_materials.get(name) if name else None
            if nm is None:
                nm = make()
                if (what, nm.name) not in notes:
                    notes.add((what, nm.name))
                    self.warnings.append(f"Wall hinges: {nm.notes}")
            return make_material(nm.type, nm.si_params(U))

        by_area: Dict[str, list] = {}
        for se in self.asm.shells:
            if se.el.object in areas:
                by_area.setdefault(se.el.object, []).append(se)
        for name, ses in by_area.items():
            a, wh = areas[name], areas[name].wall_hinge
            if a.type != "Wall":
                self.warnings.append(f"Wall hinge on {name}: not a wall area - ignored")
                continue
            if getattr(wh, "kind", "Layered") in ("Fiber", "PM3"):
                w = (self._fiber_wall if wh.kind == "Fiber" else self._pm3_wall)(name, a, wh, ses, law, notes)
                if w is not None:
                    out.append(w)
                continue
            mc, mb, rho, ze, rho_end = self._wall_materials(name, a, wh, law)[:5]
            # the wall's extent along its local 1 axis (the elements' axes) for the end zones
            ax = ses[0].axes[0]
            pts = np.array([m.points[p].xyz for p in a.points], float) * L
            s_all = pts @ ax
            s0, s1 = float(s_all.min()), float(s_all.max())
            for se in ses:
                if len(set(se.el.nodes)) != 4:
                    self.warnings.append(f"Wall hinge on {name}: element {se.el.id} is a triangle - kept linear")
                    continue
                if abs(se.axes[1][2]) < 0.99:
                    self.warnings.append(f"Wall hinge on {name}: element {se.el.id} is not upright (local 2 not "
                                         "vertical) - kept linear")
                    continue
                sx = se.xyz @ ax
                x0, x1 = float(sx.min()), float(sx.max())
                w = max(x1 - x0, 1e-12)
                hz = float(np.ptp(se.xyz[:, 2]))
                if hz > 4.0 * w or w > 4.0 * hz:
                    tall.add(name)
                over = (max(0.0, min(x1, s0 + ze) - max(x0, s0)) + max(0.0, min(x1, s1) - max(x0, s1 - ze))) if ze else 0.0
                r = rho + rho_end * over / w
                out.append(NLWallShell(se, mc, mb, r, se.el.E, name))
        if tall:
            self.warnings.append("Wall hinges: elements with an aspect ratio over 4 on " + ", ".join(sorted(tall)[:6])
                                 + (" ..." if len(tall) > 6 else "") + " - the wall's strength is sampled at two "
                                 "points per element each way: mesh finer in the height near where it yields")
        return out

    def _wall_materials(self, name, a, wh, law):
        """The concrete and bar curves of a wall hinge (SI) and the data the hinge needs."""
        from ...model.nonlinear import NonlinearMaterial
        m, U = self.model, self.U
        sec = m.shell_sections.get(a.section)
        cmat = m.materials.get(getattr(sec, "material", "") or "")
        if cmat is None or not getattr(cmat, "fc", None):
            raise ModelError("WALL_HINGE", f"Wall hinge on {name}: the wall's material has no concrete strength (fc)")
        from ...model.wall_rebar import boundary_bars, wall_bars
        r = wall_bars(m, a)
        if r is None:
            raise ModelError("WALL_HINGE", f"Wall hinge on {name}: the wall has no bars (Detailing > Add/Edit Wall "
                                           "Rebar)")
        bmat = m.materials.get(r.material)
        size = m.rebar_sizes.get(r.size)
        if bmat is None or size is None or not getattr(bmat, "fy", None):
            raise ModelError("WALL_HINGE", f"Wall hinge on {name}: the wall's bars need a material with fy and a "
                                           "bar size (Detailing > Add/Edit Wall Rebar)")
        e0 = min(max(2.0 * cmat.fc / cmat.E, 1e-4), 0.01)
        mc = law(cmat, lambda: _note(NonlinearMaterial.unconfined_concrete(f"{cmat.name} (wall)", cmat.fc, e0, 0.005),
                                     f"{cmat.name}: unconfined concrete, no tension, for the walls (no curve given)"),
                 "c")
        mb = law(bmat, lambda: _note(NonlinearMaterial.rebar(f"{bmat.name} (wall)", bmat.fy, bmat.E, 0.01),
                                     f"{bmat.name}: Menegotto-Pinto steel, b = 0.01, for the wall bars (no curve given)"),
                 "s")
        if r.spacing <= 0 or r.curtains < 1:
            raise ModelError("WALL_HINGE", f"Wall hinge on {name}: bar spacing and curtains must be positive")
        L, A2, S_ = U.factor("length"), U.factor("length") ** 2, U.factor("stress")
        rho = r.curtains * size.area * A2 / (r.spacing * L)  # (m2 per m of wall)
        n_end, end_size, end_len = boundary_bars(r)
        ze = end_len * L if n_end > 0 else 0.0
        esz = m.rebar_sizes.get(end_size) if n_end > 0 else None
        if n_end > 0 and (esz is None or ze <= 0):
            raise ModelError("WALL_HINGE", f"Wall hinge on {name}: the boundary bars need a bar size and a length")
        # the boundary bars in place of the web bars over the boundary (the web's taken off there); a
        # wall hinge of a file of 22 Dec 2026 before the walls' own bars: its end bars were more bars
        legacy = getattr(a, "wall_rebar", None) is None
        rho_end = (n_end * esz.area * A2 / ze - (0.0 if legacy else rho)) if ze > 0 else 0.0
        return mc, mb, rho, ze, rho_end, cmat.fc * S_, bmat.fy * S_, bmat.E * S_

    def _fiber_wall(self, name, a, wh, ses, law, notes):
        """A fiber wall hinge (wall.WallFrame): the wall object is one element; its equivalent frame
        is a force-based fiber member of the whole wall section, with plastic hinge lengths at its
        ends (ASCE 41-17 10.7.2.2: 0.5 x the wall length, not over its height, unless given) and the
        elastic wall (the section's modifiers f22, f12) between."""
        from ..elements.frame import FrameFormulation
        from ...mesh.analysis_model import FrameElement
        from .wall import WallFrame
        if getattr(wh, "shear", "Elastic") == "Table 10-20":
            self.warnings.append(f"Wall hinge on {name}: the shear hinge (Table 10-20) is for P-M3 walls - this fiber "
                                 "wall's shear stays elastic")
        if len(ses) != 1 or len(set(ses[0].el.nodes)) != 4:
            self.warnings.append(f"Wall hinge on {name}: a fiber wall hinge needs the wall as one four-node "
                                 "element (a rectangular wall without openings) - kept linear")
            return None
        se = ses[0]
        if abs(se.axes[1][2]) < 0.99:
            self.warnings.append(f"Wall hinge on {name}: the wall is not upright (local 2 not vertical) - kept linear")
            return None
        mc, mb, rho, ze, rho_end, fc, fy, Es = self._wall_materials(name, a, wh, law)
        xy = se.xy
        bot = np.argsort(xy[:, 1])[:2]
        top = np.argsort(xy[:, 1])[2:]
        lw = float(abs(xy[bot[1], 0] - xy[bot[0], 0]))
        lt = float(abs(xy[top[1], 0] - xy[top[0], 0]))
        H = float(np.mean(xy[top, 1]) - np.mean(xy[bot, 1]))
        if lw <= 0 or H <= 0 or abs(lw - lt) > 1e-6 * max(lw, 1.0) or abs(xy[bot[0], 1] - xy[bot[1], 1]) > 1e-6 * H:
            self.warnings.append(f"Wall hinge on {name}: a fiber wall hinge needs a rectangular wall - kept linear")
            return None
        el = se.el
        t = float(el.thickness)
        Ec, G = float(el.E), float(el.G)
        f22 = float(el.modifiers[1]) if el.modifiers is not None else 1.0
        f12 = float(el.modifiers[2]) if el.modifiers is not None else 1.0
        # the wall section: concrete strips along the wall (two rows through the thickness) and the
        # bars smeared over the strips (curtains, plus the end zones' bars over their zones)
        n = max(20, int(np.ceil(lw / 0.1)))
        dy = lw / n
        y = -lw / 2 + dy * (np.arange(n) + 0.5)
        rho_y = rho + np.where((y < -lw / 2 + ze) | (y > lw / 2 - ze), rho_end, 0.0)
        As = rho_y * dy
        Ac = np.maximum(t * dy - As, 0.0)

        def section():
            sets = [S.FiberSet(mc, np.concatenate([y, y]), np.concatenate([np.full(n, -t / 4), np.full(n, t / 4)]),
                               np.concatenate([Ac / 2, Ac / 2]))]
            if np.any(As > 0):
                sets.append(S.FiberSet(mb, y, np.zeros(n), As))
            return S.FiberSection3D(sets, G * lw * t ** 3 / 3.0 * 1e-3, f"{name} (wall)")
        Ig = t * lw ** 3 / 12.0
        secE = S.ElasticSection3D(Ec * t * lw * f22, Ec * Ig * f22, Ec * lw * t ** 3 / 12.0, G * lw * t ** 3 / 3.0)
        lp = (wh.hinge_length * self.U.factor("length")) if wh.hinge_length > 0 else min(0.5 * lw, H)
        why = ("given" if wh.hinge_length > 0 else "ASCE 41-17 10.7.2.2: 0.5 lw, not over the height")
        ax = se.axes
        xb = np.mean(se.xyz[bot], axis=0)
        xt = np.mean(se.xyz[top], axis=0)
        axes = np.vstack([ax[1], ax[0], np.cross(ax[1], ax[0])])
        fel = FrameElement(id=el.id, object=name, node_i=-1, node_j=-1, E=Ec, G=G, A=t * lw * f22,
                           As2=t * lw * f12, As3=0.0, J=lw * t ** 3 / 3.0, I22=lw * t ** 3 / 12.0, I33=Ig * f22,
                           mass_per_length=0.0, weight_per_length=0.0, axes=axes)
        fe = FrameFormulation(fel, xb, xt)
        if 8.0 * lp < 0.9 * H:
            bi = S.hinge_radau(lp, lp, H)
            secs = [section(), secE, secE, secE, secE, section()]
            mode = f"plastic hinges {lp:.3g} m long at both ends ({why}), elastic between"
        else:
            bi = S.lobatto(5)
            secs = [section()] * 5
            mode = f"fiber sections along the whole height (Lobatto 5): lp {lp:.3g} m ({why}) is over a quarter of it"
        fb = WallFiberMember(fe, secs, bi, G * t * lw * f12)
        ys = [-lw / 2, lw / 2]
        info = {"EI": 0.35 * Ec * Ig, "lp_i": lp, "lp_j": lp, "y_extreme": ys, "eps_y": abs(fy / Es) if Es else None,
                "eps_c0": e0_of(mc), "lw": lw, "t": t, "H": H, "fc": fc, "fy": fy, "y_bars": y, "A_bars": As,
                "boundary": getattr(wh, "boundary", "Not confined"), "mode": mode}
        w = WallFrame(se, fb, name, info)
        return w

    def _pm3_wall(self, name, a, wh, ses, law, notes):
        """(22 Dec 2026) A P-M3 wall hinge (wall.WallPMFrame): the wall object is one element; its
        equivalent frame is elastic (the wall section's stiffness and modifiers f22, f12) with a
        rigid-plastic M3 hinge at each end - ASCE 41-17 Fig. 10-1(a), B-C flat (10.3.1.2.2 allows 0 to
        10 %), a, b, c and IO, LS, CP of Table 10-19 (i) for the wall's axial and shear ratios and
        boundary; the yield moment Mn(P) of the wall's section and bars (ACI block, phi 1, the
        strengths times the expected / specified factors) follows the axial force.  The ratios are
        those at the start of the case after the one it continues from (WallPMFrame.start_case):
        P then, V = 2 Mn(P) / the height of the wall stack above the section (10.7.2.4.1's
        cantilever-wall shear, read here for the table); before that, P = 0."""
        from ..elements.frame import FrameFormulation
        from ...design import hinges_walls41 as W
        from ...mesh.analysis_model import FrameElement
        from ...model.nonlinear import HingeProperty
        from ...model.wall_rebar import wall_stacks
        from .wall import WallPMFrame
        if len(ses) != 1 or len(set(ses[0].el.nodes)) != 4:
            self.warnings.append(f"Wall hinge on {name}: a P-M3 wall hinge needs the wall as one four-node element "
                                 "(a rectangular wall without openings) - kept linear")
            return None
        se = ses[0]
        if abs(se.axes[1][2]) < 0.99:
            self.warnings.append(f"Wall hinge on {name}: the wall is not upright (local 2 not vertical) - kept linear")
            return None
        _mc, _mb, rho, ze, rho_end, fc, fy, Es = self._wall_materials(name, a, wh, law)
        fcE, fyE = fc * float(getattr(wh, "fc_factor", 1.0) or 1.0), fy * float(getattr(wh, "fy_factor", 1.0) or 1.0)
        xy = se.xy
        bot = np.argsort(xy[:, 1])[:2]
        top = np.argsort(xy[:, 1])[2:]
        lw = float(abs(xy[bot[1], 0] - xy[bot[0], 0]))
        lt = float(abs(xy[top[1], 0] - xy[top[0], 0]))
        H = float(np.mean(xy[top, 1]) - np.mean(xy[bot, 1]))
        if lw <= 0 or H <= 0 or abs(lw - lt) > 1e-6 * max(lw, 1.0) or abs(xy[bot[0], 1] - xy[bot[1], 1]) > 1e-6 * H:
            self.warnings.append(f"Wall hinge on {name}: a P-M3 wall hinge needs a rectangular wall - kept linear")
            return None
        el = se.el
        t = float(el.thickness)
        Ec, G = float(el.E), float(el.G)
        f22 = float(el.modifiers[1]) if el.modifiers is not None else 1.0
        f12 = float(el.modifiers[2]) if el.modifiers is not None else 1.0
        n = max(20, int(np.ceil(lw / 0.1)))
        dy = lw / n
        y = -lw / 2 + dy * (np.arange(n) + 0.5)
        As = (rho + np.where((y < -lw / 2 + ze) | (y > lw / 2 - ze), rho_end, 0.0)) * dy
        cs = W.wall_section(lw, t, y, As, fcE, fyE, Es)
        P_tab, mp_tab, mn_tab = W.pm_table(cs)
        Pa = np.asarray(P_tab, float)
        Ig = t * lw ** 3 / 12.0
        ax = se.axes
        xb = np.mean(se.xyz[bot], axis=0)
        xt = np.mean(se.xyz[top], axis=0)
        axes = np.vstack([ax[1], ax[0], np.cross(ax[1], ax[0])])
        fel = FrameElement(id=el.id, object=name, node_i=-1, node_j=-1, E=Ec, G=G, A=t * lw * f22,
                           As2=t * lw * f12, As3=0.0, J=lw * t ** 3 / 3.0, I22=lw * t ** 3 / 12.0, I33=Ig * f22,
                           mass_per_length=0.0, weight_per_length=0.0, axes=axes)
        fe = FrameFormulation(fel, xb, xt)
        Lm = self.U.factor("length")
        st = wall_stacks(self.model).get(name)
        h_above = (st["top"] - st["zb"]) * Lm if st else H
        boundary = getattr(wh, "boundary", "Not confined")
        fM = self.U.factor("moment")
        builder = self
        # (22 Dec 2026) the shear hinge: Vn of ACI 318-19 18.10.4.1 (the horizontal bars, expected strengths)
        shear = getattr(wh, "shear", "Elastic") == "Table 10-20"
        Vn = alpha_c = None
        k_story = None
        if shear:
            from ...model.wall_rebar import wall_bars
            r = wall_bars(self.model, a)
            hs = self.model.rebar_sizes.get(getattr(r, "h_size", "") or "")
            if hs is None or not getattr(r, "h_spacing", 0):
                raise ModelError("WALL_HINGE", f"Wall hinge on {name}: a shear hinge needs the wall's horizontal bars "
                                               "(Detailing > Add/Edit Wall Rebar)")
            rho_t = r.curtains * hs.area * Lm * Lm / (r.h_spacing * Lm * t)
            hw = (st["top"] - st["base"]) * Lm if st else H
            Vn, alpha_c = W.shear_strength_aci(fcE, fyE, rho_t, lw, t, max(hw, H) / lw)
            # the wall object's own lateral stiffness (ends held from turning): its elastic drift at Vn is
            # taken off the table's total drifts to give the hinge's slip
            k_story = 1.0 / (H / (G * t * lw * f12) + H ** 3 / (12.0 * Ec * Ig * f22))
        fV = self.U.factor("force")

        def make(Pc: float):
            """The two hinges (I bottom, J top) and what they were made with, for the axial force Pc
            (N, compression +)."""
            sides = []
            for th in (0.0, np.pi):
                Mn, At, Ac = W.nominal_at(cs, Pc, th)
                V = W.table_shear(Mn, h_above)
                axial, shear_r = W.ratios_si(At, Ac, fyE, Pc, t, lw, fcE, V)
                sides.append((Mn, axial, shear_r, W.table_10_19(axial, shear_r, boundary), V))
            (mp, ax_p, sh_p, cp_, Vp), (mn, ax_n, sh_n, cn_, Vneg) = sides
            if mp <= 0 or mn <= 0:
                raise ModelError("WALL_HINGE", f"Wall hinge on {name}: no moment strength at P = {Pc / 1e3:.4g} kN")
            ap, bp, c_p = cp_[:3]
            an, bn, c_n = cn_[:3]
            k = mn / mp
            prop = HingeProperty(f"{name}-M3", dof="M3", points=[(0.0, 1.0), (ap, 1.0), (ap, c_p), (max(bp, ap), c_p)],
                                 points_neg=[(0.0, k), (an, k), (an, k * c_n), (max(bn, an), k * c_n)],
                                 force_sf=mp / fM, deformation_sf=1.0, acceptance=tuple(cp_[3:]),
                                 acceptance_neg=tuple(cn_[3:]), hysteresis="Takeda")
            pm = (Pa, np.asarray(mp_tab) / mp, np.asarray(mn_tab) / mn)
            hs = []
            for end in ("I", "J"):
                h = builder.hinge(prop, fe, end, None)
                h.name = f"{name}-M3-{end}"
                h.pm = pm
                h.pm_state = (Pc, 1.0)
                hs.append(h)
            used = {"P": Pc, "Mn+": mp, "Mn-": mn, "axial+": ax_p, "shear+": sh_p, "axial-": ax_n, "shear-": sh_n,
                    "criteria+": tuple(cp_), "criteria-": tuple(cn_), "V+": Vp, "V-": Vneg, "h_above": h_above}
            if shear:
                crit = W.table_10_20(ax_p)
                d_, e_, _g, c_ = crit[:4]
                dy = Vn / k_story
                sC = max(d_ / 100.0 * H - dy, 1e-6 * H)
                sE = max(e_ / 100.0 * H - dy, sC * (1 + 1e-6))
                vprop = HingeProperty(f"{name}-V2", dof="V2", points=[(0.0, 1.0), (sC, 1.0), (sC, c_), (sE, c_)],
                                      force_sf=Vn / fV, deformation_sf=1.0 / Lm, hysteresis="Takeda")
                hv = builder.hinge(vprop, fe, "I", None)
                hv.name = f"{name}-V2"
                hs.append(hv)
                force_ctrl = Pc > 0.15 * lw * t * fcE
                used.update({"Vn": Vn, "alpha_c": alpha_c, "shear_criteria": tuple(crit), "drift_y": dy / H,
                             "shear_force_controlled": force_ctrl, "slip_C": sC, "slip_E": sE})
            return hs, used

        hinges, used = make(0.0)
        frame = ElasticHingeFrame(fe, hinges)
        info = {"lw": lw, "t": t, "H": H, "fc": fcE, "fy": fyE, "boundary": boundary, "used": used,
                "mode": "elastic wall (section stiffness and modifiers), rigid-plastic M3 hinges at both ends"}
        if f22 > 0.5 and ("pm3", "f22") not in notes:
            notes.add(("pm3", "f22"))
            self.warnings.append("Wall hinges P-M3: the elastic wall takes the wall section's stiffness and modifiers "
                                 "(ASCE 41-17 Table 10-5: 0.35 Ec Ig in flexure for cracked walls) - f22 is over 0.5 "
                                 f"on {name}")
        return WallPMFrame(se, frame, name, info, make)

    def links(self) -> List[Link]:
        out = []
        U = self.U
        for k, (name, lk) in enumerate(self.model.links.items()):
            prop = self.model.link_properties.get(lk.property)
            if prop is None:
                raise ModelError("UNKNOWN_LINK_PROPERTY", f"Link {name}: property {lk.property!r} is not defined")
            ni = self.am.point_to_node.get(lk.point_i)
            nj = self.am.point_to_node.get(lk.point_j) if lk.point_j else None
            if ni is None or (lk.point_j and nj is None):
                raise ModelError("LINK_POINT", f"Link {name}: point not found in the analysis model")
            xi = self.am.nodes[ni].xyz
            if nj is not None and np.linalg.norm(self.am.nodes[nj].xyz - xi) > 1e-9:
                axes = frame_axes(xi, self.am.nodes[nj].xyz, lk.angle)
            else:  # zero length / grounded: axis 1 = +Z (CSI)
                axes = frame_axes(np.zeros(3), np.array([0.0, 0.0, 1.0]), lk.angle)
            mats = {}
            for d in prop.dofs:
                mats[_DOF_INDEX[d.dof.upper()]] = self._link_material(d)
            link = Link(k, ni, nj, axes, mats, name)
            link.mass = float(prop.mass) * U.factor("mass")
            out.append(link)
        return out

    def linear_links(self) -> List[Link]:
        """The links of the linear analyses (linear static, modal, response spectrum,
        linear time histories): every DOF with its linear (initial) stiffness - the
        effective stiffness of the nonlinear types - and the damping of Linear DOFs."""
        out = []
        for lk in self.links():
            mats = {}
            for i, m in lk.mats.items():
                k0 = float(np.asarray(m.initial_tangent).ravel()[0])
                mats[i] = Elastic(k0, eta=getattr(m, "eta", 0.0) if isinstance(m, Elastic) else 0.0)
            R = lk.Tg[:3, :3] if len(lk.nodes) == 1 else lk.Tg[:3, 6:9]
            link = Link(lk.id, lk.nodes[0], lk.nodes[1] if len(lk.nodes) > 1 else None, R, mats, lk.name)
            link.mass = lk.mass
            out.append(link)
        return out

    def _link_material(self, d) -> UniaxialMaterial:
        U = self.U
        rot = d.dof.upper().startswith("R")
        kq = U.factor("rotational_stiffness" if rot else "translational_stiffness")
        fq = U.factor("moment" if rot else "force")
        dq = 1.0 if rot else U.factor("length")
        t = d.type.lower()
        k = d.k * kq
        if t == "linear":
            return Elastic(k, eta=d.c * kq)
        if t == "wen":
            m = BoucWen.csi_wen(k, d.yield_force * fq, d.post_yield_ratio, d.exponent if d.exponent != 1.0 else 2.0)
            return Parallel([m, Viscous(d.c * kq, 1.0)]) if d.c else m
        if t == "elasticpp":
            return ElasticPP(k, d.yield_force * fq / k)
        if t == "damper":
            c = d.c * fq / dq ** d.exponent
            v = Viscous(c, d.exponent)
            return Parallel([v, Elastic(k)]) if k else v
        if t == "multilinear":
            pts = [(abs(x) * dq, abs(f) * fq) for x, f in d.points if x != 0]
            return HingeMaterial(pts, None, d.hysteresis, drop=False)
        raise ModelError("LINK_TYPE", f"Unknown link DOF type {d.type!r}")


def e0_of(mat) -> Optional[float]:
    """The strain at a concrete curve's peak stress (its parameters), if it has one."""
    p = mat.params() if hasattr(mat, "params") else {}
    e = p.get("epsc0")
    return abs(e) if e else None


class WallFiberMember(ForceBeamColumn):
    """(22 Dec 2026) A wall's equivalent frame: a force-based fiber member with the wall's shear
    flexibility (elastic, G A_v) added to its in-plane bending - the basic moments Mi, Mj give a
    constant shear (Mi + Mj) / L."""

    kind = "WallFiberMember"

    def __init__(self, fe, sections, integration, GAv: float):
        super().__init__(fe, sections, integration, shear=(GAv, 0.0))


def _note(nm, text):
    nm.notes = text
    return nm


def _fq_name(dof: str, kind: str) -> str:
    """The quantity of a hinge's force scale factor."""
    if kind == "strain":
        return "stress"
    return "force" if dof in ("P", "V2", "V3") else "moment"


def _inside(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Points (x, y) inside the polygon (even-odd rule)."""
    res = np.zeros(len(x), dtype=bool)
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        cross = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        res ^= cross & (x < xi)
    return res
