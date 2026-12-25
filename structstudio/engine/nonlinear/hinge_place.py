"""Where the hinges of a frame go (22 Dec 2026).

One rule for the analysis (the builder), the results (each hinge's generated name and place)
and the windows (Assign's check of the places, the generated hinges):

* a hinge is given relative to the CLEAR length - between the end offsets, 0 the face at I,
  1 the face at J - or at a distance from the I- or J-end offset face (Codex's ETABS 21.1
  check, 22 Dec 2026: ETABS keeps what was typed and the place it gives);
* the analysis has it there (Codex P0-01, 22 Dec 2026; before: at the nearest element end, up to half the
  member away): the mesher gives the member a joint at a hinge between its faces
  (mesh.mesher._hinge_cuts), and a hinge within an element - at the face of an end offset that is
  not all rigid, or close to a joint - acts on the section forces of its place (``xi``: 0..1 along
  the element's flexible length);
* each hinge of a frame is named frame + "H" + its number in the frame's list (ETABS's
  generated names, B10H1, B10H2).

Units: the analysis model is in SI; distances returned are SI unless said otherwise."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ...model.base import ModelError

# the starting curve of a hinge with no source of its own (points (plastic rotation, M / My) B to E; IO, LS, CP):
# to be set by the user, not a standard's
USER_START = dict(points=[(0.0, 1.0), (0.015, 1.1), (0.015, 0.2), (0.025, 0.2)], acceptance=(0.003, 0.012, 0.015))


def start_values(prop, units) -> List[str]:
    """(22 Dec 2026, Codex P2-8) What of a hinge property still is a starting value no document gives - [] when
    nothing is, or for a parametric hinge once marked checked."""
    dof = (prop.dof or "").upper()
    L = units.factor("length")
    if dof in ("PARS", "PARC"):
        from .pmm_hinge import PARAM_DEFAULTS, placeholders
        par = dict(PARAM_DEFAULTS)
        par.update(prop.par or {})
        dsf = None if prop.use_yield_deformation else {
            k: float(par.get("dsf_" + k, 0.0) or 0.0) * (L if k[0] == "P" else 1.0) for k in ("Pt", "Pc", "M2", "M3")}
        return placeholders(par, dsf)
    if prop.is_pmm or prop.table or getattr(prop, "behavior", "") == "brittle":
        return []
    out = []

    def same(a, b):
        return len(a or ()) == len(b) and all(abs(x - y) < 1e-12 for p, q in zip(a, b) for x, y in zip(p, q))
    curves = [c["points"] for c in prop.pm_curves] if prop.is_interacting and prop.pm_curves else [prop.points]
    if any(same(c, USER_START["points"]) for c in curves):
        out.append("the curve and IO, LS, CP")
    if dof in ("P", "V2", "V3") and not prop.use_yield_deformation and \
            abs(prop.deformation_sf * L - 1e-3) < 1e-12:
        out.append("deformation SF (1 mm)")
    if dof in ("P", "V2", "V3", "T") and not prop.yield_from_member and abs(
            prop.force_sf * units.factor("moment" if dof == "T" else "force") - 1e3) < 1e-6:
        out.append(f"force SF (1 {'kN m' if dof == 'T' else 'kN'})")  # (23 Dec 2026)
    return out


def start_value_issues(model) -> List[Tuple[str, str, List[str]]]:
    """[(property, message, its frames)] of the hinge properties assigned that still have starting values."""
    used: Dict[str, List[str]] = {}
    for name, fr in model.frames.items():
        for a in fr.hinges or ():
            fs = used.setdefault(a.property, [])
            if name not in fs:
                fs.append(name)
    out = []
    for pn, frames in used.items():
        prop = model.hinge_properties.get(pn)
        left = start_values(prop, model.units) if prop is not None else []
        if left:
            out.append((pn, f"Hinge {pn}: starting values, not from a standard: {'; '.join(left)}", frames))
    return out


def generated_name(frame: str, index: int) -> str:
    return f"{frame}H{index + 1}"


def frame_span(am, frame: str) -> Optional[Tuple[float, float, float]]:
    """(L, end offset I, end offset J) of a frame object in the analysis model (m), or None
    when the frame has no element."""
    eids = am.object_to_frames.get(frame, [])
    if not eids:
        return None
    els = sorted((am.frames[e] for e in eids), key=lambda e: e.rel_start)
    a = np.asarray(am.nodes[els[0].node_i].xyz, float) + np.asarray(els[0].offset_i, float)
    b = np.asarray(am.nodes[els[-1].node_j].xyz, float) + np.asarray(els[-1].offset_j, float)
    L = float(np.linalg.norm(b - a))
    oi, oj = float(els[0].end_offset_i), float(els[-1].end_offset_j)
    if oi + oj >= L:  # (offsets that leave no clear length: as a member without them)
        oi = oj = 0.0
    return L, oi, oj


def relative_clear(asg, Lc: float, length_factor: float) -> Tuple[float, Optional[str]]:
    """(place along the clear length 0..1, problem or None) of an assignment; ``Lc`` the clear
    length (m), ``length_factor`` model length unit -> m."""
    loc = getattr(asg, "location", "relative") or "relative"
    if loc == "relative":
        rd = float(asg.relative_distance)
        bad = None if -1e-9 <= rd <= 1 + 1e-9 else "outside 0 to 1"
        return min(max(rd, 0.0), 1.0), bad
    d = float(getattr(asg, "distance", 0.0)) * length_factor
    if Lc <= 0:
        return (0.0 if loc == "from_i" else 1.0), "no clear length"
    r = d / Lc
    bad = None if -1e-9 <= r <= 1 + 1e-9 else "beyond the clear length"
    r = min(max(r, 0.0), 1.0)
    return (r if loc == "from_i" else 1.0 - r), bad


def _element_at(els, L: float, x: float, oi: float, longest: bool = False):
    """(element, the end of it nearest, ``xi`` along its flexible length or None at that end, the place the hinge acts)
    of the place ``x`` (m from the I joint) of a member with the elements ``els``.  ``longest``: at a joint within the
    member, on the longer of the two pieces - a fiber hinge, whose length has to fit there (23 Dec 2026, Codex P0-04: at
    0.02 L it was put on the short piece and its length cut to that piece's)."""
    tol = 1e-9 * max(L, 1.0)
    has = [e for e in els if e.rel_start * L - tol <= x <= e.rel_end * L + tol] or [els[0] if x <= 0 else els[-1]]
    el = has[0]
    if len(has) > 1 and x <= oi + tol:  # (a joint at the I face: the member's side of it, not the offset's)
        el = has[-1]
    elif longest and len(has) > 1:
        el = max(has, key=lambda e: (e.rel_end - e.rel_start) * L - float(e.rigid_i) - float(e.rigid_j))
    a, b = el.rel_start * L + float(el.rigid_i), el.rel_end * L - float(el.rigid_j)
    if x <= a + tol or b - a <= tol:
        return el, "I", None, a
    if x >= b - tol:
        return el, "J", None, b
    xi = (x - a) / (b - a)
    return el, "I" if xi <= 0.5 else "J", xi, x


def _flexible(model, am, frame: str, el) -> float:
    """The length of a piece of the member between its rigid zones (m), as engine.elements.frame has it."""
    span = frame_span(am, frame)
    L = (el.rel_end - el.rel_start) * span[0]
    return max(L - float(el.rigid_i) - float(el.rigid_j), 0.01 * L)


def targets(model, am, frame: str, hinges=None) -> List[dict]:
    """Every hinge of a frame (or of the list ``hinges`` it would get): {index, name (generated),
    property, location, distance (model units), rd (clear, 0..1), x (m from the I joint), clear
    (m), offsets (m), element, end, xi (0..1 along the element's flexible length; None: at its end), at (m from the I
    joint: where it acts), moved (bool), problem}."""
    fr = model.frames.get(frame)
    if fr is None:
        return []
    hinges = fr.hinges if hinges is None else hinges
    if not hinges:
        return []
    span = frame_span(am, frame)
    if span is None:
        return []
    L, oi, oj = span
    Lc = L - oi - oj
    Lf = model.units.factor("length")
    els = sorted((am.frames[e] for e in am.object_to_frames.get(frame, [])), key=lambda e: e.rel_start)
    out = []
    for k, asg in enumerate(hinges):
        rd, bad = relative_clear(asg, Lc, Lf)
        x = oi + rd * Lc
        el, end, xi, pos = _element_at(els, L, x, oi, bool(getattr(model.hinge_properties.get(asg.property), "is_pmm", False)))
        out.append({"index": k, "name": generated_name(frame, k), "frame": frame, "property": asg.property,
                    "location": getattr(asg, "location", "relative") or "relative",
                    "distance": float(getattr(asg, "distance", 0.0)), "rd": rd, "x": x, "clear": Lc,
                    "length": L, "offsets": (oi, oj), "element": el.id, "end": end, "xi": xi, "at": pos,
                    "moved": abs(pos - x) > 1e-3 * max(L, 1e-12), "problem": bad})
    return out


def _acts_on(prop) -> Tuple[str, ...]:
    """The forces a hinge yields in."""
    d = (prop.dof or "").upper()
    return {"PMM": ("P", "M2", "M3"), "FPM3": ("P", "M3"), "IPMM": ("P", "M2", "M3"), "PARS": ("P", "M2", "M3"),
            "PARC": ("P", "M2", "M3")}.get(d, tuple(d.split("-")))


def _label(dof: str) -> str:
    d = (dof or "").upper()
    return {"PMM": "Fiber P-M2-M3", "FPM3": "Fiber P-M3", "IPMM": "P-M2-M3", "PARS": "Parametric P-M2-M3",
            "PARC": "Parametric P-M2-M3"}.get(d, d)


def conflicts(model, am, frame: str, props, hinges=None) -> List[dict]:
    """(24 Dec 2026, Codex P0-01, P0-02) The hinges of a frame the analysis has no model for, together or where they are:
    [{names: the generated names, message: what, where and what to do, code}].  One rule for Assign, Check Model, the generated
    hinges and the solver: such a run stops - it never leaves a hinge out.  ``props``: the property of each assignment.

    Fibers hold P, M2, M3 (Fiber P-M3: P, M3) where they are; V2, V3, T beside them are hinges in series
    (elements.SeriesHingeFrame), bending too where the member has no fibers."""
    fr = model.frames[frame]
    hinges = fr.hinges if hinges is None else hinges
    ts = [t for t in targets(model, am, frame, hinges) if props[t["index"]] is not None]
    U = model.units

    def one(t):
        return f"{t['name']} ({_label(props[t['index']].dof)}, {location_text(hinges[t['index']], U.length)})"

    out = []

    def say(ts_, why, do, code="HINGE_CONFLICT"):
        out.append({"names": [t["name"] for t in ts_], "message": f"Frame {frame}: {' and '.join(one(t) for t in ts_)}: {why} - {do}",
                    "code": code})
    for t in ts:
        if t["problem"]:
            say([t], t["problem"], f"0 to 1, or a distance within the clear length ({t['clear'] / U.factor('length'):.4g} {U.length})")
    member = model.frame_nonlinear.get(fr.nonlinear) if fr.nonlinear else None
    if member is not None:
        for t in ts:
            if set(_acts_on(props[t["index"]])) & {"P", "M2", "M3"}:
                say([t], "the member yields in P, M2 and M3 by its own fibers", "keep the fiber member or the hinge (V2, V3 and T "
                    "hinges go with both)")
    groups: Dict[int, List[dict]] = {}
    for t in ts:
        groups.setdefault(t["element"], []).append(t)
    for eid, items in groups.items():
        fibers = [t for t in items if props[t["index"]].is_pmm]
        inter = [t for t in items if getattr(props[t["index"]], "is_interacting", False)]
        el = am.frames[eid]
        limited = el.tension_limit is not None or el.compression_limit is not None
        for k, a in enumerate(items):
            pa, da = props[a["index"]], _acts_on(props[a["index"]])
            if limited and ("P" in da or getattr(pa, "pm_interaction", False)):
                say([a], "the frame has a tension / compression limit, and the hinge its own axial force", "keep one of them")
            for b in items[k + 1:]:
                pb, db = props[b["index"]], _acts_on(props[b["index"]])
                both = [d for d in da if d in db]
                here = a["end"] == b["end"] and (a["xi"] is None) == (b["xi"] is None) and \
                    (a["xi"] is None or abs(a["xi"] - b["xi"]) < 1e-9)
                pair = (a in fibers and b in fibers) or (a in inter and b in inter)  # (one kind at both ends: a model of its own)
                if (a in fibers or b in fibers) and (a in inter or b in inter):
                    say([a, b], "a fiber and an interacting hinge on one piece of the member", "the same kind at both")
                elif here and both or (a["end"] == b["end"] and a in fibers and b in fibers):
                    say([a, b], f"both yield in {', '.join(both)} at one place", "keep one")
                elif not pair and ("P" in both or "T" in both):
                    n = "axial force P" if "P" in both else "torsion T"
                    say([a, b], f"both yield in the {n}, one force along the member", f"keep {n[-1]} in one of them")
        if fibers:
            # (24 Dec 2026, Codex C5: longer than the piece they are on - before, told by the solver alone.  Up to the whole of
            # it: the weights of the hinges' sections and of the elastic part between add up to the piece's length)
            from .builder import NonlinearBuilder
            f, piece = U.factor("length"), _flexible(model, am, frame, el)
            lp = []
            for t in fibers:
                try:
                    lp.append(NonlinearBuilder(model, am, None).fiber_length(props[t["index"]], fr, piece)[0])
                except ModelError:  # (a rule that cannot be applied says so itself)
                    lp.append(0.0)
            if sum(lp) > piece * (1.0 + 1e-9):
                each = f" ({' + '.join(f'{x / f:.6g}' for x in lp)})" if len(lp) > 1 else ""
                say(fibers, f"its fiber hinges are {sum(lp) / f:.6g} {U.length} long{each} and the piece they are on {piece / f:.6g} "
                    f"{U.length}", "shorter hinges" + (", or fewer joints on the member" if len(am.object_to_frames.get(frame, [])) > 1
                                                       else ""), "HINGE_LENGTH")
            for t in items:
                if getattr(props[t["index"]], "pm_interaction", False):
                    say([t], "its moment follows the axial force, which the fibers beside it have too", "a fiber hinge there too, or "
                        "no P-M interaction")
    return out


def result_names(model, am) -> Dict[Tuple[int, str, str], List[dict]]:
    """{(element, end, property): [target, ...]} of every frame, in the frames' order - to put
    the generated name and the place on each hinge result."""
    out: Dict[Tuple[int, str, str], List[dict]] = {}
    for name, fr in model.frames.items():
        if not fr.hinges:
            continue
        for t in targets(model, am, name):
            out.setdefault((t["element"], t["end"], t["property"]), []).append(t)
    return out


def location_text(asg_or_target, length_unit: str = "", factor: float = 1.0) -> str:
    """How a hinge's place was given, in words: "Start (I)", "End (J)", "0.25 clear L",
    "0.5 ft from I", "0.5 ft from J".  ``factor``: model length -> the unit shown."""
    loc = getattr(asg_or_target, "location", None) or (asg_or_target.get("location") if isinstance(
        asg_or_target, dict) else None) or "relative"
    if loc == "relative":
        rd = getattr(asg_or_target, "relative_distance", None)
        if rd is None:
            rd = asg_or_target.get("rd", 0.0)
        if rd <= 1e-9:
            return "Start (I)"
        if rd >= 1 - 1e-9:
            return "End (J)"
        return f"{rd:.3g} clear L"
    d = getattr(asg_or_target, "distance", None)
    if d is None:
        d = asg_or_target.get("distance", 0.0)
    return f"{d * factor:.4g} {length_unit} from {'I' if loc == 'from_i' else 'J'}".replace("  ", " ")


def _describe(prop, ch) -> List[Tuple[str, str, float, str]]:
    """(22 Dec 2026, Codex P1-5) What an interacting hinge is built with: [(name, quantity, SI value or text, where
    it comes from)]; quantity "" - a plain number or text."""
    if not hasattr(ch, "par"):
        s = ch.surface
        src = "User" if s.name == "User" else ("the member" if prop.yield_from_member or "ACI" in s.name else "typed")
        out = [("Surface", "", s.name, ""), ("Reference P", "force", s.ref[0], src),
               ("Reference M2", "moment", s.ref[1], src), ("Reference M3", "moment", s.ref[2], src)]
        if getattr(ch, "brittle", None):
            b, a = ch.brittle, ch.brittle["acceptance"] or ()
            out += [("Force controlled", "", "loses all its force" if b["lose"] else "elastic", ""),
                    ("Capacity factor", "", float(prop.max_force_ratio), "typed")]
            out += [(f"{n}, demand / capacity", "", x, "typed") for n, x in zip(("IO", "LS", "CP"), a)]
        if getattr(ch, "own", None):  # (22 Dec 2026) each member's own rotations
            out.append(("Gravity P (compression +)", "force", ch.gravity_P, "QD + 0.25 QL + QS (ASCE 41-17 Eq. 7-3)"))
            for ax, v in ch.own.items():
                n = f", bending {ax[1]}"
                out += [("C" + n, "angle", v.C, v.text), ("E" + n, "angle", v.E, v.text), ("D / B" + n, "", v.c, v.text),
                        ("IO" + n, "angle", v.io, v.text), ("LS" + n, "angle", v.ls, v.text),
                        ("CP" + n, "angle", v.cp, v.text)]
        return out
    p, steel = ch.par, ch.kind == "steel"
    left = " ".join(start_values_of(ch, prop))
    own = bool(prop.yield_from_member)
    pcr = steel and own and getattr(prop, "compression_yield", "") == "buckling"
    fs = {"Pt": "A Fye", "Pc": "A Fye", "M2": "Z22 Fye", "M3": "Z33 Fye"} if steel else \
        {"Pt": "As fy", "Pc": "0.85 f'c (Ag - As) + fy As", "M2": "Mn2 at PB", "M3": "Mn3 at PB"}
    if pcr:
        fs["Pc"] = f"Pcr, AISC E3, K = {getattr(prop, 'buckling_k', 1.0):g}"
    ds = {"Pt": "Pt L / (E A)", "Pc": "Pc L / (E A)", "M2": "M2 L / (6 E I22)", "M3": "M3 L / (6 E I33)"}
    if not steel:  # (ASCE 41-17 Table 10-5)
        ds = {"Pt": "Pt L / (Es As)", "Pc": "Pc L / (Ec Ag)", "M2": "M2 L / (6 EI22), ASCE 41-17 T10-5",
              "M3": "M3 L / (6 EI33), ASCE 41-17 T10-5"}
    lab = {"Pt": "Tension, Pt", "Pc": "Compression, Pc", "M2": "Bending 2, M2", "M3": "Bending 3, M3"}
    out = [(f"{lab[k]} SF", "force" if k[0] == "P" else "moment", ch.sf[k], fs[k] if own else "typed") for k in lab]
    if not steel:
        out += [("Balanced point, PB", "force", p["pb"] * ch.sf["Pc"], "the section" if own else "typed"),
                ("PB / Pc", "", p["pb"], "the section" if own else "typed")]
    for k in lab:
        src = ds[k] if prop.use_yield_deformation else ("typed" + (" x hinge length" if ch.length and k[0] == "M" else ""))
        if not prop.use_yield_deformation and ("1 mm" if k[0] == "P" else "1 rad") in left:
            src = "starting value"
        out.append((f"{lab[k]} deformation SF", "length" if k[0] == "P" else "angle", ch.dsf[k], src))
    if ch.length:
        out.append(("Hinge length", "length", ch.length, "typed"))
    for k, n in (("aT2", "Alpha T2"), ("aC2", "Alpha C2"), ("aT3", "Alpha T3"), ("aC3", "Alpha C3"), ("beta", "Beta"),
                 ("gamma", "Gamma")):
        out.append((n, "", p[k], "typed"))
    words = {"epp": "Elastic perfectly plastic", "trilinear": "Trilinear", "none": "None",
             "independent": "Independent of P", "dependent": "Dependent on P"}
    # (22 Dec 2026) rotations from a table or the member's own section, at the gravity axial force
    how = p.get("limits") if getattr(ch, "limits_from", None) else "typed"
    given = {"table": "AISC 342-22" if steel else "ASCE 41-17", "section": "section analysis"}.get(how, "")
    if given:
        out += [("Gravity P (compression +)", "force", ch.gravity_P, ch.limits_from["P"]),
                ("Rotations, bending 2", "", given, ch.limits_from["M2"]),
                ("Rotations, bending 3", "", given, ch.limits_from["M3"])]
    out += [("Curve", "", words.get(p["curve"], p["curve"]), ""), ("Strength loss", "", words.get(p["loss"], p["loss"]), "")]
    dsrc = "starting value" if "deformations" in left else "typed"
    if p["curve"] == "trilinear":
        out += [("U / B", "", p["u"], given or "typed")] + [(f"U {n} / SF", "", p[k], given if given and k[1] in "23" else dsrc)
                                                            for k, n in (
            ("uT", "tension"), ("uC", "compression"), ("u2", "bending 2"), ("u3", "bending 3"))]
    if p["loss"] != "none":
        db = "starting value" if "D / B" in left else "typed"
        out += [("C bending 2 / SF", "", p["c2"], given or dsrc), ("C bending 3 / SF", "", p["c3"], given or dsrc),
                ("D / C", "", p["dc"], given or dsrc), ("D / B axial", "", p["dB_axial"], given or db),
                ("D / B bending", "", p["dB_bend"], given or db)]
        if p["loss"] == "dependent":
            out += [("P upper / Pc", "", p["PU"], "typed"), ("P lower / Pc", "", p["PL"], "typed")]
    if given:
        out.append(("E, axial", "", "see From", ch.limits_from["E"]))
    out += [(f"E {n} / SF", "", p[k], given or dsrc) for k, n in (("eT", "tension"), ("eC", "compression"), ("e2", "bending 2"),
                                                        ("e3", "bending 3"))]
    dep = p.get("cap") == "dependent" and bool(p.get("cap_dep"))
    out.append(("Capacities", "", ("Dependent on P" + ("" if steel else " and V")) if dep else "Independent", ""))
    lv = ("IO", "LS", "CP")
    if dep:
        out += [("PU (compression +)", "force", p["PUf"], "typed"), ("PL (compression +)", "force", p["PLf"], "typed")]
        heads = ["PU", "PL"]
        if not steel:
            out += [("VU", "force", p["VUf"], "typed"), ("VL", "force", p["VLf"], "typed")]
            heads = ["PU, VU", "PU, VL", "PL, VU", "PL, VL"]
        cols = list(zip(heads, p["cap_dep"]))
        src = "typed"
    else:
        cols = [("", (p["io"], p["ls"], p["cp"]))]
        src = given or ("starting value" if "IO" in left else "typed")
    for h, c in cols:
        for n, x in zip(lv, c):
            out.append((f"{n}{' at ' + h if h else ''} / SF", "", x, src))
            out.append((f"{n}{' at ' + h if h else ''}, bending 3", "angle", x * ch.dsf["M3"], src + " x SF"))
    out.append(("Axis 2 / axis 3 capacity", "", p["ratio2"], given or "typed"))
    return out


def start_values_of(ch, prop) -> List[str]:
    from .pmm_hinge import placeholders
    dsf = None if prop.use_yield_deformation or ch.length else ch.dsf
    return placeholders(ch.par, dsf)


def _fiber_row(row: dict, b, prop, fe, fr, t) -> None:
    """(23 Dec 2026, Codex's retest) What the solver takes for a fiber hinge: ``param`` [(name, quantity, SI value, from)], ``laws``
    [(material, strains, stresses)] as its own material classes give them, ``fibers`` [(coordinate 2, coordinate 3, area, material)]."""
    e = b._pmm_element(fe, [(prop, t["end"])], fr)
    info, at = e.fiber_hinges[0], 0 if t["end"] == "I" else e.secs.n - 1
    s = next(blk.template for blk, idx in e.secs.blocks if at in idx)
    n, A = sum(len(y) for _m, y, _z, _A in s.groups), s.area
    out = [("Place, from Start", "length", t["x"], "as solved"), ("Hinge length", "length", info["lp"], info["lp_note"] or "typed"),
           ("Fibers", "", float(n), ""), ("Area of the fibers", "area", A, ""), ("Area of the member", "area", float(fe.el.A), "")]
    laws, fibers, done = [], [], set()
    for m, y, z, a in s.groups:
        name = getattr(m, "label", "") or m.type_name
        fibers += [(float(p), float(q), float(r), name) for p, q, r in zip(y, z, a)]
        if name in done:
            continue
        done.add(name)
        one = m.clone(1)
        top = 0.02 if m.type_name.lower().startswith("concrete") else 0.05
        eps, sig = [], []
        for sign in (-1.0, 1.0):
            one.reset()
            x = np.linspace(0.0, sign * top, 1601)
            f = [0.0]
            for v in x[1:]:
                f.append(one.response(float(v))[0])
                one.commit()
            eps, sig = (list(x[::-1]) + eps, f[::-1] + sig) if sign < 0 else (eps + list(x[1:]), sig + f[1:])
        eps, sig = np.array(eps), np.array(sig)
        laws.append((name, eps, sig))
        src = getattr(m, "curve", "") or m.type_name
        out.append((f"{name}: curve", "", m.type_name, src))
        out.append((f"{name}: largest compression", "stress", -float(sig.min()), "of the curve"))
        ft = float(sig.max())
        if m.type_name.lower().startswith("concrete") and ft <= 1e-9 * max(-float(sig.min()), 1.0):
            out.append((f"{name}: tension", "", "none", "of the curve"))
        else:
            out.append((f"{name}: largest tension", "stress", ft, "of the curve"))
    row.update(param=out, laws=laws, fibers=fibers)


class Change(tuple):
    """(what, given, used, why) in words, and ``q`` the quantity ("" a plain number), ``a`` and ``b`` the two values (SI; None:
    none given)."""

    def __new__(cls, what, given, used, why, q="", a=None, b=None):
        self = super().__new__(cls, (what, given, used, why))
        self.q, self.a, self.b = q, a, b
        return self


def changes(model, t: dict, prop, used) -> List[Change]:
    """(24 Dec 2026, Codex P0-02) Where the analysis takes another value than the one given for a hinge: [(what, given, used,
    why)].  ``t``: its target, ``prop``: the property as defined, ``used``: as the frame has it (hinge_limits.assigned)."""
    U, fr, out = model.units, model.frames[t["frame"]], []
    Lf = U.factor("length")
    if t["moved"]:
        out.append(Change("Place from I", f"{t['x'] / Lf:.4g} {U.length}", f"{t['at'] / Lf:.4g} {U.length}",
                          "in the rigid part of an end offset", "length", t["x"], t["at"]))
    own = prop.dof.upper() in ("PARS", "PARC")
    given = getattr(fr.hinges[t["index"]], "inputs", None) or {}
    old, new = (dict((p.par if own else p.table) or {}) for p in (prop, used))
    if old.get("ends") == "auto":
        lc = (prop.lc_ratio, used.lc_ratio) if own else tuple(float(x.get("lv_ratio", 0.5) or 0.5) for x in (old, new))
        lb = tuple(float(x.get("lb" if own else "lb_ratio", 1.0) or 1.0) for x in (old, new))
        for what, key, (a, b) in (("LC / L", "LC", lc), ("Lb / L", "Lb", lb)):
            if abs(a - b) > 1e-9 and key not in given:
                out.append(Change(what, f"{a:g}", f"{b:g}", "the member has a free end" + (": Cb 1" if key == "Lb" else ""), "", a, b))
    r = getattr(fr, "hinge_negative_stiffness", None)
    if r and float(r) > 0.5 and not prop.is_pmm:
        out.append(Change("Limiting negative stiffness", f"{float(r):g}", "0.5", "over the member's own stiffness", "", float(r), 0.5))
    if not (prop.is_pmm or prop.table or prop.is_interacting or prop.auto or prop.yield_from_member) and prop.behavior != "brittle" \
            and not prop.force_sf:
        q = "force" if prop.dof.upper() in ("P", "V2", "V3") else "moment"
        out.append(Change("Force SF", "none", "1 model unit", "no scale factor given", q, None, U.factor(q)))
    return out


def case_changes(model) -> List[Tuple[str, str, str, str]]:
    """[(case, given, used, why)] of the time histories that take hinges or geometry otherwise than asked."""
    out = []
    if not any(f.hinges for f in model.frames.values()):
        return out
    for c in model.load_cases.values():
        if type(c).__name__ != "TimeHistoryCase" or "fna" not in str(c.method).lower() or not c.nonlinear:
            continue
        g = str(c.geometric_nonlinearity).lower().replace(" ", "").replace("-", "")
        if not model.options.hinges_in_fna:
            out.append((c.name, "Frame hinges", "linear", "Analyze > Analysis Model for Nonlinear Hinges"))
        elif g.startswith(("large", "corot", "pdeltalarge")):
            out.append((c.name, "Large displacements", "P-Delta", "a fast nonlinear analysis has no large displacements"))
    return out


def generated(model, am, asm) -> List[dict]:
    """The hinges the analysis builds, one per frame and assignment (ETABS's generated hinge
    properties): the place (targets) and what it is built with - ``used`` {points, points_neg:
    [(plastic deformation, force)] SI, acceptance(_neg) SI, force_sf / def_sf ...} - or
    ``error``; a fiber P-M2-M3 hinge: ``note`` (its curve comes from its fibers)."""
    from ...design.hinge_limits import assigned
    from .builder import NonlinearBuilder
    b = NonlinearBuilder(model, am, asm)
    out: List[dict] = []
    for name, fr in model.frames.items():
        if not fr.hinges:
            continue
        clash: Dict[str, str] = {}
        for c in conflicts(model, am, name, [model.hinge_properties.get(a.property) for a in fr.hinges]):
            for n in c["names"]:
                clash.setdefault(n, c["message"])
        for t in targets(model, am, name):
            bad = None
            try:
                prop = assigned(model, fr.hinges[t["index"]], am, name)
            except ValueError as exc:
                prop, bad = assigned(model, fr.hinges[t["index"]]), str(exc)
            row = dict(t, dof=getattr(prop, "dof", "?"), used=None, error=None, note="")
            row["conflict"] = clash.get(t["name"])
            row["changed"] = [] if prop is None or bad else changes(model, t, model.hinge_properties[prop.name], prop)
            if bad:
                row["error"] = bad
            elif prop is None:
                row["error"] = "the hinge property is not defined"
            elif row["conflict"]:
                row["error"] = row["conflict"]
            elif prop.is_pmm:
                row["note"] = "fiber P-M2-M3: its curve comes from the fibers"
                try:
                    _fiber_row(row, b, prop, asm.frames[t["element"]], fr, t)
                except Exception as exc:  # (the analysis would stop with this message)
                    row["error"] = str(exc)
            elif getattr(prop, "is_interacting", False):
                try:
                    ch = b.coupled_hinge(prop, asm.frames[t["element"]], t["end"], fr)
                    row["param"] = _describe(prop, ch) + [("Place, from Start", "length", t["x"], "as solved")] + [
                        (f"Elastic stiffness, {c}, per " + ("length" if c == "P" else "rad"), "force_per_length" if c == "P" else "moment",
                         float(k), "of the hinge") for c, k in zip(ch.dims, np.ravel(getattr(ch, "kh", ())))]
                    row["brittle"] = getattr(ch, "brittle", None)
                    if getattr(ch, "own", None):
                        row["own"] = {ax: (v.C, v.io, v.ls, v.cp) for ax, v in ch.own.items()}
                        row["own_P"] = ch.gravity_P
                    if not hasattr(ch, "par") and not row["brittle"]:
                        row["curves"] = [dict(c) for c in ch.curves]
                        if ch.shapes:  # (Use Yield Rotation)
                            row["shapes"], row["yield_rot"] = [dict(c) for c in ch.shapes], ch.yield_rot
                    if hasattr(ch, "par"):
                        row["hinge"] = {"kind": ch.kind, "par": dict(ch.par), "sf": dict(ch.sf), "dsf": dict(ch.dsf)}
                    if hasattr(ch, "par"):
                        row["note"] = (f"parametric {ch.kind}: Pt {ch.sf['Pt']:.6g}, Pc {ch.sf['Pc']:.6g} N, M2 "
                                       f"{ch.sf['M2']:.6g}, M3 {ch.sf['M3']:.6g} N m"
                                       + (f", PB {ch.par['pb']:.4g} Pc" if ch.kind == "concrete" else "")
                                       + (f" (Pc: Pcr, K {getattr(prop, 'buckling_k', 1.0):g})"
                                          if ch.kind == "steel" and getattr(prop, "compression_yield", "")
                                          == "buckling" and prop.yield_from_member else ""))
                    else:
                        row["note"] = (f"interacting: surface {ch.surface.name}, ref P {ch.surface.ref[0]:.6g} N, "
                                       f"M2 {ch.surface.ref[1]:.6g}, M3 {ch.surface.ref[2]:.6g} N m")
                except Exception as exc:  # (the analysis would stop with this message)
                    row["error"] = str(exc)
            else:
                try:
                    row["used"] = b.hinge(prop, asm.frames[t["element"]], t["end"], fr, t["xi"]).used
                except Exception as exc:  # (the analysis would stop with this message)
                    row["error"] = str(exc)
                if row["used"]:
                    try:
                        row["basis"] = basis(model, am, prop, name, "J" if t["rd"] > 0.5 else "I", row["used"])
                    except Exception as exc:  # noqa: BLE001 (a list of words: never what stops a run)
                        row["basis"] = [("Values by", "", "?", None, str(exc))]
            out.append(row)
    return out


# what goes into a member's row, as the lists say it: key of Limits.used -> (words, quantity, how the program has it)
_ROW = {"V": ("Shear V", "force", "gravity V + (Mn+ + Mn-) / clear span"), "rho": ("(rho - rho') / rho bal", "", "the bars at that end"),
        "stirrups": ("Stirrups conforming", "", "s and Vs at that end"), "beam_condition": ("Condition, Table 10-7", "", "V against Vn"),
        "NUD": ("P with lateral (compression +)", "force", "as gravity P"), "ratio": ("VyE / VCol0E", "", "the section and its ties"),
        "rho_t": ("Ties, Av / (bw s)", "", "the ties at the ends"), "s_d": ("Ties, s / d", "", "the ties at the ends"),
        "K": ("K", "", "the property"), "Lb": ("Unbraced length Lb", "length", "the property"), "PPye": ("P / Pye", "", "gravity P")}
_SET = {"hard": ("C / B", "", 0), "C": ("C, plastic", "angle", 1), "c": ("D / B", "", 2), "E": ("E, plastic", "angle", 3), "io": ("IO, plastic", "angle", 4),
        "ls": ("LS, plastic", "angle", 5), "cp": ("CP, plastic", "angle", 6)}


def basis(model, am, prop, frame: str, end: str, used: dict) -> List[tuple]:
    """(25 Dec 2026, Codex 5.1, 5.3) What a curve hinge's values rest on: [(words, quantity, + value, - value or None, where from)],
    SI: the standard and its row, the gravity forces, what went into the row, and each value set by hand beside the
    standard's."""
    from ...design import hinge_limits as HL
    from ...design import hinges_dpt1303 as HD
    t = prop.table or {}
    std, x = str(t.get("standard", "")), t.get("inputs") or {}
    if prop.behavior == "brittle":
        return []
    if not std:
        return [("Values", "", "User Defined", None, str((prop.source_info or {}).get("defaults") or prop.generated or "the property"))]
    out = []
    if std == HD.SOURCE:
        vals, row = HD.table_values(t)
        out.append(("Values by", "", HD.SOURCE, None, row))
        a, b = HD.table_points(vals), [tuple(q) for q in prop.points or ()]
        now = {"hard": b[1][1], "C": b[1][0], "c": b[2][1], "E": b[3][0]} if len(b) == 4 else {}
        now.update(zip(("io", "ls", "cp"), prop.acceptance or ()))
        was = dict(zip(("hard", "C", "c", "E", "io", "ls", "cp"), (1.0, a[1][0], a[2][1], a[3][0], *vals[3:6])))
        return out + [(f"{_SET[k][0]}, User Defined", _SET[k][1], now[k], None, f"in place of {was[k]:.6g}") for k in was
                      if k in now and abs(now[k] - was[k]) > 1e-9]
    steel = HL.is_steel(model, frame)
    section = std == HD.MEMBER_SECTION
    words = "Section analysis" if section else std if std.startswith("EN") else "AISC 342-22" if steel else "ASCE 41-17"
    a, b = (x.split("; set in the property")[0] for x in used.get("limits_from") or ("Annex A", "Annex A"))
    out.append(("Values by", "", words, None, a if a == b else f"+: {a}; -: {b}"))
    beam = model.frames[frame].type == "Beam" and not steel
    row = used.get("inputs") or ({}, {})
    if std.startswith("EN") and t.get("member") == "column":
        out.append(("P / (Ag f'c)", "", float(t.get("p_ratio", 0.0)), None, "the property"))
    if "gravity_P" in used and not beam:
        src = used.get("P_from") or ""
        out.append(("Gravity P (compression +)", "force", used["gravity_P"], None, "User Defined" if src == "as given" else src))
    if beam and "Vg" in row[0]:
        loads = (getattr(am, "_gravity_QG", None) or ((),))[0]
        out.append(("Gravity V", "force", row[0]["Vg"], None, "QD + 0.25 QL + QS (ASCE 41-17 Eq. 7-3)" if loads else "no dead or live load pattern"))
    for k, (w, q, how) in _ROW.items():
        v = row[0].get(k)
        if v is None:
            continue
        v, n = v if isinstance(v, tuple) else (v, None)
        out.append((w, q, v, n, "User Defined" if k in x else how))
    s = t.get("set") or {}
    if s:
        p, n = HL.set_side(s), HL.set_side(s, "neg")
        try:
            plain = {k: v for k, v in t.items() if k != "set"}
            if std.startswith("EN"):
                from ...design import hinges_en1998_3 as EN
                own = [v for _my, v in HL.en_limits(EN.member_hinge(model, frame, end, prop.dof.upper(), plain), None)]
            else:
                own = [v for _my, v in HL.member_hinge(model, am, frame, end, prop.dof.upper(), plain, prop.yield_factor)[:2]]
        except ValueError:
            own = None
        for k, (w, q, _i) in _SET.items():
            if k in p or k in n:
                was = "" if own is None else " / ".join(dict.fromkeys(
                    f"{float(getattr(v, k) or 0.0) + (k == 'hard'):.6g}" for v in own))
                out.append((f"{w}, User Defined", q, p.get(k), n.get(k) if n.get(k) != p.get(k) else None,
                            f"in place of {was}" if was else "the standard has none for this member"))
        for k, w in (("my", "Factor on My"), ("rot", "Factor on rotations")):
            if float(p.get(k, 1.0) or 1.0) != 1.0 or float(n.get(k, 1.0) or 1.0) != 1.0:
                out.append((w, "", float(p.get(k, 1.0) or 1.0), float(n.get(k, 1.0) or 1.0) if n.get(k) != p.get(k) else None, "User Defined"))
    return out


def member_surface(model, prop, frame: str):
    """(23 Dec 2026) The interaction surface (pmm_hinge.Surface) the analysis builds for ``prop`` on ``frame``."""
    import copy
    import dataclasses
    from ...mesh.mesher import build_analysis_model
    from ...model.nonlinear import FrameHingeAssignment
    from ..solvers import Engine
    from .builder import NonlinearBuilder
    if not frame:
        raise ValueError("Draw a member to see its surface")
    m = copy.copy(model)
    q = dataclasses.replace(prop, table={}, pm_curves=[], points=[(0.0, 1.0), (0.01, 1.0)], curve_kind="",
                            use_yield_deformation=False, par={k: v for k, v in (prop.par or {}).items() if k.startswith("surf_")})
    m.hinge_properties = dict(model.hinge_properties, **{q.name: q})
    m.frames = dict(model.frames)
    m.frames[frame] = fr = dataclasses.replace(model.frames[frame], hinges=[FrameHingeAssignment(q.name, 0.0)])
    am = build_analysis_model(m)
    asm = Engine(m, am).asm
    t = targets(m, am, frame)[0]
    return NonlinearBuilder(m, am, asm).coupled_hinge(q, asm.frames[t["element"]], t["end"], fr).surface


def surface_sections(model, prop, frame: str, surface=None) -> dict:
    """(22 Dec 2026) Sections of the interaction surface the analysis builds for ``prop`` on ``frame``: {"P-M3" / "P-M2":
    [(M, P)], "M2-M3" (P = 0): [(M2, M3)]} (SI, P tension +), a closed curve each."""
    import math
    from . import pmm_hinge as PH
    s = surface if surface is not None else member_surface(model, prop, frame)
    out = {}
    for what, a, b in (("P-M3", "M3", "P"), ("P-M2", "M2", "P"), ("M2-M3", "M2", "M3")):
        if a not in s.dims or b not in s.dims:
            continue
        ia, ib = s.dims.index(a), s.dims.index(b)
        ra, rb = float(s.ref[PH.COMP.index(a)]), float(s.ref[PH.COMP.index(b)])
        pts = []
        for k in range(181):
            d = np.zeros(len(s.dims))
            d[ia], d[ib] = math.cos(math.pi * k / 90.0), math.sin(math.pi * k / 90.0)
            r = s.radius(d)
            pts.append((r * d[ia] * ra, r * d[ib] * rb))
        out[what] = pts
    return out


def conflict_issues(model) -> List[Tuple[str, str, str]]:
    """[(frame, message, code)] for Check Model, before the run: ``conflicts`` of every frame with more than one hinge, a hinge on a
    fiber member or on one with limits, or one placed outside."""
    rows = [n for n, f in model.frames.items() if f.hinges]
    if not rows:
        return []
    from ...mesh.mesher import build_analysis_model
    try:
        am = build_analysis_model(model)
    except Exception:  # noqa: BLE001 (a model that cannot be built: its own messages say why)
        return []
    out = []
    for n in rows:
        for c in conflicts(model, am, n, [model.hinge_properties.get(a.property) for a in model.frames[n].hinges]):
            out.append((n, c["message"], c["code"]))
    return out


def material_issues(model) -> List[Tuple[str, str, str]]:
    """Hinges on members of the other material (design.hinge_limits.material_issues)."""
    from ...design.hinge_limits import material_issues as issues
    return issues(model)


def member_value_issues(model) -> List[Tuple[str, str]]:
    """[(frame, message)] (22 Dec 2026, owner: said before the run) the hinges that take each member's own values
    (design.hinge_limits) and cannot have them - the reason the analysis would stop with."""
    from ...design.hinge_limits import own_hinge
    if not any(own_hinge(model.hinge_properties.get(a.property)) for f in model.frames.values() for a in f.hinges or ()):
        return []
    from ...mesh.mesher import build_analysis_model
    from ..solvers import Engine
    try:
        am = build_analysis_model(model)
        rows = generated(model, am, Engine(model, am).asm)
    except Exception:  # noqa: BLE001 (a model that cannot be built: its own messages say why)
        return []
    out = []
    for r in rows:
        if r.get("error") and own_hinge(model.hinge_properties.get(r["property"])):
            if (r["frame"], r["error"]) not in out:
                out.append((r["frame"], r["error"]))
    return out


def left_elastic(model) -> List[str]:
    """(22 Dec 2026, owner: safe without knowing) the beams, columns and braces with no hinge in a model that is pushed
    with hinges on others that take each member's own values: they stay elastic whatever force they get."""
    from ...design.hinge_limits import own_hinge
    from ...model.nonlinear import NonlinearStaticCase
    if not any(isinstance(c, NonlinearStaticCase) and c.control == "Displacement" for c in model.load_cases.values()):
        return []
    if not any(own_hinge(model.hinge_properties.get(a.property)) for f in model.frames.values() for a in f.hinges or ()):
        return []
    return [n for n, f in model.frames.items() if f.type in ("Beam", "Column", "Brace") and not f.hinges]


def compare(model, am, asm) -> List[dict]:
    """(22 Dec 2026, owner: worked out besides the tables) Every bending hinge's plastic rotations (rad) three ways: as
    the analysis uses them, by a standard's table and by the moment - curvature analysis of the member's own section
    (design.hinge_limits), both at the member's gravity axial force.  Rows {name, frame, end, dof, side ("+-" / "+" /
    "-"), P (N, compression +), used / table / section: (C, IO, LS, CP) or None, table_why, section_why}."""
    import math
    from ...design import hinge_limits as HL
    from ...design.hinges_dpt1303 import MEMBER_STANDARDS
    from .builder import NonlinearBuilder
    b = NonlinearBuilder(model, am, asm)
    U = model.units
    out, done = [], {}
    for row in generated(model, am, asm):
        if row["error"] and any(str(v).startswith(HL.CASE) for v in HL.given_inputs(
                model, model.frames[row["frame"]].hinges[row["index"]]).values()):
            continue
        prop = HL.assigned(model, model.frames[row["frame"]].hinges[row["index"]], am, row["frame"])
        dof = str(row["dof"]).upper()
        axes = [dof] if dof in ("M2", "M3") else [x for x in ("M2", "M3") if x in dof] or \
            (["M2", "M3"] if dof in ("PARS", "PARC", "PMM", "IPMM") else [])
        if prop is None or not axes:
            continue
        f = row["frame"]
        fr = model.frames[f]
        lc = float(getattr(prop, "lc_ratio", 0.5) or 0.5)
        factor = float(getattr(prop, "yield_factor", 1.0) or 1.0)
        pi, pj = model.points[fr.point_i], model.points[fr.point_j]
        L = math.dist((pi.x, pi.y, pi.z), (pj.x, pj.y, pj.z)) * U.factor("length")
        P, why = None, ""
        par = prop.par or {}
        if par.get("pg") == "typed":
            P = float(par.get("stiff_P", 0.0) or 0.0) * U.factor("force")
        else:
            try:
                P = b.gravity_P(prop, fr)[0]
            except Exception as exc:  # noqa: BLE001 (said in the row)
                why = str(exc)
        tb = getattr(prop, "table", None) or {}
        x = {}  # (what the engineer gave for its table row)
        K = float(getattr(prop, "buckling_k", 1.0) or 1.0)
        if tb.get("standard") in MEMBER_STANDARDS:
            lc = float(tb.get("lv_ratio", 0.5) or 0.5)
            x = tb.get("inputs") or {}
            K = float(x.get("K", K) or K)
            if "P" in x and (HL.is_steel(model, f) or fr.type != "Beam"):
                P = float(x["P"]) * U.factor("force")
        lb = float((par.get("lb") if dof in ("PARS", "PARC") else tb.get("lb_ratio")) or 0.0)
        Cb = HL.cb_linear(lc, lb)
        for ax in axes:
            end = "J" if row.get("rd", 0.0) > 0.5 else "I"
            key = (f, end, ax, P, lc, factor, lb, K, str(sorted(x.items())))
            if key not in done:
                got = {}
                for how in ("table", "section"):
                    if P is None:
                        got[how] = (None, why)
                        continue
                    try:
                        fye = HL.expected_yield(model, f, factor) if HL.is_steel(model, f) else 0.0
                        got[how] = (HL.by_table(model, f, ax, P, L, fye, K, lb * L, Cb, x, am, end)
                                    if how == "table" else HL.by_section(model, f, ax, P, lc * L, fye), "")
                    except ValueError as exc:
                        got[how] = (None, str(exc))
                done[key] = got
            got = done[key]
            used = _used_rotations(row, ax)
            both = [used] + [got[h][0] and tuple((v.C, v.io, v.ls, v.cp) for v in got[h][0]) for h in ("table", "section")]
            one = all(v is None or v[0] == v[1] for v in both)
            for k, side in enumerate(("+-",) if one else ("+", "-")):
                u, t, s = (v and v[k] for v in both)
                out.append({"name": row["name"], "frame": f, "end": row["end"], "dof": ax, "side": side, "P": P,
                            "used": u, "table": t, "section": s,
                            "table_why": got["table"][0][k].text if t else got["table"][1],
                            "section_why": got["section"][0][k].text if s else got["section"][1]})
    return out


def _used_rotations(row, ax):
    """((C, IO, LS, CP) positive, negative) plastic rotations of a generated hinge about ``ax``; None without them."""
    if row.get("own") and ax in row["own"]:
        return row["own"][ax], row["own"][ax]
    h = row.get("hinge")
    if h:
        p, sf = h["par"], h["dsf"]
        if p.get("cap") == "dependent":
            return None
        k = sf["M3"] if ax == "M3" else p["ratio2"] * sf["M2"]
        c = (p["c" + ax[1]] if p["loss"] != "none" else p["e" + ax[1]]) * sf[ax]
        v = (c, p["io"] * k, p["ls"] * k, p["cp"] * k)
        return v, v
    u = row.get("used")
    if not u or not u.get("acceptance") or u.get("brittle"):
        return None

    def side(pts, acc):
        top = max(abs(q[1]) for q in pts)
        c = max(abs(q[0]) for q in pts if abs(q[1]) >= 0.999 * top)
        return (c,) + tuple(abs(x) for x in acc)
    a = side(u["points"], u["acceptance"])
    return a, side(u["points_neg"] or u["points"], u["acceptance_neg"] or u["acceptance"])
