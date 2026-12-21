"""Where the hinges of a frame go (22 Dec 2026).

One rule for the analysis (the builder), the results (each hinge's generated name and place)
and the windows (Assign's check of the places, the generated hinges):

* a hinge is given relative to the CLEAR length - between the end offsets, 0 the face at I,
  1 the face at J - or at a distance from the I- or J-end offset face (Codex's ETABS 21.1
  check, 22 Dec 2026: ETABS keeps what was typed and the place it gives);
* the analysis puts it at the nearest element end of the frame (as before); a place more than
  2 % of the clear length from that end is warned of;
* each hinge of a frame is named frame + "H" + its number in the frame's list (ETABS's
  generated names, B10H1, B10H2).

Units: the analysis model is in SI; distances returned are SI unless said otherwise."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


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


def targets(model, am, frame: str, hinges=None) -> List[dict]:
    """Every hinge of a frame (or of the list ``hinges`` it would get): {index, name (generated),
    property, location, distance (model units), rd (clear, 0..1), x (m from the I joint), clear
    (m), offsets (m), element, end, at (m from the I joint: the element end used), moved (bool),
    problem}."""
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
        # at an end face (or inside the offset): the member's end element, as before 22 Dec 2026
        t = 0.0 if x <= oi + 1e-9 else 1.0 if x >= L - oj - 1e-9 else (x / L if L > 0 else 0.0)
        target = None
        for el in els:
            if el.rel_start - 1e-9 <= t <= el.rel_end + 1e-9:
                end = "I" if (t - el.rel_start) <= (el.rel_end - t) else "J"
                target = (el, end)
                break
        if target is None:
            target = (els[-1], "J")
        el, end = target
        pos = (el.rel_start if end == "I" else el.rel_end) * L
        # the element end, as a place on the clear length (an end inside an offset is its face)
        pos_c = min(max((pos - oi) / Lc, 0.0), 1.0) if Lc > 0 else (0.0 if end == "I" else 1.0)
        out.append({"index": k, "name": generated_name(frame, k), "frame": frame, "property": asg.property,
                    "location": getattr(asg, "location", "relative") or "relative",
                    "distance": float(getattr(asg, "distance", 0.0)), "rd": rd, "x": x, "clear": Lc,
                    "length": L, "offsets": (oi, oj), "element": el.id, "end": end, "at": pos,
                    "moved": abs(pos_c - rd) > 0.02, "problem": bad})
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


def generated(model, am, asm) -> List[dict]:
    """The hinges the analysis builds, one per frame and assignment (ETABS's generated hinge
    properties): the place (targets) and what it is built with - ``used`` {points, points_neg:
    [(plastic deformation, force)] SI, acceptance(_neg) SI, force_sf / def_sf ...} - or
    ``error``; a fiber P-M2-M3 hinge: ``note`` (its curve comes from its fibers)."""
    from .builder import NonlinearBuilder
    b = NonlinearBuilder(model, am, asm)
    out: List[dict] = []
    for name, fr in model.frames.items():
        if not fr.hinges:
            continue
        for t in targets(model, am, name):
            prop = model.hinge_properties.get(t["property"])
            row = dict(t, dof=getattr(prop, "dof", "?"), used=None, error=None, note="")
            if prop is None:
                row["error"] = "the hinge property is not defined"
            elif fr.nonlinear:
                row["note"] = "a fiber member: concentrated hinges not used"
            elif prop.is_pmm:
                row["note"] = "fiber P-M2-M3: its curve comes from the fibers"
            elif getattr(prop, "is_interacting", False):
                try:
                    ch = b.coupled_hinge(prop, asm.frames[t["element"]], t["end"], fr)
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
                    row["used"] = b.hinge(prop, asm.frames[t["element"]], t["end"], fr).used
                except Exception as exc:  # (the analysis would stop with this message)
                    row["error"] = str(exc)
            out.append(row)
    return out
