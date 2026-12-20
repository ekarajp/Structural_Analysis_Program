"""Synthetic models and this program's results for a comparison of frame hinges with another program
(22 Dec 2026, hinge plan step 1).  Writes, to the folder given:

* ``<model>.ssj.json`` - the model with its Auto hinges (ASCE 41-17) and cases;
* ``<model>-hinges.csv`` - each hinge: frame, end, DOF, standard row, yield force, a, b, c, IO, LS, CP;
* ``<model>-pushover.csv`` - the pushover curve (control displacement, base shear);
* ``<model>-push-hinges.csv`` - hinge state at the last pushover step;
* ``<model>-th.csv`` - the control joint's displacement in the time history;
* ``<model>-th-hinges.csv`` - each hinge's end, maximum and minimum deformation in the time history;
* ``ground-motion.csv`` - the synthetic ground acceleration (s, g; the case's scale g).

Models (kN, m): steel moment frame, the same with a pinned HSS diagonal, a concrete frame.  Only this
program's results: the other program's are entered by the person comparing, and stay off GitHub.
Run:  python scripts/hinge_etabs_pack.py <out folder>"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from structstudio import analyze  # noqa: E402
from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.model.column_rebar import ColumnRebar  # noqa: E402
from structstudio.model.loads import LoadPattern  # noqa: E402
from structstudio.model.model import Frame, Model, Point  # noqa: E402
from structstudio.model.properties import FrameSection, Material, RebarSize  # noqa: E402

STD = "ASCE 41-17"
DT, DUR = 0.01, 8.0


def ground_motion():
    t = np.arange(0.0, DUR + 1e-9, DT)
    a = 0.5 * np.sin(2 * math.pi * t / 0.6) * np.minimum(t / 1.0, 1.0) * np.exp(-0.15 * t)
    return t, a


def _steel(braced: bool) -> Model:
    m = Model("steel-braced" if braced else "steel-moment", "kN m")
    m.materials["S275"] = Material("S275", type="Steel", E=200e6, nu=0.3, fy=275e3, fu=430e3, weight_density=77.0)
    for n, (d, bf, tf, tw) in (("W400x200", (0.4, 0.2, 0.016, 0.008)), ("W300x300", (0.3, 0.3, 0.02, 0.012))):
        s = FrameSection(n, material="S275", shape="I", t3=d, t2=bf, tf=tf, tw=tw)
        s.update_properties()
        m.add_frame_section(s)
    m.points["Q0"] = Point("Q0", 0, 0, 0, restraints=(True,) * 6)
    m.points["Q6"] = Point("Q6", 6, 0, 0, restraints=(True,) * 6)
    m.points["P0"] = Point("P0", 0, 0, 3.5)
    m.points["P6"] = Point("P6", 6, 0, 3.5)
    m.frames["C0"] = Frame("C0", "Q0", "P0", "W300x300", type="Column", story="S1")
    m.frames["C6"] = Frame("C6", "Q6", "P6", "W300x300", type="Column", story="S1")
    m.frames["B0"] = Frame("B0", "P0", "P6", "W400x200", story="S1")
    if braced:
        s = FrameSection("HSS150x8", material="S275", shape="Box", t3=0.15, t2=0.15, tf=0.008, tw=0.008)
        s.update_properties()
        m.add_frame_section(s)
        m.frames["D1"] = Frame("D1", "Q0", "P6", "HSS150x8", type="Brace", story="S1")
        m.frames["D1"].releases_i = (False, False, False, False, True, True)
        m.frames["D1"].releases_j = (False, False, False, False, True, True)
    return _loads(m, ("P0", "P6"), 800.0)


def _concrete() -> Model:
    m = Model("concrete", "kN m")
    m.add_material("C28", E=25e6, fc=28e3)
    m.materials["C28"].weight_density = 24.0
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=400e3, fu=560e3)
    m.materials["SR24"] = Material("SR24", type="Rebar", E=200e6, fy=240e3, fu=385e3)
    for n, d in (("DB20", 0.020), ("DB16", 0.016), ("RB9", 0.009)):
        m.rebar_sizes[n] = RebarSize(n, d, math.pi * d * d / 4)
    for n, b, h in (("B30x60", 0.3, 0.6), ("C40", 0.4, 0.4)):
        sec = FrameSection(n, material="C28", shape="Rectangular", t3=h, t2=b)
        sec.update_properties()
        m.add_frame_section(sec)
    for x in (0, 6):
        m.points[f"P{x}"] = Point(f"P{x}", x, 0, 3)
        m.points[f"Q{x}"] = Point(f"Q{x}", x, 0, 0, restraints=(True,) * 6)
        m.frames[f"C{x}"] = Frame(f"C{x}", f"Q{x}", f"P{x}", "C40", type="Column", story="S1")
        m.frames[f"C{x}"].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                              tie_size="RB9", bars_2=3, bars_3=3, tie_spacing=0.15)
    m.frames["B0"] = Frame("B0", "P0", "P6", "B30x60", story="S1")
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests", "unit"))
    from test_beam_rebar import _bars, _span  # noqa: E402 (the beam's bars as the tests give them)
    from structstudio.model.beam_rebar import write_span  # noqa: E402
    write_span(m, _span(m, "B0"), _bars(top_start=(3, "DB20"), top_end=(3, "DB20")))
    return _loads(m, ("P0", "P6"), 300.0)


def _loads(m, tops, W):
    m.load_patterns["Dead"] = LoadPattern("Dead", "Dead", 1.0)
    m.load_patterns["SDL"] = LoadPattern("SDL", "SuperDead", 0.0)
    for p in tops:
        m.add_point_load(p, "SDL", force=(0, 0, -W))
    m.mass_sources["MsSrc1"].load_patterns = {"SDL": 1.0}
    t, a = ground_motion()
    m.add_time_history_function("GM", t, a)
    return m


def build(m):
    opt = HD.AutoOptions(standard=STD)
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m, STD))
    rep = HD.auto_hinges(m, list(m.frames), opt, grav)
    HD.apply(m, rep, opt)
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), drift=0.04, n_steps=60, th_function="GM",
                                     th_scale=1.0, control="P0", standard=STD))
    return rep


def _w(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def run(out):
    os.makedirs(out, exist_ok=True)
    t, a = ground_motion()
    _w(os.path.join(out, "ground-motion.csv"), ["t (s)", "ag (g)"], zip(t, a))
    damp = []
    for name, m in (("steel-moment", _steel(False)), ("steel-braced", _steel(True)), ("concrete", _concrete())):
        rep = build(m)
        m.to_json(os.path.join(out, f"{name}.ssj.json"))
        _w(os.path.join(out, f"{name}-hinges.csv"),
           ["frame", "end", "dof", "row", "yield + (kN m; P: kN)", "yield - (kN m; P: kN)", "a", "b", "c", "IO", "LS",
            "CP", "a-", "b-", "c-", "IO-", "LS-", "CP-"],
           [[h.frame, h.end, h.dof, h.row, h.my_pos / 1e3, h.my_neg / 1e3, *h.params, *(h.params_neg or [""] * 6)]
            for h in rep.hinges])
        # Rayleigh damping by its two coefficients (5 % at T1 and T1 / 5; T1 the mode of the largest UX mass
        # ratio - the frames are 3D, mode 1 may be out of their plane), so the other program takes the same
        mr = analyze(m, ["Modal"]).modal_participating_mass_ratios("Modal")
        T1 = max(mr, key=lambda x: x["UX"])["Period"]
        w1, w2 = 2 * math.pi / T1, 2 * math.pi / (T1 / 5)
        th = m.load_cases["NLTH-X"]
        th.mass_coefficient = 2 * 0.05 * w1 * w2 / (w1 + w2)
        th.stiffness_coefficient = 2 * 0.05 / (w1 + w2)
        damp.append((name, T1, th.mass_coefficient, th.stiffness_coefficient))
        r = analyze(m, ["Modal", "NLGRAV", "PUSH+X", "NLTH-X"])
        _w(os.path.join(out, f"{name}-pushover.csv"), ["displacement (m)", "base shear (kN)"],
           [(p["Displacement"], p["BaseForce"]) for p in r.pushover_curve("PUSH+X")])
        _w(os.path.join(out, f"{name}-push-hinges.csv"),
           ["hinge", "frame", "end", "dof", "deformation", "plastic", "force", "state", "status"],
           [(h["Hinge"], h["Frame"], h["End"], h["DOF"], h["Deformation"], h["PlasticDeformation"], h["Force"],
             h["State"], h["Performance"]) for h in r.hinge_results("PUSH+X")])
        tt, u = r.time_history("NLTH-X", "P0", "UX")
        _w(os.path.join(out, f"{name}-th.csv"), ["t (s)", "UX of P0 (m)"], zip(tt, u))
        _w(os.path.join(out, f"{name}-th-hinges.csv"),
           ["hinge", "frame", "end", "dof", "end deformation", "max", "min", "state", "status"],
           [(h["Hinge"], h["Frame"], h["End"], h["DOF"], h["Deformation"], h["MaxDeformation"], h["MinDeformation"],
             h["State"], h["Performance"]) for h in r.hinge_results("NLTH-X")])
        print(name, len(rep.hinges), "hinges;", "skipped", rep.skipped)
    _w(os.path.join(out, "damping.csv"), ["model", "T1 in X (s)", "mass coefficient (1/s)", "stiffness coefficient (s)"],
       damp)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "hinge-etabs-pack")
