"""P-M3 wall hinges (ASCE 41-17 Table 10-19 (i)) and the walls' own bars with their ACI 318-19
detailing checks (22 Dec 2026).

Answers worked apart from the program:

* the wall's nominal moment by strain compatibility written here (ACI 318-19 22.2: eps_cu 0.003,
  0.85 f'c over beta1 c, bars elastic-perfectly plastic, the bars' own area taken out of the block),
  bisection on c by this test's own code - the plateau of the push is Mn(P) / H;
* the hinge curve ASCE 41-17 Fig. 10-1(a): the force falls to c Mn / H once the plastic rotation
  passes a; a, b, c of Table 10-19 (i) for the ratios worked here ((As - A's) fy + P) / (tw lw f'c)
  and V / (tw lw sqrt(f'c)) in lb, in., psi with V = 2 Mn / height above (10.7.2.4.1, as read);
* ACI 318-19 limits read from the page images: Table 11.6.1, 11.7.2.1, 11.7.2.3, 18.10.2.1,
  18.10.2.2, 18.10.6.4(b), (f), Table 18.10.6.4(g), 18.10.6.5(b), Table 18.10.6.5(b)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_fiber_wall_20261222 import _push, _stack  # noqa: E402

FC, FY, ES = 30e6, 400e6, 200e9
LW, T, H = 4.0, 0.25, 10.0
RHO = 2 * 201.06e-6 / 0.2  # m2 per m of wall (two curtains DB16 @ 0.2)


def _mn_by_hand(P, n=4000):
    """Mn (N m), As in tension, A's in compression of the smeared wall by this test's own strain
    compatibility (bars smeared in n strips along the wall)."""
    b1 = 0.85 - 0.05 * (FC / 1e6 - 28) / 7
    dy = LW / n
    ys = [-LW / 2 + dy * (k + 0.5) for k in range(n)]  # (compression at +LW/2)

    def forces(c):
        a = b1 * c
        F = M = 0.0
        At = Ac = 0.0
        for y in ys:
            dist = LW / 2 - y
            eps = 0.003 * (c - dist) / c
            fs = max(-FY, min(FY, ES * eps))
            if dist <= a:
                fs -= 0.85 * FC
            A = RHO * dy
            F += fs * A
            M += fs * A * y
            if eps < 0:
                At += A
            else:
                Ac += A
        a = min(a, LW)
        Cc = 0.85 * FC * a * T
        F += Cc
        M += Cc * (LW / 2 - a / 2)
        return F, M, At, Ac
    lo, hi = 1e-4, 3 * LW
    for _ in range(60):
        c = 0.5 * (lo + hi)
        if forces(c)[0] < P:
            lo = c
        else:
            hi = c
    _F, M, At, Ac = forces(0.5 * (lo + hi))
    return M, At, Ac


def _pm3(stories=5, P=0.0, initial=True):
    from structstudio.model.loads import LoadPattern
    m = _stack(stories=stories)
    for a in m.areas.values():
        a.wall_hinge.kind = "PM3"
    init = None
    if initial:
        m.load_patterns["G"] = LoadPattern("G", "Other", 0.0)
        m.add_point_load(f"L{stories}", "G", force=(0, 0, -P / 2e3))
        m.add_point_load(f"R{stories}", "G", force=(0, 0, -P / 2e3))
        m.add_nonlinear_static_case("GRAV", {"G": 1.0}, n_steps=2, geometric_nonlinearity="None")
        init = "GRAV"
    return m, init


@pytest.mark.parametrize("P", [0.0, 3000e3])
def test_plateau_is_the_nominal_moment_at_the_axial_force(P):
    m, init = _pm3(P=P)
    r = _push(m, 0.02, n=10, initial=init)
    V = max(abs(p["BaseForce"]) for p in r.pushover_curve("PX")) * 1e3
    Mn = _mn_by_hand(P)[0]
    assert V == pytest.approx(Mn / H, rel=0.01)


def test_table_10_19_ratios_and_values_by_hand():
    from structstudio.design import hinges_walls41 as W
    P = 3000e3
    m, init = _pm3(P=P)
    r = _push(m, 0.002, n=2, initial=init)
    row = next(x for x in r.wall_hinge_results("PX") if x["Wall"] == "W0")
    Mn, At, Ac = _mn_by_hand(P)
    V = 2 * Mn / H  # (the stack's height above the base section)
    axial = ((At - Ac) * FY + P) / (T * LW * FC)
    lb, inch, psi = 4.4482216152605, 0.0254, 6894.757293168
    shear = (V / lb) / (T / inch * LW / inch * math.sqrt(FC / psi))
    assert row["AxialRatio"] == pytest.approx(axial, rel=0.01)
    assert row["ShearRatio"] == pytest.approx(shear, rel=0.01)
    # Table 10-19 (i), not confined, bilinear between the rows by hand
    ta = min(max((axial - 0.10) / 0.15, 0), 1)
    ts = min(max((shear - 4.0) / 2.0, 0), 1)
    rows = {(0, 0): (0.008, 0.015, 0.60), (0, 1): (0.006, 0.010, 0.30), (1, 0): (0.003, 0.005, 0.25),
            (1, 1): (0.002, 0.004, 0.20)}
    want = [(1 - ta) * (1 - ts) * rows[0, 0][k] + (1 - ta) * ts * rows[0, 1][k] + ta * (1 - ts) * rows[1, 0][k]
            + ta * ts * rows[1, 1][k] for k in range(3)]
    got = [row["Criteria"][k] for k in ("a", "b", "c")]
    assert got == pytest.approx(want, rel=0.02)
    assert row["TableFrom"] == "the start of the case"
    assert row["TableP"] == pytest.approx(P / 1e3, rel=1e-6)
    assert W.table_shear(Mn, H) == pytest.approx(V)


def test_force_falls_to_c_after_a():
    m, init = _pm3(P=3000e3)
    r = _push(m, 0.15, n=60, initial=init)
    curve = r.pushover_curve("PX")
    Vs = [abs(p["BaseForce"]) for p in curve]
    row = next(x for x in r.wall_hinge_results("PX", 1) if x["Wall"] == "W0")
    c = row["Criteria"]["c"]
    peak = max(Vs)
    # a step on the residual branch (D-E) carries c x the plateau
    assert any(abs(v - c * peak) <= 0.01 * peak for v in Vs)
    last = next(x for x in r.wall_hinge_results("PX") if x["Wall"] == "W0")
    assert last["PeakStatus"] == ">CP" and last["State"] == ">E"


def test_no_case_before_it_takes_p_zero():
    m, _ = _pm3(initial=False)
    r = _push(m, 0.002, n=2)
    row = next(x for x in r.wall_hinge_results("PX") if x["Wall"] == "W0")
    assert row["TableFrom"].startswith("P = 0")
    assert row["Kind"] == "P-M3" and row["Status"] == "<IO"


def test_time_history_runs_with_pm3_walls():
    import numpy as np
    from structstudio import analyze
    from structstudio.model.nonlinear import TimeHistoryLoad
    m, init = _pm3(stories=2, P=1000e3)
    for k in (1, 2):
        m.points[f"L{k}"].mass = (30.0, 30.0, 0.0)
        m.points[f"R{k}"].mass = (30.0, 30.0, 0.0)
    t = np.arange(0, 0.6001, 0.01)
    m.add_time_history_function("GM", t, 8.0 * np.sin(2 * math.pi * t / 0.3))
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=len(t) - 1, dt=0.01,
                            geometric_nonlinearity="None", monitor_points=["L2"], initial_case=init)
    r = analyze(m, [init, "TH"])
    rows = r.wall_hinge_results("TH")
    assert {x["Wall"] for x in rows} == {"W0", "W1"} and all(x["Kind"] == "P-M3" for x in rows)
    assert all(x["TableFrom"] == "the start of the case" for x in rows)


def test_hinge_needs_the_walls_bars():
    from structstudio import analyze
    from structstudio.model.base import ModelError
    m, _ = _pm3(initial=False)
    for a in m.areas.values():
        a.wall_hinge.bar_size = ""
    m.add_nonlinear_static_case("PX", {"PUSH": 1.0}, n_steps=1, geometric_nonlinearity="None")
    with pytest.raises(ModelError, match="Detailing > Add/Edit Wall Rebar"):
        analyze(m, ["PX"])


def test_own_bars_used_by_the_hinge():
    """A wall's own bars (Area.wall_rebar) give the same strength as the same bars given in a
    wall hinge of a file of 22 Dec 2026."""
    from structstudio.model.wall_rebar import WallRebar
    m, init = _pm3(P=0.0)
    for a in m.areas.values():
        a.wall_hinge.bar_size = ""
        a.wall_rebar = WallRebar(material="SD40", size="DB16", spacing=0.2, curtains=2, h_size="DB16")
    r = _push(m, 0.02, n=10, initial=init)
    V = max(abs(p["BaseForce"]) for p in r.pushover_curve("PX")) * 1e3
    assert V == pytest.approx(_mn_by_hand(0.0)[0] / H, rel=0.01)


# ------------------------------------------------------------------ ACI 318-19 detailing of walls
def _wall_model(t=0.25, lw=4.0, h=3.0, stories=1, seismic=None):
    from structstudio.model.model import Model
    from structstudio.model.properties import Material, RebarSize, ShellSection
    m = Model("wr", "kN m")
    m.materials["C30"] = Material("C30", type="Concrete", E=25e6, nu=0.2, fc=30e3)
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=400e3, fu=560e3)
    m.materials["SD50"] = Material("SD50", type="Rebar", E=200e6, fy=500e3, fu=625e3)
    for n, d in (("DB10", 0.010), ("DB12", 0.012), ("DB16", 0.016), ("DB20", 0.020), ("DB25", 0.025)):
        m.rebar_sizes[n] = RebarSize(n, d, math.pi * d * d / 4)
    m.add_shell_section(ShellSection("W", "C30", thickness=t))
    for k in range(stories + 1):
        m.add_point(0, 0, k * h, name=f"L{k}", restraints=(True,) * 6 if k == 0 else (False,) * 6)
        m.add_point(lw, 0, k * h, name=f"R{k}", restraints=(True,) * 6 if k == 0 else (False,) * 6)
    for k in range(stories):
        m.add_area([f"L{k}", f"R{k}", f"R{k + 1}", f"L{k + 1}"], "W", name=f"W{k}", type="Wall")
    if seismic:
        from structstudio.model.seismic import set_seismic_level
        set_seismic_level(m, seismic)
    return m


def _msgs(m, wall, r):
    from structstudio.model.wall_rebar import wall_rebar_problems
    return [(s, t) for s, t in wall_rebar_problems(m, wall, r)]


def _warn(m, wall, r):
    return [t for s, t in _msgs(m, wall, r) if s == "warning"]


def test_ordinary_wall_minimum_ratios_table_11_6_1():
    from structstudio.model.wall_rebar import WallRebar
    m = _wall_model()
    # DB12 @ 0.40, two curtains, t 0.25: rho = 2 x 113.1e-6 / (0.40 x 0.25) = 0.00226; fy 400 < 420:
    # Table 11.6.1 0.0015 vertical, 0.0025 horizontal
    r = WallRebar(material="SD40", size="DB12", spacing=0.40, curtains=2, h_size="DB12", h_spacing=0.40)
    w = _warn(m, "W0", r)
    assert any("horizontal web ratio 0.0023 < 0.0025" in x and "Table 11.6.1" in x for x in w)
    assert not any("vertical web ratio" in x for x in w)
    # DB10 @ 0.45: rho 2 x 78.5e-6 / (0.45 x 0.25) = 0.0014 < 0.0015
    r = WallRebar(material="SD40", size="DB10", spacing=0.45, curtains=2, h_size="DB16", h_spacing=0.2)
    assert any("vertical web ratio 0.0014 < 0.0015" in x for x in _warn(m, "W0", r))
    # fy 500 >= 420 and DB16 or smaller: 0.0012 / 0.0020
    r = WallRebar(material="SD50", size="DB10", spacing=0.45, curtains=2, h_size="DB10", h_spacing=0.3)
    w = _warn(m, "W0", r)
    assert not any("web ratio" in x for x in w)


def test_ordinary_wall_spacing_and_layers():
    from structstudio.model.wall_rebar import WallRebar
    m = _wall_model(t=0.30)
    r = WallRebar(material="SD40", size="DB20", spacing=0.50, curtains=1, h_size="DB20", h_spacing=0.30)
    w = _warn(m, "W0", r)
    assert any("vertical bars @500 > 450 mm" in x and "11.7.2.1" in x for x in w)
    assert any("one curtain in a wall 300 mm thick" in x and "11.7.2.3" in x for x in w)
    m = _wall_model(t=0.10)  # 3h = 300 mm governs
    r = WallRebar(material="SD40", size="DB10", spacing=0.35, curtains=1, h_size="DB10", h_spacing=0.2)
    assert any("@350 > 300 mm" in x for x in _warn(m, "W0", r))


def test_special_wall_web_and_curtains():
    from structstudio.model.wall_rebar import WallRebar
    m = _wall_model(lw=2.0, h=3.0, stories=2, seismic="special")  # hw / lw = 6 / 2 = 3 >= 2
    r = WallRebar(material="SD40", size="DB12", spacing=0.25, curtains=1, h_size="DB12", h_spacing=0.25)
    w = _warn(m, "W0", r)
    # rho = 113.1e-6 / (0.25 x 0.25) = 0.0018 < 0.0025
    assert any("vertical web ratio 0.0018 < 0.0025" in x and "18.10.2.1" in x for x in w)
    assert any("hw/lw = 3.00 >= 2" in x and "18.10.2.2" in x for x in w)


def test_edge_without_boundary_needs_ties_over_2_8_over_fy():
    from structstudio.model.wall_rebar import WallRebar
    m = _wall_model(seismic="special")
    # 2 x DB25 / (0.25 x 0.15) = 0.0262 > 2.8/400 = 0.007
    r = WallRebar(material="SD40", size="DB25", spacing=0.15, curtains=2, h_size="DB16", h_spacing=0.2)
    w = _warn(m, "W0", r)
    assert any("edge bar ratio 0.0262 > 2.8/fy = 0.0070" in x and "18.10.6.5(b)" in x for x in w)


def test_boundary_ties_spacing_table_18_10_6_5b():
    from structstudio.model.wall_rebar import WallRebar
    m = _wall_model(stories=2, h=3.0, seismic="special")
    # boundary 8-DB20 over 0.5 m: rho = 8 x 314.2e-6 / (0.5 x 0.25) = 0.0201 > 2.8/400; Grade 420 row:
    # at the critical section (W0, the base) the lesser of 6 db = 120 and 150 -> 120; W1 starts 3 m
    # up < lw 4 m: still within reach -> 120
    r = WallRebar(material="SD40", size="DB12", spacing=0.2, curtains=2, h_size="DB12", h_spacing=0.2,
                  boundary="Ties", be_length=0.5, be_bars=8, be_size="DB20", tie_size="DB10", tie_spacing=0.15)
    for w in ("W0", "W1"):
        assert any("ties @150 > 120 mm" in x and "Table 18.10.6.5(b)" in x for x in _warn(m, w, r))
    m = _wall_model(stories=3, h=3.0, lw=2.5, seismic="special")
    # W2 starts 6 m up > lw 2.5: other locations - the lesser of 8 db = 160 and 200 -> 160: 150 is fine
    assert not any("ties @" in x for x in _warn(m, "W2", r))


def test_special_boundary_element_by_hand():
    from structstudio.model.wall_rebar import WallRebar
    m = _wall_model(t=0.25, h=4.5, seismic="special")
    # hu/16 = 4.5 / 16 = 281 mm > 250
    r = WallRebar(material="SD40", size="DB12", spacing=0.2, curtains=2, h_size="DB12", h_spacing=0.2,
                  boundary="Special", be_length=0.6, be_bars=8, be_size="DB20", tie_size="DB10", tie_spacing=0.10,
                  tie_legs=2, cover=0.04)
    w = _warn(m, "W0", r)
    assert any("thickness 250 mm < hu/16 = 281 mm" in x for x in w)
    # Table 18.10.6.4(g): Ag = 0.6 x 0.25, Ach = (0.6 - 0.04) x (0.25 - 0.08); fc/fyt = 30/400
    Ag, Ach = 0.6 * 0.25, 0.56 * 0.17
    need = max(0.3 * (Ag / Ach - 1) * 30 / 400, 0.09 * 30 / 400)
    have = 2 * 78.54e-6 / (0.10 * 0.56)  # two legs across the thickness, s = 0.10, bc1 = 0.56
    assert have < need
    assert any(f"Ash/(s bc) along the wall {have:.4f} < {need:.4f}" in x for x in w)
    # 18.10.6.4(f): bars 4 per face over 0.6 - 2 (0.04 + 0.01) - 0.02 = 0.48 -> hx 0.16; across 0.25 - 0.12
    # = 0.13; limit the lesser of 350 and 2b/3 = 167: fine
    assert not any("held" in x for x in w)
    r2 = WallRebar(**{**r.__dict__, "be_bars": 4, "be_length": 0.9})  # 2 per face over 0.78 m: hx 780 > 167
    assert any("bars held 780 mm apart > 167 mm" in x and "18.10.6.4(f)" in x for x in _warn(m, "W0", r2))


def test_other_detailing_code_not_checked():
    from structstudio.model.wall_rebar import WallRebar
    m = _wall_model()
    from structstudio.model.project_settings import ProjectSettings
    if getattr(m.design, "project", None) is None:
        m.design.project = ProjectSettings()
    m.design.project.detailing_code = "ACI 318-14"
    r = WallRebar(material="SD40", size="DB10", spacing=0.6, curtains=1, h_size="DB10", h_spacing=0.6)
    out = _msgs(m, "W0", r)
    assert out == [("info", "ACI 318-14: the wall rules are not checked (only ACI 318-19 is on hand)")]


def test_check_model_lists_wall_bars_and_save_open():
    from structstudio.model.checks import geometry_issues
    from structstudio.model.model import Model
    from structstudio.model.wall_rebar import WallRebar
    m = _wall_model()
    m.areas["W0"].wall_rebar = WallRebar(material="SD40", size="DB10", spacing=0.5, curtains=2, h_size="DB10",
                                         h_spacing=0.2)
    iss = [i for i in geometry_issues(m) if i.code == "WALL_REBAR"]
    assert iss and all(i.areas == ["W0"] for i in iss)
    m2 = Model.from_json(m.to_json())
    assert m2.areas["W0"].wall_rebar == m.areas["W0"].wall_rebar


def test_rebar_commands_are_under_detailing():
    from structstudio.app.menus import ETABS_MENUS as MENU_SPEC

    def flat(items):
        for it in items:
            if isinstance(it, tuple) and isinstance(it[1], list):
                yield from flat(it[1])
            elif isinstance(it, tuple):
                yield it[1]
    menus = {name.replace("&", ""): list(flat(items)) for name, items in MENU_SPEC}
    for cmd in ("design.concrete.add_beam", "design.concrete.add_column", "detail.wall_rebar",
                "design.concrete.copy_beam", "design.concrete.remove_rebar", "design.concrete.rebar_3d"):
        assert cmd in menus["Detailing"] and cmd not in menus["Design"]
    assert "design.concrete.interaction" in menus["Design"]


def test_wall_rebar_form_assigns_and_warns():
    from PySide6 import QtWidgets
    from structstudio.app.document import Document
    from structstudio.app.forms import FormDialog
    from structstudio.app.menu_commands import MenuCommandsMixin
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = _wall_model(t=0.30, stories=2)
    doc = Document(m)

    class Stub(MenuCommandsMixin):
        def __init__(self):
            self.doc = doc
            self.spec = None

        def assign_form(self, key, title, picks, apply, fields=None, widget=None, note=None, of=""):
            self.spec = (title, apply, fields)

    st = Stub()
    MenuCommandsMixin.add_wall_rebar(st)
    title, apply, fields = st.spec
    v = FormDialog(title, fields(m.areas["W0"])).values()
    assert v["on"] is False and v["boundary"] == "No boundary element"
    v.update(on=True, size="DB12", spacing=0.5, curtains="1", h_size="DB12", h_spacing=0.2,
             boundary="Boundary bars with ties", be_bars=6, be_length=0.4, be_size="DB20", tie_size="DB10",
             tie_spacing=0.1)
    msg = apply(["W0", "W1"], v)
    r = doc.model.areas["W1"].wall_rebar
    assert (r.boundary, r.be_bars, r.be_length, r.curtains, r.spacing) == ("Ties", 6, 0.4, 1, 0.5)
    # per wall by hand: vertical 113.1e-6 / (0.5 x 0.3) = 0.0008 < 0.0015, horizontal 113.1e-6 / (0.2 x 0.3)
    # = 0.0019 < 0.0025 (Table 11.6.1, fy 400), @500 > 450 (11.7.2.1), one curtain at 300 mm (11.7.2.3): 4 x 2
    assert "8 detailing warning(s)" in msg and "vertical web ratio 0.0008 < 0.0015" in msg
    assert apply(["W0"], dict(v, be_bars=0)) == "Give the boundary bars and length."
    assert apply(["W0"], dict(v, on=False)) == "Wall Rebar: removed from 1 wall(s)"
    assert doc.model.areas["W0"].wall_rebar is None
    doc.undo()
    assert doc.model.areas["W0"].wall_rebar is not None
    app.processEvents()


# ------------------------------------------------------------------ shear hinge of P-M3 walls (Table 10-20)
def _squat(H=1.0, vsize="DB12", vs=0.30, P=0.0):
    """One wall object 4 m long, H high, 0.2 m thick, f'c 30 MPa, fy 400 MPa; horizontal DB10 @ 0.30 in two
    curtains; a push at the top (and P on it before, with a gravity case)."""
    from structstudio.model.loads import LoadPattern
    from structstudio.model.model import Model
    from structstudio.model.nonlinear import WallHinge
    from structstudio.model.properties import Material, RebarSize, ShellSection
    from structstudio.model.wall_rebar import WallRebar
    m = Model("sq", "kN m")
    m.materials["C30"] = Material("C30", type="Concrete", E=25e6, nu=0.2, fc=30e3)
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=400e3, fu=560e3)
    for n, d in (("DB10", .010), ("DB12", .012), ("DB25", .025)):
        m.rebar_sizes[n] = RebarSize(n, d, math.pi * d * d / 4)
    m.add_shell_section(ShellSection("W", "C30", thickness=0.2))
    m.add_point(0, 0, 0, name="L0", restraints=(True,) * 6)
    m.add_point(4, 0, 0, name="R0", restraints=(True,) * 6)
    m.add_point(0, 0, H, name="L1")
    m.add_point(4, 0, H, name="R1")
    a = m.add_area(["L0", "R0", "R1", "L1"], "W", name="W0", type="Wall")
    a.wall_hinge = WallHinge(kind="PM3", shear="Table 10-20")
    a.wall_rebar = WallRebar(material="SD40", size=vsize, spacing=vs, curtains=2, h_size="DB10", h_spacing=0.3)
    m.load_patterns["PUSH"] = LoadPattern("PUSH", "Other", 0.0)
    m.add_point_load("L1", "PUSH", force=(0.5, 0, 0))
    m.add_point_load("R1", "PUSH", force=(0.5, 0, 0))
    init = None
    if P:
        m.load_patterns["G"] = LoadPattern("G", "Other", 0.0)
        m.add_point_load("L1", "G", force=(0, 0, -P / 2e3))
        m.add_point_load("R1", "G", force=(0, 0, -P / 2e3))
        m.add_nonlinear_static_case("GRAV", {"G": 1.0}, n_steps=2, geometric_nonlinearity="None")
        init = "GRAV"
    return m, init


def _vn_by_hand():
    # ACI 318-19 18.10.4.1: hw/lw = H/4 <= 1.5 -> alpha_c 0.25; rho_t = 2 x 78.54e-6 / (0.30 x 0.20)
    rho_t = 2 * math.pi * 0.010 ** 2 / 4 / (0.30 * 0.20)
    return (0.25 * math.sqrt(30.0) + rho_t * 400.0) * 4.0 * 0.20 * 1e6


def test_shear_hinge_strength_and_table_10_20_row_le_005():
    m, init = _squat(H=1.0)
    r = _push(m, 0.025, n=50, initial=init)
    curve = [(abs(p["Displacement"]), abs(p["BaseForce"]) * 1e3) for p in r.pushover_curve("PX")]
    Vn = _vn_by_hand()
    assert max(v for _d, v in curve) == pytest.approx(Vn, rel=0.005)
    row = r.wall_hinge_results("PX")[0]
    # (As - A's) fy / (tw lw f'c) of the light vertical bars <= 0.05: d 1.0 %, e 2.0 %, c 0.20
    assert row["ShearCriteria"]["d"] == 1.0 and row["ShearCriteria"]["c"] == 0.20
    # the full strength is held to a drift of d = 1.0 % (10 mm over 1 m), c x Vn after it, lost past e = 2.0 %
    assert all(v == pytest.approx(Vn, rel=0.005) for d, v in curve if 0.002 <= d <= 0.0099)
    assert any(v == pytest.approx(0.2 * Vn, rel=0.01) for d, v in curve if 0.0105 <= d <= 0.0195)
    assert all(v < 0.01 * Vn for d, v in curve if d >= 0.0205)
    assert row["Vn"] == pytest.approx(Vn / 1e3, rel=1e-6)
    assert row["PeakDrift"] == pytest.approx(0.025, rel=1e-6) and row["PeakShearStatus"] == ">CP"


def test_shear_status_by_story_drift_and_heavier_bars_row():
    m, init = _squat(H=1.0, vsize="DB25", vs=0.15)
    r = _push(m, 0.005, n=10, initial=init)
    row = r.wall_hinge_results("PX")[0]
    assert row["AxialRatio"] > 0.05 and row["ShearCriteria"]["d"] == 0.75 and row["ShearCriteria"]["c"] == 0.0
    # drift 0.5 %: IO 0.40 < 0.5 <= LS 0.75
    assert row["Drift"] == pytest.approx(0.005, rel=1e-6) and row["ShearStatus"] == "IO to LS"


def test_shear_hinge_force_controlled_over_0_15_ag_fc():
    m, init = _squat(H=1.0, P=0.16 * 4.0 * 0.2 * 30e6)
    r = _push(m, 0.002, n=4, initial=init)
    row = r.wall_hinge_results("PX")[0]
    assert row["ShearStatus"] == "Force-controlled" and row["VRatio"] > 0


def test_shear_hinge_needs_horizontal_bars():
    from structstudio import analyze
    from structstudio.model.base import ModelError
    m, _ = _squat()
    m.areas["W0"].wall_rebar.h_size = ""
    m.add_nonlinear_static_case("PX", {"PUSH": 1.0}, n_steps=1, geometric_nonlinearity="None")
    with pytest.raises(ModelError, match="horizontal bars"):
        analyze(m, ["PX"])


def test_aci_wall_shear_strength_alpha_and_cap():
    from structstudio.design import hinges_walls41 as W
    v, ac = W.shear_strength_aci(30e6, 400e6, 0.0025, 4.0, 0.2, 1.75)
    assert ac == pytest.approx(0.21)  # halfway between 0.25 and 0.17
    assert v == pytest.approx((0.21 * math.sqrt(30) + 0.0025 * 400) * 0.8e6)
    v, _ = W.shear_strength_aci(30e6, 400e6, 0.05, 4.0, 0.2, 3.0)  # capped at 0.83 sqrt(f'c) Acw
    assert v == pytest.approx(0.83 * math.sqrt(30) * 0.8e6)
