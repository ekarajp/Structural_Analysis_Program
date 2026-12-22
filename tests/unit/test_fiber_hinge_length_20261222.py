"""22 Dec 2026 (Codex P1-01): a fiber hinge is its fibers over the hinge length, the rest of the member elastic - against a
moment - curvature analysis of its own (strips, strain compatibility) and the closed form of the integration."""
import numpy as np
import pytest

from structstudio.api import analyze
from structstudio.engine.nonlinear import sections as S
from structstudio.model import FrameSection, Model
from structstudio.model.column_rebar import ColumnRebar
from structstudio.model.properties import RebarSize
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty, NonlinearStaticCase
from structstudio.units import UnitSystem

FC, EC, FY, ES = 28e3, 25e6, 400e3, 200e6
LEN, LP = 6.0, 0.60


def _column(P=0.0, target=0.12, b=0.4, h=0.4, dof="PMM", rel=0.1, fiber_n=None):
    m = Model("fib", units=UnitSystem("kN", "m"))
    m.add_material("C28", E=EC, nu=0.2)
    m.materials["C28"].type, m.materials["C28"].fc = "Concrete", FC
    for n, fy in (("SD40", FY), ("SR24", 240e3)):
        m.add_material(n, E=ES, nu=0.3)
        m.materials[n].type, m.materials[n].fy, m.materials[n].fu = "Rebar", fy, 1.4 * fy
    for n, dia in (("DB20", 0.020), ("RB9", 0.009)):
        m.rebar_sizes[n] = RebarSize(n, diameter=dia, area=np.pi * dia ** 2 / 4)
    s = FrameSection("C", material="C28", shape="Rectangular", t3=h, t2=b)
    s.update_properties()
    m.add_frame_section(s)
    m.add_point(0, 0, 0, restraints=[True] * 6, name="A")
    m.add_point(0, 0, LEN, name="Z")
    m.add_frame("A", "Z", "C", name="F")
    f = m.frames["F"]
    f.type, f.auto_end_offsets = "Column", False
    f.rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20", bars_2=3, bars_3=3,
                          tie_size="RB9", tie_spacing=0.15)
    m.hinge_properties["H"] = HingeProperty("H", dof, [], fiber_from_member=True, hinge_length_rule="REL",
                                            curve_length_rel=rel, acceptance=(0.003, 0.012, 0.015))
    f.hinges = [FrameHingeAssignment("H", 0.0)]
    m.add_load_pattern("LAT", "Other", 0.0)
    m.add_load_pattern("AX", "Other", 0.0)
    m.add_point_load("Z", "LAT", force=(1.0, 0.0, 0.0))
    m.add_point_load("Z", "AX", force=(0.0, 0.0, -P))
    m.load_cases["G"] = NonlinearStaticCase("G", loads={"AX": 1.0}, control="Load", n_steps=4, geometric_nonlinearity="None")
    m.load_cases["PU"] = NonlinearStaticCase("PU", loads={"LAT": 1.0}, control="Displacement", monitored_point="Z",
                                             target_displacement=target, n_steps=60, geometric_nonlinearity="None",
                                             initial_case="G")
    return m


def _strips(P, b, h, strips=800):
    """M(curvature) of the section: concrete a parabola to f'c at 2 f'c / E and a line to 0.2 f'c at 0.005, no tension;
    bars elastic then 1 % of E; the concrete the bars take away left out."""
    e0 = 2 * FC / EC
    y = (np.arange(strips) + 0.5) * h / strips - 0.5 * h
    A = b * h / strips
    c = 0.04 + 0.009 + 0.010
    r = 0.5 * h - c
    bars = [(r, 3), (0.0, 2), (-r, 3)]
    ab = np.pi * 0.02 ** 2 / 4

    def con(e):
        e = np.asarray(e, float)
        s = np.where(e <= e0, FC * (2 * e / e0 - (e / e0) ** 2), np.maximum(FC * (1 - 0.8 * (e - e0) / (0.005 - e0)), 0.2 * FC))
        return np.where(e <= 0, 0.0, s)

    def st(e):
        ey = FY / ES
        return ES * e if abs(e) <= ey else np.sign(e) * (FY + 0.01 * ES * (abs(e) - ey))

    def at(k):
        def N(c0):
            return con(c0 + k * y).sum() * A + sum(n * ab * (st(c0 + k * yb) - float(con(c0 + k * yb))) for yb, n in bars) - P
        lo, hi = -0.05, 0.05
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if N(mid) > 0 else (mid, hi)
        c0 = 0.5 * (lo + hi)
        return (con(c0 + k * y) * y).sum() * A + sum(n * ab * (st(c0 + k * yb) - float(con(c0 + k * yb))) * yb for yb, n in bars)
    return at


@pytest.mark.parametrize("P", [0.0, 400.0, 1200.0, -300.0])
@pytest.mark.parametrize("b,h", [(0.4, 0.4), (0.3, 0.5)])
def test_tip_force_of_a_cantilever(P, b, h):
    """Tip displacement = F L^3 / (3 E I) + F L / (G As) + (curvature - M / E I) lp L."""
    m = _column(P, b=b, h=h)
    r = analyze(m, ["G", "PU"])
    c = np.array([(q["Displacement"], q["BaseForce"]) for q in r.pushover_curve("PU")])
    M = _strips(P, b, h)
    EI, GA = EC * b * h ** 3 / 12, EC / 2.4 * b * h / 1.2
    ks = np.linspace(0.0004, 0.12, 300)
    ms = np.array([M(k) for k in ks])
    F = ms / LEN
    d = F * LEN ** 3 / (3 * EI) + F * LEN / GA + (ks - ms / EI) * LP * LEN
    up = np.concatenate([[True], np.diff(d) > 0])
    top = max(c[:, 1])
    for x in (0.02, 0.04, 0.08, 0.12):
        want = np.interp(x, d[up], F[up])
        assert np.interp(x, np.abs(c[:, 0]), np.abs(c[:, 1])) == pytest.approx(want, abs=0.025 * max(top, want)), x


def test_the_hinge_section_is_at_the_end_points_alone():
    """Hinge sections twice as soft: the tip gives (1 / EIh - 1 / EI) lp L^2 more - the same as forceBeamColumn with
    HingeRadau (openseespy); with the second Radau points it was 2.6 times that."""
    bi = S.hinge_radau(LP, LP, LEN)
    assert bi.kinds == ["hinge_i", "interior", "interior", "interior", "interior", "hinge_j"]
    x, w = np.asarray(bi.xi), np.asarray(bi.w) * LEN
    EI, EIh = 1000.0, 500.0
    flex = np.array([EIh, EI, EI, EI, EI, EIh])
    got = float(np.sum(w * (LEN * (1 - x)) ** 2 / flex))
    assert got == pytest.approx(LEN ** 3 / 3 / EI + (1 / EIh - 1 / EI) * LP * LEN ** 2, rel=1e-12)


def test_a_column_without_bars_is_said():
    m = _column(P=100.0, target=0.005)
    m.rebar_sizes.pop("DB20")  # (its size not in the project)
    r = analyze(m, ["G", "PU"])
    assert any("no bars" in w for w in list(r.am.warnings) + r.cases["G"].warnings + r.cases["PU"].warnings)


def test_more_fibers_change_nothing_much():
    """24 x 24 fibers: the moment at a curvature within 1 % of 800 strips."""
    from structstudio.engine.nonlinear.builder import NonlinearBuilder
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    m = _column()
    am = build_analysis_model(m)
    b = NonlinearBuilder(m, am, Engine(m, am).asm)
    out = []
    for n in (24, 48, 96):
        s = b.member_fiber_section(m.frames["F"], b.asm.frames[0], n)
        k, e = 0.02, 0.0
        for _ in range(100):  # (P = 0)
            q, K = s.set_trial(np.array([e, k, 0.0, 0.0]))
            e -= q[0] / K[0, 0]
        out.append(abs(q[1]) / 1e3)
    M = _strips(0.0, 0.4, 0.4)(0.02)
    assert out[2] == pytest.approx(M, rel=0.02) and out[0] == pytest.approx(out[2], rel=0.01)
