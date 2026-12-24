"""24 Dec 2026 (Codex's Frame Hinge report, P1 item 3): where a hinge yields and where it loses its strength is found from how far
it has come, not by halving the step - the same capacity whatever the number of steps.

Answers of their own: two uprights joined by a tie.  Upright K = 3 EI / L3 = 4000 kN/m.  The first one's hinge yields at My = 60 kN m,
at the head's movement My / (K L) + My L / kh (the hinge's own first stiffness kh) - and the second's head has moved that and the
tie's shortening more.  Work = the area under 2 K u up to there and K u after it."""
import numpy as np
import pytest

import test_hinge_solver_retest_20261223 as T
from structstudio import analyze
from structstudio.engine.nonlinear import analysis as A
from structstudio.model import FrameSection, Model
from structstudio.model.nonlinear import HingeProperty

K, L, MY = T.T.K, T.L, 60.0
FY = MY / L  # (20 kN: what the first one carries at its strength)
KH = 1000.0 * 6.0 * T.EI / L  # (rigid_factor x 6 EI / L)
UY = FY / K + MY / KH * L + FY / (200e6 * 1.0 / 4.0)  # (its bending, the hinge's first stiffness, the tie's shortening)
STEPS = (1, 2, 7, 10, 100, 1000)
TOL = 3e-5  # (the drop is found to 1e-5 of its deformation)


def _peak(m, case="PU"):
    r = analyze(m, [case])
    u, V = T._curve(r, case)
    return r, u, V


@pytest.mark.parametrize("n", STEPS)
def test_peak_and_work_do_not_depend_on_the_steps(n):
    r, u, V = _peak(T._pair(True, target=0.008, n=n))
    assert r.cases["PU"].history["failed"] is None
    k = int(np.argmax(V))
    assert u[k] == pytest.approx(UY, rel=TOL) and V[k] == pytest.approx(FY + K * UY, rel=TOL)
    assert V[k] == pytest.approx(40.0, rel=4e-4)  # (rigid until it yields, no shortening of the tie)
    assert V[-1] == pytest.approx(K * 0.008, rel=1e-4)
    work = 0.5 * (FY + K * UY) * UY + 0.5 * K * (0.008 ** 2 - UY ** 2)
    assert np.trapezoid(V, u) == pytest.approx(work, rel=1e-4)


@pytest.mark.parametrize("n", (1, 10, 100))
@pytest.mark.parametrize("hysteresis", ("Isotropic", "Kinematic", "Takeda", "Pivot", "Concrete", "Degrading", "Elastic", "BRB Hardening"))
def test_every_hysteresis_drops_where_its_curve_says(hysteresis, n):
    """To C at 0.0005 rad past yield, down to 0.2 there; and a drop at the yield point itself (Takeda, Isotropic and Pivot let go of
    it before they had come to it: 36 kN; Concrete and Elastic held on to the end of the step: 52 kN)."""
    for pts, a in (([(0, 1), (0.0005, 1), (0.0005, 0.2), (0.05, 0.2)], 0.0005), ([(0, 1), (0, 0.2), (0.05, 0.2)], 0.0)):
        if hysteresis == "Concrete" and a == 0.0:
            continue  # (not a curve for it: refused before the run)
        m = T._pair(True, target=0.008, n=n)
        m.hinge_properties["H"] = HingeProperty("H", "M3", pts, force_sf=MY, hysteresis=hysteresis, acceptance=(0.0005, 0.001, 0.002))
        r, u, V = _peak(m)
        at = UY + a * L
        k = int(np.argmax(V))
        assert u[k] == pytest.approx(at, rel=1e-4) and V[k] == pytest.approx(FY + K * at, rel=1e-4)
        assert V[-1] == pytest.approx(0.2 * FY + K * 0.008, rel=1e-4)


@pytest.mark.parametrize("n", (1, 10, 100))
def test_a_drop_followed_by_arc_length(n, monkeypatch):
    """Where the solver goes on by the length of the path (displacement control having failed), the hinge does not hold on either."""
    def by_length(self, c, du):
        u0, s = self.dom.u.copy(), float(c @ self.dom.u)
        if getattr(self, "_last_du", None) is None:
            d = A._Factor(self.dom.resisting(u0)[1]).solve(self.ref_load())
            self._last_du = d * du / float(c @ d)
        return self._arc_until(c, s + du, u0)
    monkeypatch.setattr(A.StaticAnalysis, "disp_step", by_length)
    r, u, V = _peak(T._pair(True, target=0.008, n=n))
    assert r.cases["PU"].history["failed"] is None
    assert V.max() == pytest.approx(FY + K * UY, rel=TOL) and V[-1] == pytest.approx(K * 0.008, rel=1e-4)


@pytest.mark.parametrize("n", (1, 10, 100))
def test_load_control_comes_to_the_same_drop(n):
    """60 kN put on: at 40 kN the first lets go, the second carries all of it: u = P / K."""
    m = T._pair(True, target=0.008, n=n)
    m.add_nonlinear_static_case("PL", {"P": 60.0}, n_steps=n, control="Load", monitored_point=m.frames["C2"].point_j,
                                monitored_dof="UX", geometric_nonlinearity="None")
    r, u, V = _peak(m, "PL")
    k = int(np.argmin(np.abs(u - r.cases["PL"].history["events"][0]["control"])))
    assert V[k] == pytest.approx(FY + K * UY, rel=1e-4) and u[k] == pytest.approx(UY, rel=1e-4)
    assert u[-1] == pytest.approx(60.0 / K, rel=1e-4)


# -------------------------------------------------------------------------------------------------- frames
H, B, IC, IB, MC, MB = 3.5, 6.0, 2e-4, 3e-4, 320.0, 260.0


def _frame(stories, bays, n, target, brittle=True):
    m = Model("f", "kN m")
    m.add_material("S", E=200e6, nu=0.3)
    m.add_frame_section(FrameSection.general("C", "S", A=0.02, I33=IC, I22=IC, J=IC))
    m.add_frame_section(FrameSection.general("B", "S", A=0.02, I33=IB, I22=IB, J=IB))
    p = {(i, k): m.add_point(B * i, 0, H * k, restraints=[True] * 6 if k == 0 else [False, True, False, True, False, True])
         for i in range(bays + 1) for k in range(stories + 1)}
    pts = [(0, 1.0), (0.02, 1.1), (0.02, 0.2), (0.05, 0.2)] if brittle else [(0, 1.0), (0.2, 1.0)]
    m.add_hinge_property(HingeProperty("HC", "M3", pts, force_sf=MC, acceptance=(0.005, 0.01, 0.02)))
    m.add_hinge_property(HingeProperty("HB", "M3", pts, force_sf=MB, acceptance=(0.005, 0.01, 0.02)))
    m.add_load_pattern("E", "Other", 0.0)
    for (i, k), q in p.items():
        if k:
            m.add_point_load(q, "E", force=(k / stories, 0, 0))
            for name, a, s, h in ((f"C{i}{k}", p[i, k - 1], "C", "HC"),) + (((f"B{i}{k}", p[i - 1, k], "B", "HB"),) if i else ()):
                m.add_frame(a, q, s, name=name)
                for x in (0, 1):
                    m.assign_hinge(name, h, x)
    m.add_nonlinear_static_case("PU", {"E": 1.0}, target_displacement=target, n_steps=n, control="Displacement",
                                monitored_point=p[0, stories].name, monitored_dof="UX", geometric_nonlinearity="None")
    return m


def test_a_frame_that_loses_many_hinges():
    """Four stories, three bays: the peak and its place the same with 5 steps and with 50."""
    got = []
    for n in (5, 50):
        _r, u, V = _peak(_frame(4, 3, n, 0.4))
        got.append((V.max(), u[int(np.argmax(V))]))
    assert got[0] == pytest.approx(got[1], rel=1e-5)


@pytest.mark.parametrize("n", (1, 5, 40))
def test_first_yield_of_a_portal(n):
    """Fixed feet: the moment at a foot is (P H / 2) (3 k + 1) / (6 k + 1), k = (Ib / B) / (Ic / H) (no shortening of the members);
    it yields first (at the head 3 k / (6 k + 1), the beam's hinge 260 of 320).  Then the plastic load 2 (Mc + Mb) / H."""
    k = (IB / B) / (IC / H)
    P = 2.0 * MC / H * (6 * k + 1) / (3 * k + 1)
    assert MC / ((3 * k + 1) / (6 * k + 1)) < MB / (3 * k / (6 * k + 1))
    r, u, V = _peak(_frame(1, 1, n, 0.12, brittle=False))
    e = r.cases["PU"].history["events"][0]
    assert e["kind"] == "first yield" and {h["frame"] for h in e["hinges"]} <= {"C01", "C11"} and all(h["end"] == "I" for h in e["hinges"])
    assert -e["base_reaction"][0] / 1e3 == pytest.approx(P, rel=2e-3)
    assert V[-1] == pytest.approx(2.0 * (MC + MB) / H, rel=2e-3)
    from structstudio.results.nonlinear_summary import summary
    rows = {name: (value, unit) for _g, name, value, unit in summary(r, "PU")}
    assert rows["- base force"][0] == pytest.approx(P, rel=2e-3) and rows["First yield, hinge"][0].startswith("C")
    assert rows["- UX of " + r.cases["PU"].history["monitored_point"]][0] == pytest.approx(e["control"], rel=1e-9)


def test_first_yield_is_told_once_and_not_again_in_the_next_case():
    r = analyze(T._pair(True, back=-0.02), ["PU", "PB"])
    assert [e["kind"] for e in r.cases["PU"].history["events"]] == ["first yield"]
    assert r.cases["PB"].history["events"] == [{"kind": "first yield", "before": True}]


@pytest.mark.parametrize("n", (1, 10, 100))
def test_interacting_hinge_that_loses_its_strength(n):
    """P-M2-M3, force controlled, no axial force: the same peak whatever the steps."""
    m = T._pair(True, target=0.008, n=n)
    box = [[(-2000.0, 0.0, 0.0), (0.0, 80.0 * c, 80.0 * s), (2000.0, 0.0, 0.0)] for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    m.hinge_properties["H"] = HingeProperty("H", "M2-M3", [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
                                            pm_user_surface=box, par={"P_fixed": 0.0}, behavior="brittle", max_force_ratio=0.75,
                                            lose_at_max=True, acceptance=(0.5, 0.8, 1.0))  # (0.75 of 80 = 60 kN m)
    r, u, V = _peak(m)
    assert r.cases["PU"].history["failed"] is None
    assert V.max() == pytest.approx(FY + K * UY, rel=2e-4) and V[-1] == pytest.approx(K * 0.008, rel=1e-3)


def test_files_of_before_are_told_which_hinges():
    m = T._pair(True)
    for name, rule, pts in (("A", "Takeda", [(0, 1), (0, 0.2)]), ("B", "Takeda", [(0, 1), (0.01, 1), (0.01, 0.2)]),
                            ("C", "Concrete", [(0, 1), (0.01, 1), (0.01, 0.2)]), ("D", "Elastic", [(0, 1), (0.01, 1.1)])):
        m.add_hinge_property(HingeProperty(name, "M3", pts, force_sf=MY, hysteresis=rule))
        m.assign_hinge("C2", name, 0.5)
    m.hinge_properties["D"].drop_after_e = False
    d = m.to_dict()
    assert Model.from_dict(d).older_hinges == []
    said = [x for x in Model.from_dict({**d, "schema_version": "2.20"}).older_hinges if "too early or too late" in x]
    assert said == ["Pushovers lost these hinges' strength too early or too late in earlier versions - run the analysis again: A, C"]


def test_an_interacting_hinge_falls_to_no_strength_without_halving():
    """A limited fall (0.1 x 4 E I / L) to nothing: near its end the hinge's state was refused for its round-off, and the step halved
    down to 1/64.  The answer, the line of the fall, in test_hinge_define_gaps_20261223."""
    from test_hinge_define_gaps_20261223 import _box, _model
    p = HingeProperty("H", "P-M3", [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User", behavior="brittle",
                      pm_user_surface=_box(1e6, 60.0), max_force_ratio=1.0, lose_at_max=True, acceptance=(0.5, 0.8, 1.0))
    m = _model(prop=p, dof="M3", geometric="None", target=0.3)
    m.frames["F"].hinge_no_drop, m.frames["F"].hinge_negative_stiffness = False, 0.1
    h = analyze(m, ["PU"]).cases["PU"].history
    assert h["failed"] is None and h["halvings"] <= 2 and h["arc_steps"] == 0
