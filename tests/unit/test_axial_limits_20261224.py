"""24 Dec 2026 (Codex's Windows retest, D2): a member at its tension / compression limit pushed on at a held displacement.

It stopped as soon as a step began at the limit: the solver found the load from the inverse of the stiffness, and a member that takes
no more has none.  Answers of their own: N = E A u / L up to the limit, the limit beyond it, the same way back (the limits are
nonlinear and elastic: no movement stays)."""
import numpy as np
import pytest

from structstudio import analyze
from structstudio.model import FrameSection, Model
from test_fiber_with_hinges_20261224 import column, flat

K = 25e6 * 0.16 / 6.0  # (kN/m: 400 x 400, 6 m, 25 GPa - 0.15 mm to 100 kN)
STEPS = (1, 2, 5, 10, 20, 50)
UNITS = {"kN m": (1.0, 1.0), "kN mm": (1e3, 1.0), "N mm": (1e3, 1e3), "tonf m": (1.0, 1.0 / 9.80665)}


def law(u, up=100.0, down=50.0):
    return np.clip(K * np.asarray(u), -down, up)


def bar(units="kN m", parts=1, n=10, target=0.005, limits=(100.0, 50.0), control="Displacement", load=1.0, back=None, geometric="None"):
    fL, fF = UNITS[units]
    m = Model("bar", units)
    m.add_material("C", E=25e6 * fF / fL ** 2, nu=0.2)
    I = 0.4 ** 4 / 12 * fL ** 4
    m.add_frame_section(FrameSection.general("S", "C", A=0.16 * fL ** 2, I33=I, I22=I, J=2 * I))
    p = [m.add_point(0, 0, 6.0 * fL * i / parts, restraints=[True] * 6 if i == 0 else None) for i in range(parts + 1)]
    for i in range(parts):
        f = m.add_frame(p[i], p[i + 1], "S", name=f"F{i}")
        f.tension_limit, f.compression_limit = (None if x is None else x * fF for x in limits)
    m.add_load_pattern("P", "Other", 0.0)
    m.add_point_load(p[-1], "P", force=(0, 0, load * fF))
    kw = dict(control=control, monitored_point=p[-1].name, monitored_dof="UZ", geometric_nonlinearity=geometric, n_steps=n)
    m.add_nonlinear_static_case("PU", {"P": 1.0}, target_displacement=target * fL, **kw)
    if back is not None:
        m.add_nonlinear_static_case("PB", {"P": 1.0}, target_displacement=back * fL, initial_case="PU", **kw)
    return m


def curve(r, case="PU"):
    fL, fF = UNITS[f"{r.U.force} {r.U.length}"]
    c = r.pushover_curve(case, "UZ")
    return np.array([q["Displacement"] for q in c]) / fL, np.array([q["BaseForce"] for q in c]) / fF


def whole(r, case, target):
    """Ran to its end, in balance, and every point of the curve on the member's law."""
    h = r.cases[case].history
    u, V = curve(r, case)
    assert h["failed"] is None and u[-1] == pytest.approx(target, rel=1e-9, abs=1e-12) and h["unbalance"] < 1e-6
    assert np.isfinite(V).all() and np.abs(V - law(u))[1:].max() < 1e-4
    return u, V


@pytest.mark.parametrize("n", STEPS)
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("hinges", ((), ("M3",), ("V2",), ("M3", "V2")), ids=lambda h: "+".join(h) or "none")
def test_goes_to_the_target_at_the_limit(hinges, sign, n):
    m = column(None, [(flat(d, d, {"M3": 30.0, "V2": 5.0}[d]), 0.0) for d in hinges], P=0.0, tension_limit=100.0, compression_limit=50.0)
    next(q for q in m.points["Z"].loads if q.pattern == "LAT").force = (0, 0, 1.0)
    c = m.load_cases["PU"]
    c.monitored_dof, c.target_displacement, c.n_steps = "UZ", sign * 0.005, n
    r = analyze(m, ["G", "PU"])
    _u, V = whole(r, "PU", sign * 0.005)
    assert V[-1] == pytest.approx(100.0 if sign > 0 else -50.0, rel=1e-6)
    assert not any("stopped" in w for w in r.cases["PU"].warnings)


@pytest.mark.parametrize("n", (1, 10))
def test_there_and_back_and_to_the_other_side(n):
    for back in (-0.005, 0.0):
        r = analyze(bar(n=n, back=back), ["PU", "PB"])
        whole(r, "PU", 0.005)
        _u, V = whole(r, "PB", back)
        assert V[-1] == pytest.approx(-50.0 if back else 0.0, abs=1e-4)


@pytest.mark.parametrize("units", UNITS)
def test_in_every_units(units):
    r = analyze(bar(units), ["PU"])
    assert whole(r, "PU", 0.005)[1][-1] == pytest.approx(100.0, rel=1e-6)


@pytest.mark.parametrize("parts", (2, 5))
def test_members_in_line_all_at_their_limit(parts):
    """The force is one and the same; how the movement is shared is not - told."""
    r = analyze(bar(parts=parts), ["PU"])
    assert whole(r, "PU", 0.005)[1][-1] == pytest.approx(100.0, rel=1e-6)
    assert any("not unique" in w for w in r.cases["PU"].warnings)


def test_with_p_delta():
    whole(analyze(bar(geometric="P-Delta"), ["PU"]), "PU", 0.005)


@pytest.mark.parametrize("load,limit", ((150.0, 100.0), (-60.0, 50.0)))
def test_more_load_than_it_takes_is_still_refused(load, limit):
    """Under load control there is no answer past the limit: stopped there, with the reason."""
    r = analyze(bar(control="Load", load=load), ["PU"])
    h = r.cases["PU"].history
    assert h["failure"]["cause"] == "axial limit" and "F0 at the tension / compression limit" in h["failed"]
    assert abs(curve(r)[1][-1]) == pytest.approx(limit, rel=1e-3) and abs(h["steps"][-1]["lambda"] * load) <= limit * (1 + 1e-6)


def test_load_control_below_the_limit():
    r = analyze(bar(control="Load", load=99.0), ["PU"])
    assert r.cases["PU"].history["failed"] is None and curve(r)[0][-1] == pytest.approx(99.0 / K, rel=1e-9)


def test_a_structure_that_nothing_holds_is_still_told():
    m = bar()
    m.frames["F0"].releases_j = (True,) * 3 + (False,) * 3  # (its top is held by nothing)
    with pytest.raises(Exception) as e:
        analyze(m, ["PU"])
    assert "moves without resistance" in str(e.value)


def test_no_tension_at_all():
    r = analyze(bar(limits=(0.0, None)), ["PU"])
    u, V = curve(r)
    assert r.cases["PU"].history["failed"] is None and u[-1] == pytest.approx(0.005) and np.abs(V).max() < 1e-9
    assert not any("peak capacity" in w for w in r.cases["PU"].warnings)
