"""Whole-program audit of 2026-12-03, round 2: engine paths (ST-01 - ST-03), definitions (DF01,
DF02), curved surfaces of flat strips (FL01).

* ST-01 tension-only braces (compression limit 0) carried compression in nonlinear static,
  P-Delta and on a P-Delta stiffness: +10.326 / -14.674 kN instead of 25 / 0;
* ST-02 spectrum / modal time history on modes of a P-Delta stiffness recovered the reactions
  with the elastic stiffness: base shear 7.865 instead of M Sa = 1.820 kN;
* ST-03 modal time history left out distributed supports (frame foundations): base FZ 0;
* DF01 Define > Add filled its defaults as kN-m numbers in any units (kN-mm: E 1e6 too big);
* DF02 a combination named like a load case took its results (Live: 0 instead of 100 kN);
* FL01 a vault of flat strips was refused as warped (shared mesh lines of an inclined plane
  were taken in a frame of rounded normal, ~1e-5 m off the strips' edges)."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.engine.kernel import SciPyKernel
from structstudio.model import FIXED, FrameSection, ShellSection
from structstudio.model.base import ModelError

E, I, A, J = 200e6, .00018, .028, .00028


def steel():
    m = Model("QA", "kN m")
    m.add_material("S", E=E, nu=.3, weight_density=0)
    m.add_frame_section(FrameSection("Eq", "S", A=A, I22=I, I33=I, J=J, As2=0, As3=0))
    return m


def member(m, a, b, name=None, **kw):
    return m.add_frame(a, b, "Eq", name=name, type="Beam", auto_end_offsets=False, **kw)


def solve(m, *cases):
    return analyze(m, cases=list(cases), kernel=SciPyKernel())


# --------------------------------------------------------------------------- ST-01
def scaffold(h, gravity=0.0):
    m = steel()
    b0, b1 = m.add_point(0, 0, 0, restraints=FIXED), m.add_point(4, 0, 0, restraints=FIXED)
    t0, t1 = m.add_point(0, 0, 3, restraints=(0, 1, 0, 1, 1, 1)), m.add_point(4, 0, 3, restraints=(0, 1, 0, 1, 1, 1))
    rel = (0, 0, 0, 0, 1, 1)
    for i, j, n in ((b0, t0, "Post-L"), (b1, t1, "Post-R"), (t0, t1, "Ledger"), (b0, t1, "Diag-A"), (b1, t0, "Diag-B")):
        f = member(m, i, j, n, releases_i=rel, releases_j=rel)
        f.mesh_at_intersections = False
        if n.startswith("Diag"):
            f.compression_limit = 0.0
    m.add_load_pattern("W", "Other")
    m.add_point_load(t0, "W", force=(h, 0, 0))
    m.add_load_pattern("Zero", "Other")
    m.add_pdelta_case("Kzero", {"Zero": 1})
    m.add_linear_static_case("Limits", {"W": 1}, nonlinear=True)
    m.add_linear_static_case("LimitsFromPD", {"W": 1}, nonlinear=True, stiffness_from="Kzero")
    m.add_nonlinear_static_case("NL", {"W": 1}, geometric_nonlinearity="None", n_steps=6)
    m.add_nonlinear_static_case("NLPD", {"W": 1}, geometric_nonlinearity="PDelta", n_steps=6)
    m.add_pdelta_case("PD", {"W": 1})
    if gravity:  # a preload (uplift): every brace in tension before the push
        m.add_load_pattern("G", "Other")
        for p in (t0, t1):
            m.add_point_load(p, "G", force=(0, 0, gravity))
        m.add_nonlinear_static_case("NLG", {"G": 1}, geometric_nonlinearity="PDelta", n_steps=2)
        m.add_nonlinear_static_case("NLGW", {"W": 1}, geometric_nonlinearity="PDelta", n_steps=6, initial_case="NLG")
        m.add_pdelta_case("PDG", {"G": 1})
        m.add_linear_static_case("LimitsOnG", {"W": 1}, nonlinear=True, stiffness_from="PDG")
    return m


def brace_forces(r, case):
    return [float(r.frame_forces_at(f, case, [2.5]).forces[0, 0]) for f in ("Diag-A", "Diag-B")]


@pytest.mark.parametrize("h", [20.0, -20.0])
@pytest.mark.parametrize("case", ["Limits", "LimitsFromPD", "NL", "NLPD", "PD"])
def test_st01_tension_only_braces_on_every_path(h, case):
    m = scaffold(h)
    r = solve(m, "Kzero", case)
    expect = [25.0, 0.0] if h > 0 else [0.0, 25.0]
    tol = 2e-4 if "PD" in case and case != "LimitsFromPD" else 1e-9  # P-Delta of the posts: 25.0001
    assert brace_forces(r, case) == pytest.approx(expect, abs=tol * 25 + 1e-9)  # (was +10.326 / -14.674)
    R = np.asarray(r.base_reaction_envelope(case).max)
    assert R[0] == pytest.approx(-h, rel=1e-6)  # the supports take the push


@pytest.mark.parametrize("case", ["NLGW", "LimitsOnG"])
def test_st01_braces_with_an_axial_preload(case):
    m = scaffold(20.0, gravity=2.0)
    r = solve(m, "Kzero", "PDG", "NLG", case)
    assert min(brace_forces(r, "NLG")) > 0.1  # both braces pretensioned by the preload alone
    a, b = brace_forces(r, case)
    assert b == pytest.approx(0.0, abs=1e-9) and a == pytest.approx(25.0, rel=2e-3)  # B slack: A takes the push
    R = np.asarray(r.base_reaction_envelope(case).max)
    assert R[0] == pytest.approx(-20.0, rel=1e-6)


def test_st01_large_displacements_with_limits_say_so():
    m = scaffold(20.0)
    m.add_nonlinear_static_case("LD", {"W": 1}, geometric_nonlinearity="Corotational", n_steps=2)
    with pytest.raises(Exception, match="tension / compression limits"):
        solve(m, "LD")


# --------------------------------------------------------------------------- ST-02
@pytest.mark.parametrize("segments", [1, 8])
@pytest.mark.parametrize("ratio", [-0.8, 0.0, 0.3, 0.8])
def test_st02_spectrum_and_modal_th_on_p_delta_modes_keep_equilibrium(ratio, segments):
    m = steel()
    M, L, Sa = 1.3, 10.0, 1.4
    P = ratio * np.pi ** 2 * E * I / (4 * L * L)
    nodes = [m.add_point(0, 0, L * i / segments, restraints=FIXED if i == 0 else (0, 1, 0, 1, 0, 1),
                         mass=(M if i == segments else 0, 0, 0)) for i in range(segments + 1)]
    for i in range(segments):
        member(m, nodes[i], nodes[i + 1])
    m.add_load_pattern("Axial", "Other")
    m.add_point_load(nodes[-1], "Axial", force=(0, 0, -P))
    m.add_pdelta_case("AxialStiff", {"Axial": 1})
    m.add_modal_case("Modes", max_modes=1, stiffness_from="AxialStiff")
    m.add_spectrum_function("flat", [0, 10], [Sa, Sa], normalized=False)
    m.add_response_spectrum_case("RS", "Modes", [("U1", "flat", 1)])
    dt = .002
    t = np.arange(301) * dt
    m.add_time_history_function("ground", t, np.sin(11 * t), kind="acceleration")
    m.add_time_history_case("ModalTH", [("Acceleration", "UX", "ground", 1)], n_steps=len(t) - 1, dt=dt,
                            damping="None", damping_ratio=0, modal_case="Modes", method="Modal", nonlinear=False,
                            monitor_points=[nodes[-1].name])
    r = solve(m, "AxialStiff", "Modes", "RS", "ModalTH")
    u = r.joint_displacement(nodes[-1].name, "RS")[0]
    br = r.base_reaction_envelope("RS").max
    assert br[0] == pytest.approx(M * Sa, rel=1e-9)  # (0.8 Pcr, 1 piece: was 7.865)
    assert br[4] == pytest.approx(M * Sa * L + P * u, rel=1e-9)  # V L + P u
    T = r.modal_periods("Modes")[0]["Period"]
    om = 2 * np.pi / T
    _, ut = r.time_history("ModalTH", nodes[-1].name, "UX")
    _, B = r.base_reaction_history("ModalTH")
    shear = -M * om ** 2 * ut
    assert np.max(np.abs(B[:, 0] - shear)) <= 1e-9 * np.max(np.abs(shear))
    assert np.max(np.abs(B[:, 4] - (shear * L - P * ut))) <= 1e-9 * np.max(np.abs(shear * L))


# --------------------------------------------------------------------------- ST-03
@pytest.mark.parametrize("x0", [0.0, 7.0])
def test_st03_modal_time_history_reports_the_distributed_support(x0):
    m = steel()
    L, k, M = 6.0, 5000.0, 10.0
    a = m.add_point(x0, 0, 0, restraints=(1, 1, 0, 1, 1, 1), mass=(0, 0, M / 2))
    b = m.add_point(x0 + L, 0, 0, restraints=(1, 1, 0, 1, 1, 1), mass=(0, 0, M / 2))
    m.mass_sources["MsSrc1"].include_vertical = True
    member(m, a, b).foundation = (0, k, 0)
    m.add_load_pattern("Q", "Other")
    for p in (a, b):
        m.add_point_load(p, "Q", force=(0, 0, -5))
    m.add_linear_static_case("static", {"Q": 1})
    m.add_modal_case("Eigen", max_modes=2)
    dt, n = .001, 1000
    tt = np.arange(n + 1) * dt
    m.add_time_history_function("f", tt, np.sin(13 * tt), kind="multiplier")
    opt = dict(n_steps=n, dt=dt, damping="None", damping_ratio=0, modal_case="Eigen", nonlinear=False,
               monitor_points=[a.name, b.name])
    m.add_time_history_case("Direct", [("Load", "Q", "f", 1)], method="DirectIntegration", **opt)
    m.add_time_history_case("Modal", [("Load", "Q", "f", 1)], method="Modal", **opt)
    r = solve(m, "static", "Eigen", "Direct", "Modal")
    assert r.base_reactions("static")[2] == pytest.approx(10.0)
    for case in ("Direct", "Modal"):
        _, u = r.time_history(case, a.name, "UZ")
        _, v = r.time_history(case, b.name, "UZ")
        _, B = r.base_reaction_history(case)
        fz = -k * L * (u + v) / 2
        assert np.max(np.abs(B[:, 2] - fz)) < 1e-9  # (Modal: was 0 at every step)
        my = -(x0 + L / 2) * fz  # about the origin: the support's centre at x0 + L/2
        assert np.max(np.abs(B[:, 4] - my)) < 1e-8
        env = r.base_reaction_envelope(case)
        assert env.max[2] == pytest.approx(fz.max()) and env.min[2] == pytest.approx(fz.min())
    assert r.base_reaction_envelope("Modal").max[2] == pytest.approx(12.245, abs=2e-3)


# --------------------------------------------------------------------------- DF01
@pytest.mark.parametrize("units", ["kN m", "kN mm", "kip ft", "kgf cm", "N mm", "tonf m", "lb in"])
def test_df01_define_add_defaults_are_the_same_material_in_any_units(units):
    from structstudio.app.dialogs import material_factory, shell_section_factory
    m = Model("x", units)
    mat = material_factory("NewConcrete", m)
    m.materials[mat.name] = mat
    s = shell_section_factory("NewSlab", m)
    U = m.units
    # the typical concrete, converted to the model's units (kN-mm: E was 2.5e16).  Models in kgf /
    # tonf get the round ksc values instead (deliberate, Define audit D: 280 ksc, E 253000 ksc,
    # 2400 kgf/m3 - what is typed in those units), the same in kgf-cm and tonf-m
    ksc = U.force in ("kgf", "tonf")
    E, w = (253000 * 98066.5, 2400 * 9.80665) if ksc else (25e9, 24e3)  # Pa, N/m3
    assert mat.E * U.factor("stress") == pytest.approx(E)
    assert mat.weight_density * U.factor("weight_per_volume") == pytest.approx(w)
    assert s.thickness * U.factor("length") == pytest.approx(0.15)
    # a 4 x 4 m slab of it weighs the same in every unit system: 57.6 kN (5760 kgf with ksc values)
    m.shell_sections[s.name] = s
    Lm = 1.0 / U.factor("length")
    a = m.add_area([(0, 0, 0), (4 * Lm, 0, 0), (4 * Lm, 4 * Lm, 0), (0, 4 * Lm, 0)], s.name)
    a.mesh_divisions = (1, 1)
    for p in m.points.values():
        p.restraints = FIXED
    m.add_load_pattern("SW", "Dead", self_weight_multiplier=1.0)
    m.add_linear_static_case("SW", {"SW": 1})
    r = solve(m, "SW")
    assert r.base_reaction_envelope("SW").max[2] * U.factor("force") / 1000 == pytest.approx(16 * 0.15 * w / 1000)


# --------------------------------------------------------------------------- DF02
def _live_model():
    m = steel()
    a, b = m.add_point(0, 0, 0, restraints=FIXED), m.add_point(0, 0, 3)
    member(m, a, b)
    m.add_load_pattern("Dead", "Dead", self_weight_multiplier=0)
    m.add_load_pattern("Live", "Live")
    m.add_linear_static_case("Dead", {"Dead": 1})
    m.add_linear_static_case("Live", {"Live": 1})
    m.add_point_load(b.name, "Live", force=(0, 0, -100))
    return m


def test_df02_a_combination_cannot_take_a_load_case_name():
    m = _live_model()
    with pytest.raises(ModelError, match="is a load case"):
        m.add_combination("Live", {"Dead": 1})
    m.add_combination("C1", {"Dead": 1})
    with pytest.raises(ModelError, match="is a load combination"):
        m.add_linear_static_case("C1", {"Live": 1})
    r = solve(m, "Dead", "Live")
    assert r.base_reactions("Live")[2] == pytest.approx(100.0) and r.base_reactions("C1")[2] == pytest.approx(0.0)


def test_df02_an_old_file_with_the_clash_is_named_before_any_result(tmp_path):
    m = _live_model()
    m.add_combination("C1", {"Dead": 1})
    d = m.to_dict()
    d["load_combinations"]["Live"] = dict(d["load_combinations"]["C1"], name="Live")
    m2 = Model.from_dict(d)
    errs = [e for e in m2.validate() if e.code == "CASE_COMBO_SAME_NAME"]
    assert len(errs) == 1 and "'Live'" in errs[0].message
    with pytest.raises(Exception, match="both a load case and a load combination"):
        solve(m2, "Live")


def test_df02_define_dialog_refuses_the_clash():
    from structstudio.app.commands import checked_edit
    from structstudio.app.document import Document
    from structstudio.model.loads import LoadCombination
    m = _live_model()
    doc = Document(m)

    def add(model):
        c = LoadCombination("Live")
        c.add("Dead", 1.0)
        model.load_combinations["Live"] = c
    with pytest.raises(ModelError, match="both a load case and a load combination"):
        checked_edit(doc, add)
    assert "Live" not in doc.model.load_combinations


# --------------------------------------------------------------------------- FL01
def vault(n):
    m = Model("Vault", "kN m")
    m.add_material("C", E=25e6, nu=.2, weight_density=0)
    m.add_shell_section(ShellSection("S", "C", thickness=.15))
    m.add_load_pattern("Q", "Other")
    m.add_linear_static_case("Q")
    pts = [[(5 * math.cos(math.pi * i / n), j, 5 * math.sin(math.pi * i / n)) for j in (0, 3)] for i in range(n + 1)]
    load = 0.0
    for i in range(n):
        a = m.add_area([*pts[i], pts[i + 1][1], pts[i + 1][0]], "S", type="Ramp")
        m.add_area_load(a.name, "Q", 2, "Gravity")
        load += 2 * 3 * math.dist(pts[i][0], pts[i + 1][0])
    for p in m.points.values():
        if abs(p.z) < 1e-9:
            p.restraints = FIXED
    return m, load


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("size", [None, 0.5, 1.0, 2.0])
def test_fl01_a_vault_of_flat_strips_is_analysed(n, size):
    from structstudio.mesh.mesher import MeshOptions
    m, load = vault(n)
    mo = MeshOptions(floor_max_size=size, wall_max_size=size) if size else None
    r = analyze(m, ["Q"], kernel=SciPyKernel(), mesh_options=mo)  # (was: "the mesh of W4 is warped")
    assert r.base_reactions("Q")[2] == pytest.approx(load, rel=1e-9)


def test_fl01_a_really_warped_panel_is_still_refused():
    m = Model("W", "kN m")
    m.add_material("C", E=25e6, nu=.2, weight_density=0)
    m.add_shell_section(ShellSection("S", "C", thickness=.15))
    m.add_load_pattern("Q", "Other")
    m.add_linear_static_case("Q")
    a = m.add_area([(0, 0, 0), (2, 0, 0), (2, 2, 0.05), (0, 2, 0)], "S", type="Ramp")
    m.add_area_load(a.name, "Q", 2, "Gravity")
    for p in m.points.values():
        p.restraints = FIXED
    with pytest.raises(Exception, match="warp"):
        analyze(m, ["Q"], kernel=SciPyKernel())
