"""Codex QA report Recheck-1853 (12 Dec 2026), R01 and R02.

R01  The picture of an Envelope of cases drew one curve through the two ends of a member, each
     end with the displacement of the item that moves it most: with the ends governed by
     different items the middle of the beam read 0 mm where both items move it 9.5 mm.
R02  story_drift_history (and the default demand of the IDA, seismic.ida.peak_story_drift)
     took the peak of the saved steps only: 0.000297 / 0.000118 / 0 for save_every 1 / 7 / 32."""
import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.app.templates import new_building
from structstudio.model import FIXED, FrameSection
from structstudio.model.objects import GroundDisplacement


def opposed_beam(extra=None):
    m = Model("Opposed settlements", "kN m")
    m.add_material("C", E=28e6, nu=0.2, weight_density=0)
    m.add_frame_section(FrameSection.rectangular("R", "C", 0.5, 0.3))
    m.add_point(0, 0, 0, name="L", restraints=FIXED)
    m.add_point(6, 0, 0, name="R", restraints=(False, True, True, True, True, True))
    m.add_frame("L", "R", "R", name="B", type="Beam", auto_end_offsets=False, cardinal_point=10)
    for c, z in [("A", (0.010, 0.009)), ("B", (-0.009, -0.010))] + list(extra or []):
        m.add_load_pattern(c, "Other", self_weight_multiplier=0)
        m.add_linear_static_case(c, {c: 1.0})
        for name, dz in zip(("L", "R"), z):
            m.points[name].ground_displacements.append(GroundDisplacement(c, (0, 0, dz)))
    m.add_combination("Both", {"A": 1, "B": 1}, type="Envelope")
    return m


def line_of(m, r, case, extruded=False):
    """(x, z in mm, the colour's value in mm) of the stations of the picture's line."""
    pytest.importorskip("vtk")
    from structstudio.app import scene
    actors, scale = scene.build_deformed_mesh_actors(m, r, case, extruded=extruded)
    poly = actors[0].GetMapper().GetInput()
    sc = poly.GetPointData().GetScalars()
    return np.array([[poly.GetPoint(k)[0], poly.GetPoint(k)[2] * 1000 / scale, sc.GetTuple1(k)]
                     for k in range(poly.GetNumberOfPoints())])


def test_r01_every_station_of_an_envelope_is_of_one_item():
    m = opposed_beam()
    r = analyze(m)
    a, b, both = (line_of(m, r, c) for c in ("A", "B", "Both"))
    t = a[:, 0] / 6
    shape = 10 - (3 * t * t - 2 * t ** 3)  # (ends held against rotation: Hermite, mm)
    assert a[:, 1] == pytest.approx(shape, abs=1e-3) and b[:, 1] == pytest.approx(shape - 19, abs=1e-3)
    assert len(both) == 11 and both[:, 0] == pytest.approx(a[:, 0])
    want = np.maximum(a[:, 2], b[:, 2])
    assert both[:, 2] == pytest.approx(want, abs=1e-6)  # (9 of the 11 stations were wrong)
    mid = len(both) // 2
    assert both[mid, 2] == pytest.approx(9.5, abs=1e-6) and abs(both[mid, 1]) == pytest.approx(9.5, abs=1e-6)
    # the shape drawn at a station is the governing item's: A where A moves it more, else B
    assert both[:, 1] == pytest.approx(np.where(a[:, 2] >= b[:, 2], a[:, 1], b[:, 1]), abs=1e-6)
    assert both[[0, -1], 1] == pytest.approx([10.0, -10.0], abs=1e-6)  # (the joints as before)


def test_r01_the_picture_with_real_sections_and_an_envelope_of_envelopes():
    m = opposed_beam(extra=[("C", (0.004, 0.012))])
    m.add_combination("Inner", {"B": 1, "C": 1}, type="Envelope")
    m.add_combination("Outer", {"A": 1, "Inner": 0.5}, type="Envelope")
    r = analyze(m)
    a, b, c, outer = (line_of(m, r, n) for n in ("A", "B", "C", "Outer"))
    want = np.maximum.reduce([a[:, 2], 0.5 * b[:, 2], 0.5 * c[:, 2]])
    assert outer[:, 2] == pytest.approx(want, abs=1e-6)
    # with real sections: the colours of the swept section are the same stations' values
    pytest.importorskip("vtk")
    from structstudio.app import scene
    actors, _scale = scene.build_deformed_mesh_actors(m, r, "Both", extruded=True)
    sc = actors[0].GetMapper().GetInput().GetPointData().GetScalars()
    vals = np.array([sc.GetTuple1(k) for k in range(sc.GetNumberOfTuples())])
    a, b = line_of(m, r, "A"), line_of(m, r, "B")
    assert vals.min() == pytest.approx(np.maximum(a[:, 2], b[:, 2]).min(), abs=1e-6)  # (9.5 at midspan, not 0)
    assert vals.max() == pytest.approx(10.0, abs=1e-6)


def test_r01_a_single_case_and_a_sum_are_drawn_as_before():
    m = opposed_beam()
    m.add_combination("Sum", {"A": 1, "B": 1})
    r = analyze(m)
    a, b, s = (line_of(m, r, c) for c in ("A", "B", "Sum"))
    assert s[:, 1] == pytest.approx(a[:, 1] + b[:, 1], abs=1e-6)


def pulse(every: int, n: int = 31, method="DirectIntegration", nonlinear=False):
    m = new_building(x_spacings=(4,), y_spacings=(4,), story_heights=(3.0,), grid_only=False)
    m.load_combinations.clear()
    m.load_cases.clear()
    m.add_load_pattern("P", "Other", self_weight_multiplier=0)
    for p in m.points.values():
        if p.z == 3:
            m.add_point_load(p, "P", force=(15, 0, 0))
    dt = 0.013
    t = np.arange(n + 1) * dt
    m.add_time_history_function("Pulse", t, np.sin(2 * np.pi * t / 0.182) * np.exp(-3 * t), kind="multiplier")
    m.add_time_history_case("H", [("Load", "P", "Pulse", 1.0)], method=method, nonlinear=nonlinear, dt=dt, n_steps=n,
                            damping="None", damping_ratio=0.0, geometric_nonlinearity="None", save_every=every)
    return m


@pytest.fixture(scope="module")
def every_step():
    r = analyze(pulse(1))
    h = r.cases["H"].history
    master = next(c.master for c in r.am.constraints if c.story == "Story1")
    u = np.asarray(h["displacements"])[:, h["monitor_nodes"].index(master), 0]
    return float(np.max(np.abs(u)) / 3.0)


@pytest.mark.parametrize("every", [1, 7, 32])
def test_r02_the_peak_story_drift_is_of_every_step_whatever_is_saved(every, every_step):
    from structstudio.seismic.ida import peak_story_drift
    r = analyze(pulse(every))
    rows = r.story_drift_history("H")
    x = next(row for row in rows if row["Direction"] == "X")
    assert len(r.cases["H"].history["time"]) == {1: 32, 7: 5, 32: 1}[every]
    assert x["MaxDrift"] == pytest.approx(every_step, rel=1e-12) and every_step == pytest.approx(0.000297263, rel=1e-5)
    assert all(row["Steps"] == "all" for row in rows)
    assert peak_story_drift(r, "H") == pytest.approx(every_step, rel=1e-12)
    # the point-based story drifts (every step too) say the same for this symmetric floor
    sd = max(abs(float(d["Drift"])) for d in r.story_drifts("H") if d.get("Direction", "X") == "X")
    assert sd == pytest.approx(every_step, rel=1e-6)


def test_r02_results_without_the_every_step_peaks_are_not_taken_for_the_peak():
    """Results of an earlier version, saved every few steps: the table says "saved", and the
    IDA does not measure its demand from them."""
    from structstudio.seismic.ida import EdpNotAvailable, peak_story_drift
    r = analyze(pulse(7))
    del r.cases["H"].history["envelope"]["master_drift"]
    rows = r.story_drift_history("H")
    assert all(row["Steps"] == "saved" for row in rows)
    assert next(row for row in rows if row["Direction"] == "X")["MaxDrift"] == pytest.approx(0.000117967, rel=1e-5)
    with pytest.raises(EdpNotAvailable):
        peak_story_drift(r, "H")
    full = analyze(pulse(1))
    del full.cases["H"].history["envelope"]["master_drift"]
    assert all(row["Steps"] == "all" for row in full.story_drift_history("H"))  # (every step was saved)


@pytest.mark.parametrize("extruded", [False, True])
def test_r01_never_bridge_opposite_events_in_the_rendered_cells(extruded):
    vtk = pytest.importorskip("vtk")
    from structstudio.app import scene
    m = opposed_beam()
    actors, scale = scene.build_deformed_mesh_actors(m, analyze(m), "Both", extruded=extruded)
    spans = []
    for actor in actors:
        if not isinstance(actor, vtk.vtkActor):
            continue
        poly = actor.GetMapper().GetInput()
        for k in range(poly.GetNumberOfCells()):
            cell = poly.GetCell(k)
            pts = [poly.GetPoint(cell.GetPointId(j)) for j in range(cell.GetNumberOfPoints())]
            zs = [p[2] for p in pts]
            # The cardinal point offsets a 0.5 m section. Its top and bottom may
            # straddle zero. No real face can span more than its full depth plus
            # the largest *single-event* end-to-end movement (1 mm, scaled).
            assert max(zs) - min(zs) <= (0.5 if extruded else 0.) + 0.001 * scale + 1e-6
            xs = [p[0] for p in pts]
            spans.append((min(xs), max(xs)))
    assert spans
    x = 0.
    for a, b in sorted(spans):
        assert a <= x + 1e-6
        x = max(x, b)
    assert x == pytest.approx(6.)
