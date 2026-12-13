"""The force caption covers the displayed stations, including unlabelled values."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

vtk = pytest.importorskip("vtk")

from structstudio import Model, analyze
from structstudio.app import scene
from structstudio.model import FIXED, FrameSection


@pytest.fixture(scope="module")
def cantilevers():
    m = Model("Caption", "kN m")
    m.add_material("S", E=200e6, nu=.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection.general("R", "S", A=.018, I33=.0002, I22=.0002, J=.0003))
    m.add_load_pattern("P", "Live")
    for name, y, length in (("Long", 0., 3.), ("Short", 2., 1.5)):
        m.add_point(0, y, 0, name=name + "A", restraints=FIXED)
        m.add_point(length, y, 0, name=name + "B")
        m.add_frame(name + "A", name + "B", "R", name=name, type="Beam")
        m.add_point_load(name + "B", "P", force=(0., 0., -10.))
    m.add_linear_static_case("P")
    m.add_linear_static_case("Up", {"P": -2.})
    m.add_linear_static_case("Half", {"P": .5})
    m.add_combination("Both", {"P": 1., "Up": 1.}, type="Envelope")
    m.add_combination("Down", {"P": 1., "Half": 1.}, type="Envelope")
    return m, analyze(m)


def caption(actors):
    text, = [a.GetInput() for a in actors if isinstance(a, vtk.vtkTextActor)]
    parts = text.replace(",", ".").split()
    return float(parts[parts.index("max") + 1]), float(parts[parts.index("min") + 1])


@pytest.mark.parametrize("case,frames,expected", [
    ("P", None, (0, -30)), ("Up", None, (60, 0)),
    ("P", {"Short"}, (0, -15)), ("Down", None, (0, -30)),
    ("Both", {"Short"}, (30, -15)), ("Both", None, (60, -30)),
])
def test_pf_cantilever_caption_includes_the_free_end(cantilevers, case, frames, expected):
    # With only P at the tip, the end moments are -P L and zero.
    m, results = cantilevers
    actors, _ = scene.build_diagram_actors(m, results, case, "M3", frames=frames)
    assert caption(actors) == expected


@pytest.mark.parametrize("high,low,expected", [
    ([2, 80, 100], None, (100, 2)),   # The left label is smaller than 10% of the largest.
    ([2, 1, 100], None, (100, 1)),    # The minimum is interior and positive.
    ([-8, -2, -50], [-30, -7, -60], (-2, -60)),
    ([20, 7, 50], [10, 2, 30], (50, 2)),
    ([0, 0, 0], None, (0, 0)),
])
def test_pf_station_extrema_are_independent_of_label_selection(cantilevers, high, low, expected):
    m, real = cantilevers

    def values(data):
        forces = np.zeros((3, 6))
        forces[:, 1] = data
        return forces

    stations = SimpleNamespace(station=[0., 1.5, 3.], forces=values(high),
                               forces_min=None if low is None else values(low))
    results = SimpleNamespace(am=real.am, frame_forces=lambda name, case: stations)
    actors, scale = scene.build_diagram_actors(m, results, "P", "V2", frames={"Long"})
    assert caption(actors) == expected
    unlabelled, same = scene.build_diagram_actors(m, results, "P", "V2", frames={"Long"}, labels=False)
    assert same == scale and not any(isinstance(a, vtk.vtkTextActor) for a in unlabelled)


def test_pf_labels_still_omit_zero_and_use_geometry_for_merging(cantilevers):
    m, results = cantilevers
    with patch.object(scene, "merge_same_labels", wraps=scene.merge_same_labels) as merge:
        scene.build_diagram_actors(m, results, "P", "M3")
    _, texts, _, tolerance = merge.call_args.args
    assert sorted(float(t.replace(",", ".")) for t in texts) == [-30., -15.]
    assert tolerance == pytest.approx(scene.model_extent(m) * 1e-6)


@pytest.mark.parametrize("width,dpi", [(498, 72), (335, 96), (800, 144), (1450, 72)])
def test_pj_legend_title_has_room_in_a_split_view_and_restores_position(width, dpi):
    bar = scene.legend_bar(vtk.vtkLookupTable(), "Displacement\n(mm)", 0., 2.4, .4)
    initial = bar.GetPosition()
    box = [0] * 4
    assert vtk.vtkTextRenderer.GetInstance().GetBoundingBox(
        bar.GetTitleTextProperty(), bar.GetTitle(), box, dpi)
    size = box[1] - box[0] + 1
    scene.fit_legend_width(bar, width, dpi)
    x = (bar.GetPosition()[0] + bar.GetWidth() / 2) * width
    assert size / 2 + 4 <= x <= width - size / 2 - 4
    if width == 1450:
        assert bar.GetPosition() == initial
    scene.fit_legend_width(bar, 1450, 72)
    assert bar.GetPosition() == initial and bar.GetTitle() == "Displacement\n(mm)"
