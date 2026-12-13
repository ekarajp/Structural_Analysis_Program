"""Regression coverage for VTK label visibility while navigating a mixed scene."""
import pytest

vtk = pytest.importorskip("vtk")
pytest.importorskip("PySide6")

from structstudio.app.viewport import ModelViewport

pytestmark = pytest.mark.filterwarnings("error:.*GetActors2D.*:DeprecationWarning")


class _Navigation:
    """Real renderer and viewport interaction methods, without a native GL window."""

    DRAG_LABEL_LIMIT = ModelViewport.DRAG_LABEL_LIMIT
    _drag_labels = ModelViewport._drag_labels
    begin_interaction = ModelViewport.begin_interaction
    end_interaction = ModelViewport.end_interaction
    flush_render = ModelViewport.flush_render

    def __init__(self):
        self.renderer = vtk.vtkRenderer()
        self.renders = 0

    def render(self):
        self.renders += 1

    def labels(self, count, visible=True):
        points = vtk.vtkPoints()
        points.SetNumberOfPoints(count)
        data = vtk.vtkPolyData()
        data.SetPoints(points)
        hierarchy = vtk.vtkPointSetToLabelHierarchy()
        hierarchy.SetInputData(data)
        mapper = vtk.vtkLabelPlacementMapper()
        mapper.SetInputConnection(hierarchy.GetOutputPort())
        actor = vtk.vtkActor2D()
        actor.SetMapper(mapper)
        actor.SetVisibility(visible)
        self.renderer.AddViewProp(actor)
        return actor


@pytest.mark.parametrize("extra", [0, 1])
def test_label_limit_counts_only_visible_label_mappers(extra):
    view = _Navigation()
    a = view.labels(view.DRAG_LABEL_LIMIT - 1)
    b = view.labels(1 + extra)
    off = view.labels(view.DRAG_LABEL_LIMIT + 1, visible=False)
    others = [vtk.vtkTextActor(), vtk.vtkActor2D(), vtk.vtkActor(),
              vtk.vtkPropAssembly(), vtk.vtkVolume(), vtk.vtkScalarBarActor()]
    for prop in others:
        view.renderer.AddViewProp(prop)
    view.begin_interaction("drag")
    assert bool(a.GetVisibility()) == bool(b.GetVisibility()) == (extra == 0)
    assert not off.GetVisibility()
    assert all(prop.GetVisibility() for prop in others)
    view.end_interaction("drag")
    assert a.GetVisibility() and b.GetVisibility() and not off.GetVisibility()
    assert all(prop.GetVisibility() for prop in others)
    assert view.renders == extra


def test_drag_then_animate_restores_labels_once_after_last_interaction():
    view = _Navigation()
    actor = view.labels(view.DRAG_LABEL_LIMIT + 1)
    view.begin_interaction("drag")
    view.begin_interaction("animate")
    view.end_interaction("drag")
    assert not actor.GetVisibility() and not view.renders
    view.end_interaction("animate")
    assert actor.GetVisibility() and view.renders == 1
    view.end_interaction("animate")
    assert view.renders == 1
    assert view._drag_hidden is None
