"""Rebar 3D and Fit must include the near bottom column, also after a unit change."""
from itertools import product
import math

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from structstudio.app.document import Document
from structstudio.app.rebar_3d_view import Rebar3DWindow
from structstudio.app.templates import new_building
from structstudio.model.column_rebar import ColumnRebar
from structstudio.model.properties import RebarSize


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _house():
    m = new_building(x_spacings=(6.,), y_spacings=(5.,), story_heights=(3., 3.), grid_only=False)
    for name, d in (("DB20", .02), ("RB10", .01)):
        m.rebar_sizes[name] = RebarSize(name, d, math.pi * d**2 / 4)
    c = next(f for f in m.frames.values() if f.type == "Column" and
             np.allclose(m.points[f.point_i].xyz, [0., 0., 0.]))
    c.rebar = ColumnRebar(bar_size="DB20", bars_2=3, bars_3=3, cover=.04,
                         tie_size="RB10", tie_spacing=.12, tie_spacing_end=.1)
    return Document(m)


def _extent(w):
    """Screen coordinates and depth of the bounding box of the actual visible props."""
    bounds = np.asarray(w.ren.ComputeVisiblePropBounds()).reshape(3, 2)
    assert w.bars.long and np.all(bounds[:, 0] < bounds[:, 1])
    points = []
    for xyz in product(*bounds):
        w.ren.SetWorldPoint(*xyz, 1.)
        w.ren.WorldToDisplay()
        points.append(w.ren.GetDisplayPoint())
    frame = np.asarray(points) / np.array([*w.vtk.GetRenderWindow().GetSize(), 1.])
    assert np.min(frame) > 0. and np.max(frame) < 1., frame
    return np.stack([frame.min(axis=0), frame.max(axis=0)])


@pytest.mark.parametrize("size", [(978, 607), (640, 880), (1500, 420)])
def test_rebar_fit_visible_in_each_aspect_ratio_and_after_turn(app, size):
    w = Rebar3DWindow(_house())
    try:
        w.vtk.GetRenderWindow().SetSize(*size)
        for view in ("3D", "Plan", "X", "Y", "3D"):
            w.view_btns[view].click()
            _extent(w)
        w.key("Left")
        w.key("plus")
        cam = w.ren.GetActiveCamera()
        direction = cam.GetDirectionOfProjection()
        w.view_btns["Fit"].click()
        first = _extent(w)
        assert cam.GetDirectionOfProjection() == pytest.approx(direction)
        w.key("F3")
        np.testing.assert_allclose(_extent(w), first, atol=1e-8)
    finally:
        w.close()


@pytest.mark.parametrize("view", ["Plan", "3D"])
def test_rebar_unit_switch_keeps_projection_and_clipping_depth(app, view):
    doc = _house()
    w = Rebar3DWindow(doc)
    try:
        w.vtk.GetRenderWindow().SetSize(978, 607)
        w.set_view(view)
        extent = _extent(w)
        for units in ("N mm", "kip in", "kN m"):
            doc.change_units(units)
            app.processEvents()
            assert not w._stale
            np.testing.assert_allclose(_extent(w)[:, :2], extent[:, :2], atol=1e-6)
    finally:
        w.close()
