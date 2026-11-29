"""Where the grid dimensions are written in plans (2026-11-29: top and left by default, as on a
drawing; bottom / right / both sides on choice)."""
import pytest

vtk = pytest.importorskip("vtk")

from structstudio.app.display import DisplayOptions  # noqa: E402
from structstudio.app.scene import build_grid_dimensions  # noqa: E402
from structstudio.app.templates import build_model  # noqa: E402


def _bounds(actors):
    b = actors[0].GetMapper().GetInput().GetBounds()
    return b[0], b[1], b[2], b[3]


def test_defaults_are_top_and_left():
    o = DisplayOptions()
    assert (o.grid_dim_x, o.grid_dim_y) == ("top", "left")
    # (saved windows of before: the new places; a wrong value: the default)
    assert DisplayOptions.from_dict({"version": 6}).grid_dim_x == "top"
    assert DisplayOptions.from_dict({"version": 6, "grid_dim_x": "x", "grid_dim_y": "both"}).grid_dim_x == "top"
    assert DisplayOptions.from_dict({"version": 6, "grid_dim_y": "both"}).grid_dim_y == "both"


@pytest.mark.parametrize("xs,ys", [("top", "left"), ("bottom", "right"), ("both", "both")])
def test_the_chains_are_where_chosen(xs, ys):
    m = build_model(structure="rc_frame", stories=[("Story1", 3.5)], x_ordinates=[0, 7.7, 14.3, 19.7],
                    y_ordinates=[0, 4.9, 9])
    from structstudio.model.grids import grid_geometry
    ext = grid_geometry(m).ext
    t = 0.1 * ext  # (the 45 degree ticks at the ends of a chain cross the grid's outer lines a little)
    x0, x1, y0, y1 = _bounds(build_grid_dimensions(m, 3.5, xs, ys))
    assert (y1 > 9.0 + t) == (xs in ("top", "both")) and (y0 < -t) == (xs in ("bottom", "both"))
    assert (x0 < -t) == (ys in ("left", "both")) and (x1 > 19.7 + t) == (ys in ("right", "both"))
    # top / left: short of the bubbles (inside the run of the grid lines past the grid)
    if xs == "top":
        assert y1 <= 9.0 + ext
    if ys == "left":
        assert x0 >= -ext
