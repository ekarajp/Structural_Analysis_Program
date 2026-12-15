"""(2026-12-16) Composite (steel-reinforced concrete) column sections from the composite form:
the steel I is in the section's picture and no bar or tie may run into it; a round one is round
(it was taken as a square).  Geometry only: the clear distance AISC 360 asks between the steel and
the bars is not checked (its text was not at hand).  The section: 600 x 600 concrete, H300x300x10x15
at the middle (web along local 2); bars DB20, ties RB10, cover 40 mm - a corner bar's centre
300 - 40 - 10 - 10 = 240 mm from the middle."""
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model  # noqa: E402

from structstudio.model import FrameSection  # noqa: E402
from structstudio.model.column_rebar import ColumnRebar, FreeBar, FreeTie  # noqa: E402
from structstudio.model.reinforcement import (column_layout_problems, column_tie_legs, composite_steel,  # noqa: E402
                                              is_round, section_shape, steel_clearance)

STEEL = {"t3": 0.3, "t2": 0.3, "tf": 0.015, "tw": 0.01, "r": 0.0}


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _src(kind="rect"):
    from structstudio.app.section_manager import composite_geometry
    m = _model()
    steel_mat = "S275"
    outline = {"t3": 0.7} if kind == "circle" else {"t3": 0.6, "t2": 0.6}
    sec = FrameSection(name="SRC1", material="C28", shape="Composite",
                       geometry=composite_geometry(kind, outline, STEEL, steel_mat), params={"composite": kind},
                       design_type="Column")
    sec.update_properties(True, m.materials)
    m.add_frame_section(sec)
    m.frames["C0"].section = "SRC1"
    return m


def _bars(**kw):
    base = dict(bar_size="DB20", tie_size="RB10", bars_2=4, bars_3=4, tie_spacing=0.15, cover=0.04)
    base.update(kw)
    return ColumnRebar(**base)


def test_the_steel_i_in_the_section():
    m = _src()
    steel = composite_steel(m, "SRC1")
    assert len(steel) == 1
    ys = [q[0] for q in steel[0]]
    xs = [q[1] for q in steel[0]]
    assert (min(ys), max(ys), min(xs), max(xs)) == pytest.approx((-0.15, 0.15, -0.15, 0.15))
    sh = section_shape(m, "SRC1")
    assert (sh["b"], sh["h"]) == pytest.approx((0.6, 0.6)) and sh["steel"] == steel
    # the middle of the web: in it; a point between the flanges 100 mm off the web: 95 mm clear
    assert steel_clearance(steel, 0.0, 0.0) < 0
    assert steel_clearance(steel, 0.0, 0.1) == pytest.approx(0.095)


def test_the_pattern_clear_of_the_steel_but_its_cross_ties_through_it():
    m = _src()
    assert column_layout_problems(m, _bars(), "SRC1") == []
    # 4 legs along 2: two cross ties along local 2 at the middle bars (y3 = +-80 mm) - through
    # the flanges
    r = _bars(tie_legs_2=4)
    legs = [e for e in column_tie_legs(m, r, "SRC1") if e[0].startswith("a cross tie")]
    assert len(legs) == 2 and sorted(round(e[1][1], 4) for e in legs) == pytest.approx([-0.08, 0.08], abs=1e-6)
    msgs = column_layout_problems(m, r, "SRC1")
    assert msgs == ["SRC1: a cross tie (along 2) passes through the steel section (a tie cannot go through it)"]


def test_bars_and_ties_placed_by_hand_in_the_steel():
    m = _src()
    r = _bars(free_bars=[FreeBar(0.0, 0.0, "DB16"), FreeBar(0.0, 0.1, "DB16"), FreeBar(0.0, 0.012, "DB16")])
    msgs = column_layout_problems(m, r, "SRC1")
    assert any("bar 1 by hand (DB16) is in the steel section" in s for s in msgs)
    assert any("bar 3 by hand (DB16) runs into the steel section" in s for s in msgs)  # (7 mm from the web, 8 needed)
    assert not any("bar 2 by hand" in s and "steel" in s for s in msgs)
    e = 0.24
    r = _bars(free_bars=[FreeBar(e, -e, "DB20"), FreeBar(-e, e, "DB20")],
              free_ties=[FreeTie([e, -e], [-e, e], False)])  # (a cross tie corner to corner - through the I)
    msgs = column_layout_problems(m, r, "SRC1")
    assert any("tie 1 by hand passes through the steel section" in s for s in msgs)


def test_a_round_one_is_round():
    from structstudio.app.rebar_3d import column_bars
    m = _src("circle")
    sec = m.frame_sections["SRC1"]
    assert is_round(sec)
    sh = section_shape(m, "SRC1")
    assert sh["d"] == pytest.approx(0.7) and sh["steel"]
    r = _bars(bars_2=0, bars_3=0, bars_total=8)
    pts = column_bars(m, r, sec)
    # 8 bars on a circle of radius 350 - 40 - 10 - 10 = 290 mm
    import math
    assert len(pts) == 8 and all(math.hypot(a, b) == pytest.approx(0.29) for a, b, _s in pts)
    assert column_layout_problems(m, r, "SRC1") == []


def test_drawn_in_the_column_window_and_the_editor(app):
    from structstudio.app.column_bar_editor import ColumnBarEditor  # noqa: F401
    from structstudio.app.reinforcement_views import ColumnSectionView
    m = _src()
    v = ColumnSectionView()
    v.resize(400, 400)
    sh = section_shape(m, "SRC1")
    v.shape, v.cover, v.tie_d, v.db = sh, 0.04, 0.01, 0.025
    img = v.grab().toImage()
    # the steel I drawn in its colour: about 2 x 300 x 15 + 270 x 10 mm^2 of the 600 x 600 concrete
    steel = {(0x7f, 0xa3, 0xc7), (0x4f, 0x73, 0x96)}
    n = sum(1 for x in range(0, img.width(), 2) for y in range(0, img.height(), 2)
            if (img.pixelColor(x, y).red(), img.pixelColor(x, y).green(), img.pixelColor(x, y).blue()) in steel)
    assert n > 20


# ------------------------------------------------------------------ AISC 360 (2026-12-16, read from
# AISC 360-22 / 360-16 / 360-10 I1.3, I2.1a, I2.1e and ACI 318M-19 10.6.1.1)
def _code(m, code):
    from structstudio.model.project_settings import settings
    m.design.project = settings(m)
    m.design.project.steel_code = code


def _probs(m, r):
    from structstudio.model.reinforcement import composite_column_problems
    return composite_column_problems(m, r, "SRC1")


def test_composite_edition_default_and_a_good_column():
    from structstudio.model.reinforcement import composite_code
    m = _src()
    assert composite_code(m) == "AISC 360-22"
    # steel 2 x 300 x 15 + 270 x 10 = 11 700 mm2 of 360 000 (3.25 %); 12 DB20 = 3 770 mm2 (1.05 %);
    # RB10 @ 150
    assert _probs(m, _bars(long_material="SD40")) == []


def test_composite_ties_by_edition():
    m = _src()
    assert _probs(m, _bars(tie_size="RB9")) == ["SRC1: ties RB9 smaller than No. 3 (10 mm) (AISC 360-22 I2.1a(b))"]
    assert _probs(m, _bars(tie_spacing=0.30)) == []
    assert _probs(m, _bars(tie_spacing=0.305)) == [
        "SRC1: ties RB10 @ 305 mm > 300 mm (No. 3, AISC 360-22 I2.1a(b))",
        "SRC1: ties @ 305 mm > 0.5 x 600 = 300 mm (AISC 360-22 I2.1a(b))"]
    # (DB12 is under 13 mm: No. 3's 300 mm; DB16 is No. 4 or larger: 400 mm, but 0.5 x 600 = 300 governs)
    assert any("ties DB12 @ 350 mm > 300 mm (No. 3" in p for p in _probs(m, _bars(tie_size="DB12", tie_spacing=0.35)))
    got = _probs(m, _bars(tie_size="DB16", tie_spacing=0.35))
    assert got == ["SRC1: ties @ 350 mm > 0.5 x 600 = 300 mm (AISC 360-22 I2.1a(b))"]
    # 360-10 prints 305 mm and numbers the items (1), (2)...
    _code(m, "AISC 360-10")
    assert _probs(m, _bars(tie_spacing=0.29)) == []
    assert _probs(m, _bars(tie_size="RB9")) == ["SRC1: ties RB9 smaller than No. 3 (10 mm) (AISC 360-10 I2.1a(2))"]


def test_composite_bar_ratio_and_core_share():
    m = _src()
    # 4 DB12 = 452 mm2 of 360 000: 0.13 % < 0.4 %
    r = _bars(bar_size="DB12", bars_2=2, bars_3=2)
    assert _probs(m, r) == ["SRC1: rho_sr 0.13 % < 0.4 % (AISC 360-22 I2.1a(c), Eq. I2-1)"]
    # 12 DB20 + 80 DB20 by hand (where does not matter here) = 28 903 mm2: 8.03 % > 8 % - 360-22 only
    many = [FreeBar(0.24, 0.0, "DB20")] * 80
    r = _bars(free_bars=many)
    assert _probs(m, r) == ["SRC1: rho_sr 8.03 % > 8 % (AISC 360-22 I2.1a(d) - ACI 318-19 10.6.1.1)"]
    _code(m, "AISC 360-16")
    assert _probs(m, r) == []
    # a small steel core: H100x100x6x8 in 600 x 600 = 2 x 800 + 84 x 6 = 2 104 mm2: 0.58 % < 1 %
    from structstudio.app.section_manager import composite_geometry
    small = composite_geometry("rect", {"t3": 0.6, "t2": 0.6}, {"t3": 0.1, "t2": 0.1, "tf": 0.008, "tw": 0.006, "r": 0.0},
                               "S275")
    m.frame_sections["SRC1"].geometry = small
    assert _probs(m, _bars()) == ["SRC1: steel core 0.58 % of the section < 1 % (AISC 360-16 I2.1a(a))"]


def test_composite_clear_of_the_core_and_materials():
    m = _src()
    # a DB16 by hand 40 mm from the web's centre line: 40 - 5 - 8 = 27 mm clear < max(1.5 x 16, 38) = 38 mm
    r = _bars(free_bars=[FreeBar(0.0, 0.04, "DB16")])
    assert any("bar 1 by hand (DB16) 27 mm clear of the steel < 38 mm (max 1.5 db, 38 mm; AISC 360-22 I2.1e(a))"
               in p for p in column_layout_problems(m, r, "SRC1"))
    # materials for strength: f'c 75 MPa > 69; S275 at 550 MPa > 525; SD40 at 560 MPa > 550 (360-22), > 525 (360-10)
    m.materials["C28"].fc = 75000.0
    m.materials["S275"].fy = 550000.0
    m.materials["SD40"].fy = 540000.0
    got = _probs(m, _bars(long_material="SD40"))
    assert got == ["SRC1: f'c 75 MPa outside 21 to 69 MPa for strength (AISC 360-22 I1.3)",
                   "SRC1: steel S275 Fy 550 MPa > 525 MPa for strength (AISC 360-22 I1.3)"]
    _code(m, "AISC 360-10")
    got = _probs(m, _bars(long_material="SD40"))
    assert "SRC1: f'c 75 MPa outside 21 to 70 MPa for strength (AISC 360-10 I1.3)" in got
    assert "SRC1: bars SD40 fy 540 MPa > 525 MPa for strength (AISC 360-10 I1.3)" in got


def test_composite_in_the_checks_and_project_settings():
    from structstudio.model.column_rebar import column_problems
    from structstudio.model.project_settings import CODES, ProjectSettings
    # (no setting of its own: the steel standard's edition; 360-22 when it is not an AISC 360 one)
    assert "composite_code" not in CODES and CODES["steel_code"][0] == ["AISC 360-22", "AISC 360-16", "AISC 360-10"]
    assert ProjectSettings().steel_code == "AISC 360-22"
    from structstudio.model.reinforcement import composite_code
    m0 = _src()
    _code(m0, "AISC 360-16 / EIT 1020")
    assert composite_code(m0) == "AISC 360-16"
    _code(m0, "EN 1993-1-1")
    assert composite_code(m0) == "AISC 360-22"
    m = _src()
    m.frames["C0"].rebar = _bars(tie_size="RB9")
    assert ("warning", "REBAR_COMPOSITE", "Column C0: SRC1: ties RB9 smaller than No. 3 (10 mm) (AISC 360-22 I2.1a(b))",
            ["C0"]) in column_problems(m)
