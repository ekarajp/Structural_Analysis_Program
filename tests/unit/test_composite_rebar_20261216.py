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
    assert _probs(m, _bars(tie_size="RB9")) == ["SRC1: ties RB9 smaller than No. 3 (9.5 mm) (AISC 360-22 I2.1a(b))"]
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
    assert _probs(m, _bars(tie_size="RB9")) == ["SRC1: ties RB9 smaller than No. 3 (9.5 mm) (AISC 360-10 I2.1a(2))"]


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
    assert ("warning", "REBAR_COMPOSITE", "Column C0: SRC1: ties RB9 smaller than No. 3 (9.5 mm) (AISC 360-22 I2.1a(b))",
            ["C0"]) in column_problems(m)


# ------------------------------------------------------------------ (2026-12-16, second part) spirals,
# deformed / welded wire, lightweight concrete - AISC 360-22 I1.3 / I2.1a(b) and ACI 318M-19 25.7.3,
# Appendix B (No. 3: 9.5 mm, 71 mm2)
def _size(m, name, d_mm, a_mm2):
    from structstudio.model.properties import RebarSize
    m.rebar_sizes[name] = RebarSize(name, d_mm / 1000, a_mm2 * 1e-6)


def test_no3_is_9_5_mm_and_wire_of_equivalent_area():
    m = _src()
    _size(m, "#10", 9.5, 71)
    assert _probs(m, _bars(tie_size="#10", tie_spacing=0.30)) == []
    # deformed wire D6 (6 mm, 28.3 mm2): @ 100 gives 0.283 mm2/mm >= 71 / 300 = 0.237 - fine; @ 150, 0.189 - not
    _size(m, "D6", 6.0, 28.3)
    assert _probs(m, _bars(tie_size="D6", tie_spacing=0.10, ties_kind="wire")) == []
    assert _probs(m, _bars(tie_size="D6", tie_spacing=0.15, ties_kind="wire")) == [
        "SRC1: wire D6 @ 150 mm - 0.189 mm2/mm < No. 3 @ 300 = 0.237 mm2/mm (AISC 360-22 I2.1a(b))"]
    # (as ties, D6 is under No. 3)
    assert _probs(m, _bars(tie_size="D6", tie_spacing=0.10)) == [
        "SRC1: ties D6 smaller than No. 3 (9.5 mm) (AISC 360-22 I2.1a(b))"]


def test_lightweight_concrete_fc_limit():
    m = _src()
    m.materials["C28"].fc = 45000.0
    assert _probs(m, _bars()) == []  # (no density given: normal weight, 21 to 69 MPa)
    m.materials["C28"].weight_density = 17.6  # kN/m3 = 1795 kg/m3 <= 1840: lightweight, 21 to 41 MPa
    assert _probs(m, _bars()) == ["SRC1: f'c 45 MPa outside 21 to 41 MPa (lightweight) for strength (AISC 360-22 I1.3)"]
    m.materials["C28"].weight_density = 23.6  # (2 407 kg/m3: normal weight)
    assert _probs(m, _bars()) == []


def test_a_spiral_in_a_round_composite_column_and_aci_25_7_3():
    from structstudio.model.reinforcement import column_spiral_problems
    m = _src("circle")
    m.materials["SR24"].fy = 240000.0
    # D 700, cover 40: Dc = 620; RB10 (10 mm, 78.5 mm2) @ 50 (clear 40): rho_s = 78.5 x pi x 610
    # / (pi 620^2 / 4 x 50) = 150 440 / 15 095 353 = 0.00997; needed 0.45 (700^2 / 620^2 - 1) x 28 / 240
    # = 0.45 x 0.2747 x 0.1167 = 0.01442
    m.rebar_sizes["RB10"].area = 78.5e-6
    r = _bars(bars_2=0, bars_3=0, bars_total=8, ties_kind="spiral", tie_spacing=0.05, tie_material="SR24")
    assert _probs(m, r) == []  # (a spiral: not held to the tie limits of I2.1a(b))
    msgs = column_spiral_problems(m, r, "SRC1")
    assert msgs == ["SRC1: spiral rho_s 1.00 % < 1.44 % (0.45 (Ag/Ach - 1) f'c/fyt; ACI 318-19 25.7.3.3)"]
    # DB16 (16 mm, 201 mm2) @ 45 (clear 29 >= max(25, 26.7)): 201 x pi x 604 / (pi 620^2/4 x 45) = 0.02807;
    # needed with fy 400: 0.00867 - fine
    r2 = _bars(bars_2=0, bars_3=0, bars_total=8, ties_kind="spiral", tie_size="DB16", tie_spacing=0.045,
               tie_material="SD40")
    m.rebar_sizes["DB16"].area = 201e-6
    assert column_spiral_problems(m, r2, "SRC1") == []
    # clear 16 - 9 = 7 mm < 26.7; 125 - 16 = 109 > 75; RB9 under 9.5 mm
    r3 = _bars(bars_2=0, bars_3=0, bars_total=8, ties_kind="spiral", tie_size="DB16", tie_spacing=0.125,
               tie_material="SD40")
    assert "SRC1: spiral clear spacing 109 mm > 75 mm (ACI 318-19 25.7.3.1)" in column_spiral_problems(m, r3, "SRC1")
    r4 = _bars(bars_2=0, bars_3=0, bars_total=8, ties_kind="spiral", tie_size="RB9", tie_spacing=0.03,
               tie_material="SR24")
    got = column_spiral_problems(m, r4, "SRC1")
    assert "SRC1: spiral RB9 under 9.5 mm (ACI 318-19 25.7.3.2)" in got
    assert "SRC1: spiral clear spacing 21 mm < 27 mm (max 25 mm, 4/3 dagg; ACI 318-19 25.7.3.1)" in got
    # a square section: no spiral
    m2 = _src()
    assert column_spiral_problems(m2, _bars(ties_kind="spiral"), "SRC1") == ["SRC1: a spiral needs a round section"]


def test_a_spiral_drawn_as_one_helix():
    import math
    from structstudio.app.rebar_3d import model_bars
    m = _src("circle")
    m.frames["C0"].rebar = _bars(bars_2=0, bars_3=0, bars_total=8, ties_kind="spiral", tie_spacing=0.1)
    ties = [t for t in model_bars(m).tie if t[2] == "C0"]
    assert len(ties) == 1
    h = ties[0][0]
    # the column C0: its axis; the helix 350 - 40 - 5 = 305 mm round it, rising one pitch a turn
    centre = (h[:, 0].max() + h[:, 0].min()) / 2, (h[:, 1].max() + h[:, 1].min()) / 2
    radii = [math.hypot(p[0] - centre[0], p[1] - centre[1]) for p in h]
    assert min(radii) == pytest.approx(0.305, abs=0.002) and max(radii) == pytest.approx(0.305, abs=0.002)
    # (and 1-1/2 extra turns at each end, a bar's width a turn - ACI 318-19 25.7.3.4: 54 points each)
    main = h[54:-54]
    turns = (main[-1, 2] - main[0, 2]) / 0.1
    assert len(main) == pytest.approx(turns * 36 + 1, abs=2)
    assert h[54, 2] - h[0, 2] == pytest.approx(1.5 * 0.010, abs=1e-6)


# ------------------------------------------------------------------ (2026-12-16, third part) a spiral's
# end turns and splices (ACI 318M-19 25.7.3.4-6, Table 25.7.3.6), Chapter 18 (18.4.3.2, Table 18.7.5.4)
def _spiral(**kw):
    base = dict(bars_2=0, bars_3=0, bars_total=8, ties_kind="spiral", tie_size="DB16", tie_spacing=0.045,
                tie_material="SD40")
    base.update(kw)
    return _bars(**base)


def test_spiral_end_turns_and_laps():
    from structstudio.model.reinforcement import column_spiral_problems
    m = _src("circle")
    m.rebar_sizes["DB16"].area = 201e-6
    assert column_spiral_problems(m, _spiral(), "SRC1") == []
    assert column_spiral_problems(m, _spiral(spiral_end_turns=1.0), "SRC1") == [
        "SRC1: spiral 1 extra turns at each end < 1-1/2 (ACI 318-19 25.7.3.4)"]
    # a lap of DB16 (deformed, uncoated): max(48 x 16, 300) = 768 mm
    assert column_spiral_problems(m, _spiral(spiral_splice="lap", spiral_lap=0.768), "SRC1") == []
    assert column_spiral_problems(m, _spiral(spiral_splice="lap", spiral_lap=0.70), "SRC1") == [
        "SRC1: spiral lap 700 mm < 768 mm (deformed bar: max(48 db, 300 mm); ACI 318-19 25.7.3.6)"]
    # epoxy: 72 x 16 = 1152 mm; with standard hooks 48 db again
    assert column_spiral_problems(m, _spiral(spiral_splice="lap", spiral_lap=0.80, spiral_epoxy=True), "SRC1") == [
        "SRC1: spiral lap 800 mm < 1152 mm (deformed bar, epoxy: max(72 db, 300 mm); ACI 318-19 25.7.3.6)"]
    assert column_spiral_problems(m, _spiral(spiral_splice="lap", spiral_lap=0.80, spiral_epoxy=True,
                                             spiral_lap_hooked=True), "SRC1") == []
    # fyt 500 MPa: no lap (mechanical or welded only); a mechanical splice is fine here
    m.materials["SD40"].fy = 500000.0
    assert "SRC1: spiral lap splice with fyt 500 MPa > 420 MPa - mechanical or welded only (ACI 318-19 25.7.3.5)" in \
        column_spiral_problems(m, _spiral(spiral_splice="lap", spiral_lap=0.80), "SRC1")
    assert column_spiral_problems(m, _spiral(spiral_splice="mechanical"), "SRC1") == []


def test_spiral_in_seismic_frames():
    from structstudio.model.column_rebar import ColumnRebar  # noqa: F401
    from structstudio.model.seismic import column_seismic_problems, set_seismic_level
    m = _src("circle")
    m.rebar_sizes["DB16"].area = 201e-6
    m.rebar_sizes["RB10"].area = 78.5e-6
    # intermediate: a spiral to Chapter 10 in place of the hoops (18.4.3.2) - none of 18.4.3.3's spacing
    set_seismic_level(m, "intermediate")
    assert column_seismic_problems(m, "C0", _spiral(tie_spacing=0.30)) == []
    # special: rho_s over lo, Table 18.7.5.4 (d), (e): RB10 SR24 (240 MPa) @ 50: 1.00 % < max(1.44, 0.12 x 28 / 240
    # = 1.40) %
    set_seismic_level(m, "special")
    m.materials["SR24"].fy = 240000.0
    r = _spiral(tie_size="RB10", tie_material="SR24", tie_spacing=0.05, tie_spacing_end=0.05)
    got = column_seismic_problems(m, "C0", r)
    assert "spiral rho_s over lo 1.00 % < 1.44 % (Table 18.7.5.4 (d), (e); ACI 318-19 18.7.5.4)" in got


def test_spiral_details_dialog(app):
    from PySide6 import QtCore
    from structstudio.app import column_rebar_dialog as crd
    m = _src("circle")
    got = {}

    def fill():
        d = next(w for w in QtWidgets.QApplication.topLevelWidgets() if w.windowTitle() == "Spiral Details" and w.isVisible())
        turns, splice, lap, hooked, epoxy, wire = d._widgets
        turns.setValue(2.0)
        splice.setCurrentIndex(splice.findData("lap"))
        lap.setValue(800)
        hooked.setChecked(True)
        d.accept()
    QtCore.QTimer.singleShot(50, fill)
    got = crd.edit_spiral(None, {"spiral_end_turns": 1.5}, m)
    assert got == {"spiral_end_turns": 2.0, "spiral_splice": "lap", "spiral_lap": pytest.approx(0.8),
                   "spiral_lap_hooked": True, "spiral_epoxy": False, "spiral_wire": False}
