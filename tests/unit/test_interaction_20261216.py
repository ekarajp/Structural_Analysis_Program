"""(2026-12-16) Interaction diagram of a concrete column (Design > Concrete Frame Design >
Interaction Diagram, the column window's Capacity button): ACI 318-19 strain compatibility, phi by
the net tensile strain, the compression cap; the analysis forces with their D/C.

Hand check: 400 x 400, f'c 28 MPa, 8 bars of 20 mm (fy 400 MPa, Es 200 GPa) at 140 mm from the
middle.  Balanced about M3 (theta 0): d = 340 mm, c = 0.003 / 0.005 d = 204 mm, a = 0.85 c."""
import math
import os
import sys

import pytest
from PySide6 import QtWidgets

from structstudio.design import interaction as IA

sys.path.insert(0, os.path.dirname(__file__))
A20 = math.pi * 0.02 ** 2 / 4
E = 0.14


def _sec(bars=None, spiral=False):
    bars = bars or [(-E, -E, A20), (E, -E, A20), (E, E, A20), (-E, E, A20), (0, -E, A20), (0, E, A20),
                    (-E, 0, A20), (E, 0, A20)]
    return IA.ColumnSection([(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)], bars, 28e6, 400e6, spiral=spiral)


def test_beta1():
    assert IA.beta1(28e6) == pytest.approx(0.85) and IA.beta1(35e6) == pytest.approx(0.80)
    assert IA.beta1(56e6) == pytest.approx(0.65) and IA.beta1(80e6) == pytest.approx(0.65)


def test_balanced_point_by_hand():
    s = _sec()
    cb = 0.34 * 0.003 / 0.005
    a = 0.85 * cb
    Cc = 0.85 * 28e6 * a * 0.4

    def fs(y2):
        dist = 0.2 - y2
        f = max(-400e6, min(400e6, 200e9 * 0.003 * (cb - dist) / cb))
        return f - (0.85 * 28e6 if dist <= a else 0.0)
    Pn = Cc + 3 * A20 * fs(E) + 2 * A20 * fs(0) + 3 * A20 * fs(-E)
    Mn = Cc * (0.2 - a / 2) + 3 * A20 * fs(E) * E - 3 * A20 * fs(-E) * E
    p, m2, m3, et = IA.section_point(s, 0.0, cb)
    assert (p, m3, m2) == pytest.approx((Pn, Mn, 0.0), abs=1e-6)
    assert et == pytest.approx(0.002)  # the extreme bars just yield: compression-controlled
    assert IA.phi_factor(et, 0.002, False) == pytest.approx(0.65)
    assert IA.phi_factor(0.005, 0.002, False) == pytest.approx(0.90)
    assert IA.phi_factor(0.0035, 0.002, True) == pytest.approx(0.75 + 0.15 * 0.5)


def test_ends_of_the_curve():
    s = _sec()
    sf = IA.interaction_surface(s)
    Ast = 8 * A20
    Po = 0.85 * 28e6 * (0.16 - Ast) + 400e6 * Ast
    assert sf.Po == pytest.approx(Po) and sf.Pn_max == pytest.approx(0.8 * Po)
    P, M = IA.meridian(sf, 0.0)
    assert P.max() == pytest.approx(0.65 * 0.8 * Po) and P.min() == pytest.approx(-0.9 * 400e6 * Ast)
    sp = IA.interaction_surface(_sec(spiral=True))
    assert IA.meridian(sp, 0.0)[0].max() == pytest.approx(0.75 * 0.85 * Po)


def test_ratio_on_and_inside_the_curve():
    s = _sec()
    sf = IA.interaction_surface(s)
    c = 0.3
    p, m2, m3, et = IA.section_point(s, 0.0, c)
    phi = IA.phi_factor(et, 0.002, False)
    # a point of the surface (below the cap) is on the curve: ratio 1 (the curve is a polyline
    # through the same depths, so the point is one of its vertices)
    j = list(sf.cs).index(min(sf.cs, key=lambda v: abs(v - c)))
    p, m2, m3, et = IA.section_point(s, 0.0, float(sf.cs[j]))
    phi = IA.phi_factor(et, 0.002, False)
    assert IA.ratio(sf, phi * p, 0.0, phi * m3) == pytest.approx(1.0, rel=1e-6)
    assert IA.ratio(sf, 0.5 * phi * p, 0.0, 0.5 * phi * m3) == pytest.approx(0.5, rel=1e-6)
    # pure axial: against phi Pn,max and the tension strength
    assert IA.ratio(sf, 0.5 * sf.phi_c * sf.Pn_max, 0.0, 0.0) == pytest.approx(0.5)
    assert IA.ratio(sf, -0.25 * 0.9 * 400e6 * 8 * A20, 0.0, 0.0) == pytest.approx(0.25)
    # square and symmetric: M2 alone as M3 alone
    assert IA.ratio(sf, 1e6, 1e5, 0.0) == pytest.approx(IA.ratio(sf, 1e6, 0.0, 1e5), rel=1e-3)


def test_unsymmetric_bars_take_the_worst_sign():
    bars = [(E, -E, A20), (E, E, A20), (-E, -E, A20 / 4), (-E, E, A20 / 4)]  # heavy on +y2
    s = _sec(bars)
    assert not IA.symmetric(s) and IA.symmetric(_sec())
    sf = IA.interaction_surface(s)
    worst = IA.ratio(sf, 5e5, 0.0, 6e4)
    assert worst == pytest.approx(max(IA._ratio_one(sf, 5e5, 0.0, 6e4), IA._ratio_one(sf, 5e5, 0.0, -6e4)))
    assert IA._ratio_one(sf, 5e5, 0.0, -6e4) > IA._ratio_one(sf, 5e5, 0.0, 6e4)


def _analysed():
    from test_rebar_qa import _model
    from structstudio import analyze
    from structstudio.model.column_rebar import ColumnRebar
    m = _model()
    for c in ("C0", "C6", "C12"):
        m.frames[c].rebar = ColumnRebar(bar_size="DB20", tie_size="RB10", bars_2=3, bars_3=3, tie_spacing=0.15,
                                        cover=0.04, long_material="SD40", tie_material="SR24")
    m.add_load_pattern("Dead", "Dead", 1.0)
    m.add_load_pattern("Live", "Live")
    m.add_linear_static_case("Dead", {"Dead": 1.0})
    m.add_linear_static_case("Live", {"Live": 1.0})
    m.add_frame_distributed_load("B0", "Dead", 30.0)
    m.add_point_load("P12", "Live", (40.0, 25.0, -500.0))
    m.add_combination("U1", {"Dead": 1.2, "Live": 1.6})
    return m, analyze(m)


def test_from_the_model_and_the_analysis():
    m, r = _analysed()
    s = IA.column_section(m, "C12")
    assert s.Ag == pytest.approx(0.16) and s.Ast == pytest.approx(8 * math.pi * 0.02 ** 2 / 4)
    assert (s.fc, s.fy) == pytest.approx((28e6, 400e6))
    d = IA.column_demands(m, r, "C12")
    assert {x[0] for x in d} == {"U1"} and len(d) >= 2
    # C12 under the 1.6 x 500 kN on its top (a little goes along the beam to C6): compression (+)
    assert 0.9 * 1.6 * 500e3 < min(x[2] for x in d) and max(x[2] for x in d) < 1.6 * 500e3 + 1.2 * 50e3
    ff = r.frame_forces("C12", "U1")
    assert d[0][3] == pytest.approx(ff.forces[0, 4] * 1e3) and d[0][4] == pytest.approx(ff.forces[0, 5] * 1e3)
    with pytest.raises(IA.NotSupported):
        IA.column_section(m, "B0")  # (a beam: no column bars)


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_window(app):
    from structstudio.app.interaction_dialog import InteractionDialog, _ticks
    m, r = _analysed()
    dl = InteractionDialog(m, ["C12", "C0"], r)
    # (changed on purpose 16 Dec 2026: slenderness - ACI 318-19 6.6.4 - is on by default: one row per
    # combination with its magnified moments; off: the analysis' moments at the stations, as before)
    assert dl.sbox.isChecked() and dl.table.rowCount() == 1 and dl.table.item(0, 1).text() == "Mc"
    dl.sbox.setChecked(False)
    assert dl.table.rowCount() == len(IA.column_demands(m, r, "C12")) and dl.plot.curves
    dcs = [float(dl.table.item(k, 5).text()) for k in range(dl.table.rowCount())]
    assert dcs == sorted(dcs, reverse=True) and "the largest D/C" in dl.head.text()
    # the 3D view: 24 meridians and rings at round values of P, a point per force
    v = dl.view3d
    assert len(v.lines) > 24 and len(v.points) == dl.table.rowCount()
    assert max(abs(q[2]) for q in v.lines[0]) == pytest.approx(dl.surface.phi_c * dl.surface.Pn_max)
    assert len(v.quads) == 24 * 27 and v.shell  # the shell (owner's ask): 24 sides x 27 bands
    dl.shell_box.setChecked(False)
    assert not v.shell
    v.resize(500, 400)
    v.grab()  # (drawn both ways without an error)
    dl.shell_box.setChecked(True)
    v.grab()
    # the section beside the diagram (owner's ask): its bars, the direction drawn
    assert dl.sketch.sec is dl.surface.sec and dl.sketch.alpha == pytest.approx(math.radians(dl.alpha.value()))
    dl.sketch.grab()
    # the four axes at a click (owner's ask), any angle typed
    for b, deg in zip(dl.dir_btns, (0, 90, 180, 270)):
        b.click()
        assert dl.alpha.value() == pytest.approx(deg) and dl.sketch.alpha == pytest.approx(math.radians(deg))
    dl.alpha.setValue(37.25)
    assert dl.sketch.alpha == pytest.approx(math.radians(37.25))
    yaw = v.yaw
    v.mouseDoubleClickEvent(None)
    assert v.yaw == pytest.approx(yaw)
    dl.frame.setCurrentText("C0")
    assert dl.surface is not None
    dl.close()
    no = InteractionDialog(m, ["C12"], None)
    assert no.table.rowCount() == 0 and "No analysis results" in no.head.text()
    no.close()
    assert _ticks(-247, 247) == [-200, -100, 0, 100, 200]


def test_bars_named_in_the_section_picture(app):
    """(owner's ask) The section's title says which bars: "8-DB20"; mixed sizes largest first."""
    m, r = _analysed()
    s = IA.column_section(m, "C12")
    assert IA.bars_text(s) == "8-DB20"
    s2 = IA.ColumnSection(s.outline, s.bars[:2] + [(0.0, 0.0, math.pi * 0.016 ** 2 / 4)] * 2, s.fc, s.fy,
                          sizes=["DB20", "DB20", "DB16", "DB16"])
    assert IA.bars_text(s2) == "2-DB20 + 2-DB16"
    assert IA.bars_text(IA.ColumnSection(s.outline, s.bars, s.fc, s.fy)) == "8 bars"  # (no names)
    from structstudio.app.interaction_dialog import InteractionDialog
    dl = InteractionDialog(m, ["C12"], r)
    assert dl.sketch.sec.sizes == ["DB20"] * 8
    dl.close()


def test_the_menu_opens_for_columns_only(app, monkeypatch):
    """(owner's ask) A beam or floor picked has no P-M diagram here: with no column among the picked
    the window is not opened (told why); with columns, the others are left out and told."""
    from types import SimpleNamespace
    from structstudio.app import interaction_dialog as ID
    from structstudio.app.menu_commands import MenuCommandsMixin
    m, r = _analysed()
    opened, told, said = [], [], []

    class FakeDialog:
        def __init__(self, model, frames, results, parent, doc=None):
            opened.append(list(frames))

        def exec(self):
            return 0
    monkeypatch.setattr(ID, "InteractionDialog", FakeDialog)
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a: told.append(a[2]))
    me = SimpleNamespace(doc=SimpleNamespace(model=m, results=r), state=SimpleNamespace(frames=[], areas=[]),
                         _info=said.append)
    MenuCommandsMixin.concrete_interaction(me)  # nothing picked: every column with bars
    assert opened[-1] == ["C0", "C6", "C12"] and not told
    me.state.frames = ["B0"]  # a beam alone: not opened
    MenuCommandsMixin.concrete_interaction(me)
    assert len(opened) == 1 and "for columns with bars" in told[-1] and "1 beam" in told[-1]
    me.state.frames, me.state.areas = ["B0", "C6"], []
    MenuCommandsMixin.concrete_interaction(me)
    assert opened[-1] == ["C6"] and "left out 1 beam" in said[-1]
