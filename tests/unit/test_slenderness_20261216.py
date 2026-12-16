"""(2026-12-16) Slenderness of concrete columns in the interaction diagram: the moment magnification
method of ACI 318-19 6.6.4 (nonsway 6.6.4.5, sway 6.6.4.6), with the column's data from the model.

The frame: three 400 x 400 columns 7 m tall (C0, C6, C12, fixed at the base), beams 300 x 600 at
the top (B0: 0-6, B6: 6-12), concrete E 25 GPa, f'c 28 MPa.  Hand values below come from the
code's equations and the analysis' end forces, not from the module's own intermediate results."""
import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))

from structstudio.design import interaction as IA  # noqa: E402
from structstudio.design import slenderness as SL  # noqa: E402
from structstudio.model.design import ColumnSlenderness  # noqa: E402

EC = 25e9


def _frame(pdelta=False):
    from test_rebar_qa import _model
    from structstudio import analyze
    from structstudio.model.column_rebar import ColumnRebar
    m = _model()
    for p in m.points.values():
        if p.z == 3:
            p.z = 7.0
    for c in ("C0", "C6", "C12"):
        m.frames[c].rebar = ColumnRebar(bar_size="DB20", tie_size="RB10", bars_2=3, bars_3=3, tie_spacing=0.15,
                                        cover=0.04, long_material="SD40", tie_material="SR24")
    m.add_load_pattern("Dead", "Dead", 0.0)
    m.add_load_pattern("Live", "Live")
    m.add_load_pattern("EQX", "Seismic")
    m.add_linear_static_case("Dead", {"Dead": 1.0})
    m.add_linear_static_case("Live", {"Live": 1.0})
    if pdelta:
        m.add_pdelta_case("PD", {"Dead": 1.2, "Live": 1.0}) if hasattr(m, "add_pdelta_case") else None
        m.add_linear_static_case("EQX", {"EQX": 1.0}, stiffness_from="PD")
    else:
        m.add_linear_static_case("EQX", {"EQX": 1.0})
    m.add_frame_distributed_load("B0", "Dead", 30.0)
    m.add_point_load("P12", "Dead", (0, 0, -200.0))
    m.add_point_load("P12", "Live", (0, 0, -700.0))
    m.add_point_load("P0", "EQX", (50.0, 0, 0))
    m.add_combination("U1", {"Dead": 1.2, "Live": 1.6})
    m.add_combination("U2", {"Dead": 1.2, "Live": 1.0, "EQX": 1.0})
    return m, analyze(m)


def _ends(r, frame, case, k):
    ff = r.frame_forces(frame, case)
    return np.array([ff.forces[0, k], ff.forces[-1, k]]) * 1e3


def test_alignment_chart_sway():
    # Fig. R6.2.5.1(b): fixed - free 2.0; psi 1 - 1 about 1.32; both fixed 1.0
    assert SL.k_sway(0.0, SL.PSI_INF) == pytest.approx(2.0, abs=1e-4)
    assert SL.k_sway(1.0, 1.0) == pytest.approx(1.32, abs=0.005)
    assert SL.k_sway(0.0, 0.0) == 1.0
    assert SL.k_sway(SL.PSI_INF, SL.PSI_INF) > 100  # pinned - pinned: no sway stiffness
    # the chart's equation holds at the root
    k, a, b = SL.k_sway(2.0, 0.5), 2.0, 0.5
    x = math.pi / k
    assert (a * b * x * x - 36) / (6 * (a + b)) == pytest.approx(x / math.tan(x), abs=1e-6)


def test_nonsway_equations_by_hand():
    Pu, h, k, lu, r, EI = 1.5e6, 0.4, 1.0, 6.4, 0.12, 0.4 * EC * 0.4 ** 4 / 12
    Pc = math.pi ** 2 * EI / (k * lu) ** 2
    # double curvature (internal moments of opposite signs), M1/M2 = +0.5: Cm = 0.6 - 0.4 x 0.5 = 0.4;
    # M2,min = Pu (15 + 0.03 x 400) mm = 40.5 kN-m, less than M2 = 60
    d, Mc, M2, M2min, Cm, Pc_, negl, limit, unst = SL._nonsway(Pu, np.array([30e3, -60e3]), h, k, lu, r, EI, False)
    assert Pc_ == pytest.approx(Pc) and M2min == pytest.approx(Pu * (0.015 + 0.03 * 0.4))
    assert not negl and limit == pytest.approx(40.0)  # 34 + 12 x 0.5 = 40
    assert Cm == pytest.approx(0.4) and Mc == pytest.approx(max(1.0, 0.4 / (1 - Pu / (0.75 * Pc))) * 60e3)
    # M2,min over M2 (a small moment): M2,min with Cm 1.0 (6.6.4.5.4)
    d, Mc, M2, M2min, Cm, *_ = SL._nonsway(Pu, np.array([5e3, -10e3]), h, k, lu, r, EI, False)
    assert Cm == 1.0 and Mc == pytest.approx(1.0 / (1 - Pu / (0.75 * Pc)) * Pu * 0.027)
    # single curvature, equal ends: Cm 1.0, M2 = 120 kN-m over M2,min
    d, Mc, *_ = SL._nonsway(Pu, np.array([120e3, 120e3]), h, k, lu, r, EI, False)
    assert d == pytest.approx(1.0 / (1 - Pu / (0.75 * Pc))) and Mc == pytest.approx(d * 120e3)
    # short column (k lu / r = 20 <= 34 - 12 = 22 ... ): neglected (6.2.5.1b)
    out = SL._nonsway(Pu, np.array([120e3, 120e3]), h, 1.0, 2.4, 0.12, EI, False)
    assert out[6] and out[0] == 1.0 and out[1] == pytest.approx(120e3) and out[7] == pytest.approx(22.0)
    # unstable: Pu >= 0.75 Pc
    out = SL._nonsway(0.8 * Pc, np.array([120e3, 120e3]), h, k, lu, r, EI, False)
    assert out[8] and math.isinf(out[1])


def test_nonsway_column_from_the_model():
    m, r = _frame()
    m.design.slenderness.columns["C12"] = ColumnSlenderness(sway2=False, sway3=False)  # (set: not from Q)
    assert SL.auto_lu(m, "C12") == pytest.approx(7.0 - 0.6)  # less the beam's depth at the top
    res = {x.combo: x for x in SL.magnified(m, r, "C12")}
    a = res["U1"].axes["3"]
    P = 1.2 * -_ends(r, "C12", "Dead", 0) + 1.6 * -_ends(r, "C12", "Live", 0)
    M3 = 1.2 * _ends(r, "C12", "Dead", 5) + 1.6 * _ends(r, "C12", "Live", 5)
    Pu = P.max()
    beta = min(max((1.2 * -_ends(r, "C12", "Dead", 0)).max() / Pu, 0.0), 1.0)
    assert res["U1"].Pu == pytest.approx(Pu) and res["U1"].beta_dns == pytest.approx(beta)
    EI = 0.4 * EC * 0.4 ** 4 / 12 / (1 + beta)
    Pc = math.pi ** 2 * EI / 6.4 ** 2
    i_small = int(np.argmin(np.abs(M3)))
    M1, M2 = M3[i_small], M3[1 - i_small]
    Cm = 0.6 - 0.4 * (-(M1 / M2))
    M2min = Pu * (0.015 + 0.03 * 0.4)
    Mb, Cm = (M2min, 1.0) if M2min > abs(M2) else (abs(M2), Cm)
    delta = max(1.0, Cm / (1 - Pu / (0.75 * Pc)))
    assert a.k == 1.0 and a.klu_r == pytest.approx(6.4 / 0.12) and not a.sway
    assert (a.Pc, a.Cm, a.delta, a.Mc) == pytest.approx((Pc, Cm, delta, delta * Mb))
    # the design point is the magnified moment of each axis at Pu, and its D/C on the surface
    surf = IA.design_surface(m, "C12")
    a2 = res["U1"].axes["2"]
    assert IA.ratio(surf, Pu, a2.Mc, a.Mc) > IA.ratio(surf, Pu, 0.0, abs(M2))


def test_sway_column_and_p_delta():
    m, r = _frame()
    for c in ("C0", "C6", "C12"):
        m.design.slenderness.columns[c] = ColumnSlenderness(sway3=True)
    # psi at C12's top: one column 0.70 Ig / 7 over one beam 0.35 Ig / 6 along local 2 (= X); fixed base
    Icol, Ib = 0.4 ** 4 / 12, 0.3 * 0.6 ** 3 / 12
    psi = (0.70 * Icol / 7.0) / (0.35 * Ib / 6.0)
    assert SL.psi(m, "P12", "C12", "3") == pytest.approx(psi) and SL.psi(m, "Q12", "C12", "3") == 0.0
    k12 = SL.k_sway(psi, 0.0)
    res = {x.combo: x for x in SL.magnified(m, r, "C12")}
    a = res["U2"].axes["3"]
    assert a.sway and a.k == pytest.approx(k12)
    # delta_s = 1 / (1 - sum Pu / (0.75 sum Pc)), beta_ds = 0, each column's own k (psi of its top)
    cases = {"Dead": 1.2, "Live": 1.0, "EQX": 1.0}
    sPu = sum(max(sum(f * -_ends(r, c, n, 0) for n, f in cases.items())) for c in ("C0", "C6", "C12"))
    sPc = 0.0
    for c, top in (("C0", "P0"), ("C6", "P6"), ("C12", "P12")):
        beams = sum(0.35 * Ib / 6.0 for f in m.frames.values() if f.type == "Beam" and top in (f.point_i, f.point_j))
        k = SL.k_sway((0.70 * Icol / 7.0) / beams, 0.0)
        sPc += math.pi ** 2 * 0.4 * EC * Icol / (k * 6.4) ** 2
    ds = 1.0 / (1.0 - sPu / (0.75 * sPc))
    assert a.delta_s == pytest.approx(ds)
    # the ends: Mns + delta_s Ms (6.6.4.6.1), then 6.6.4.5 along the length with k 1.0 (6.6.4.6.4)
    Mns = 1.2 * _ends(r, "C12", "Dead", 5) + 1.0 * _ends(r, "C12", "Live", 5)
    Ms = _ends(r, "C12", "EQX", 5)
    ends = Mns + ds * Ms
    assert max(abs(a.M1), abs(a.M2)) == pytest.approx(np.abs(ends).max())
    assert a.Mc >= np.abs(ends).max() - 1e-6 and a.Mc > res["U2"].axes["3"].M_first
    # neglected when k lu / r <= 22 (6.2.5.1a): a typed k small enough
    m.design.slenderness.columns["C12"] = ColumnSlenderness(sway3=True, k3=0.4)
    a = {x.combo: x for x in SL.magnified(m, r, "C12")}["U2"].axes["3"]
    assert a.neglected and a.Mc == pytest.approx(a.M_first) and a.limit == 22.0
    # the lateral case solved with a P-Delta stiffness: delta_s 1 (6.6.4.6.2c)
    m2, r2 = _frame(pdelta=True)
    if "PD" not in m2.load_cases:
        pytest.skip("no P-Delta case in this build")
    m2.design.slenderness.columns["C12"] = ColumnSlenderness(sway3=True)
    a = {x.combo: x for x in SL.magnified(m2, r2, "C12")}["U2"].axes["3"]
    assert a.delta_s == 1.0 and any("P-Delta" in n for n in a.notes)


def test_sway_or_not_from_the_stability_index():
    """Auto (owner's ask): Q = sum Pu Delta_o / (Vus lc) <= 0.05 nonsway (ACI 318-19 6.6.4.3b).  The
    frame has no stories: the story's columns - the largest drift of their ends over their height
    and the sum of their shears under the lateral case, sum Pu of the combination."""
    m, r = _frame()
    th = max(abs(r.joint_displacement(t, "EQX")[0] - r.joint_displacement(b, "EQX")[0]) / 7.0
             for t, b in (("P0", "Q0"), ("P6", "Q6"), ("P12", "Q12")))
    V = abs(sum(r.frame_forces(c, "EQX").forces[-1, 1] for c in ("C0", "C6", "C12"))) * 1e3
    assert V == pytest.approx(50e3, rel=1e-6)  # (the 50 kN lateral load: all in the columns)
    f, how = SL.story_flexibility(m, r, "C12", "3")
    assert how == "columns" and f == pytest.approx(th / V)
    for combo, cases in (("U1", {"Dead": 1.2, "Live": 1.6}), ("U2", {"Dead": 1.2, "Live": 1.0, "EQX": 1.0})):
        sPu = sum(max(max(sum(fa * -_ends(r, c, n, 0) for n, fa in cases.items())), 0.0) for c in ("C0", "C6", "C12"))
        Q = sPu * th / V
        res = {x.combo: x for x in SL.magnified(m, r, "C12")}[combo]
        assert f"M3: Q {Q:.3f} {'> 0.05 sway' if Q > 0.05 else '<= 0.05 nonsway'}" in res.notes
        assert res.axes["3"].sway == (Q > 0.05)
    # no lateral load across local 3 (Y): Q not known - sway, on the safe side
    res = SL.magnified(m, r, "C12")[0]
    assert res.axes["2"].sway and any("no lateral load in Y" in n for n in res.notes)
    # a larger lateral flexibility: the same building sways (Q over 0.05)
    assert SL.Q_LIMIT == 0.05


def test_stability_index_from_the_story_tables():
    """A building with stories: the story's shear and axial force (columns and walls) and its drift
    from the story tables of the analysis."""
    from structstudio import analyze
    from structstudio.app.templates import new_building
    m = new_building(x_spacings=(6, 6), y_spacings=(6,), story_heights=(4.0, 3.5), grid_only=False)
    m.add_load_pattern("EX", "Seismic")
    m.add_linear_static_case("EX", {"EX": 1.0})
    cols = [n for n, f in m.frames.items() if f.type == "Column"]
    for n in cols:
        f = m.frames[n]
        if max(m.points[f.point_i].z, m.points[f.point_j].z) == pytest.approx(4.0):
            m.add_point_load(f.point_j if m.points[f.point_j].z > m.points[f.point_i].z else f.point_i, "EX",
                             (20.0, 0, 0))
    m.add_combination("UX", {"Dead": 1.2, "Live": 1.0, "EX": 1.0})
    r = analyze(m)
    c = next(n for n in cols if max(m.points[m.frames[n].point_i].z, m.points[m.frames[n].point_j].z) == 4.0)
    sh = next(x for x in r.story_shears("EX") if x["Story"] == "Story1")
    dr = next(x for x in r.story_drifts("EX") if x["Story"] == "Story1" and x["Direction"] == "X")
    f, how = SL.story_flexibility(m, r, c, "3")  # (local 2 of a column = X)
    assert how == "stories" and f == pytest.approx(dr["Drift"] / (abs(sh["VX"]) * 1e3))
    P = abs(next(x for x in r.story_shears("UX") if x["Story"] == "Story1")["P"]) * 1e3
    assert SL.story_axial(m, r, c, "UX", {}, SL._Forces(m, r)) == pytest.approx(P)


def test_combination_parts_and_limits():
    m, r = _frame()
    assert SL.case_kind(m, "EQX") == "sway" and SL.case_kind(m, "Live") == "gravity"
    assert SL.is_sustained(m, "Dead") and not SL.is_sustained(m, "Live")
    m.add_combination("ENV", {"U1": 1.0, "U2": 1.0}, type="Envelope")
    assert SL.case_sets(m, "ENV") == [{"Dead": 1.2, "Live": 1.6}, {"Dead": 1.2, "Live": 1.0, "EQX": 1.0}]
    labels = [x.combo for x in SL.magnified(m, r, "C12", cases=["ENV"])]
    assert labels == ["ENV (1)", "ENV (2)"]
    m.add_combination("SR", {"U1": 1.0}, type="SRSS")
    out = SL.magnified(m, r, "C12", cases=["SR"])
    assert not out[0].axes and "cannot be told apart" in out[0].notes[0]
    with pytest.raises(SL.SlenderError):
        SL.magnified(m, r, "B0")  # (a beam: not vertical)


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_window_slenderness_kept_in_the_model(app):
    from structstudio.app.document import Document
    from structstudio.app.interaction_dialog import InteractionDialog
    m, r = _frame()
    doc = Document(m)
    doc.results = r
    dl = InteractionDialog(m, ["C12", "C0"], r, doc=doc)
    rows = dl.table.rowCount()
    assert rows == 2 and dl.table.item(0, 1).text() == "Mc" and "sway or not by Q" in dl.sinfo.text()
    dc0 = {dl.table.item(i, 0).text(): float(dl.table.item(i, 5).text()) for i in range(rows)}
    assert dl.sway3.currentIndex() == 0 and "M3: Q " in dl.table.item(0, 8).text()  # auto: from Q
    dl.sway3.setCurrentIndex(2)  # set to sway about M3: delta_s x delta shown, the D/C of U2 up
    u2 = next(i for i in range(dl.table.rowCount()) if dl.table.item(i, 0).text() == "U2")
    assert " x " in dl.table.item(u2, 7).text() and float(dl.table.item(u2, 5).text()) > dc0["U2"]
    dl.lu.setValue(5.0)
    assert "lu 5.000" in dl.sinfo.text()
    dl.accept()
    rec = doc.model.design.slenderness.columns["C12"]
    assert rec.sway3 and rec.lu == pytest.approx(5.0) and doc.results is r  # (the results are kept)
    doc.undo()
    assert "C12" not in doc.model.design.slenderness.columns
