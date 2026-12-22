"""EN 1998-3:2005 Annex A hinges of concrete beams and columns (21 Dec 2026; the owner asked for
standards beyond DPT 1303-57 in Auto and in Define).  Expected values: the standard's expressions
typed again here from the printed text - (A.1), (A.2), (A.3), (A.10a), A.3.2.3 - with the numbers
by hand, and the yield curvature of a cracked elastic section solved in closed form (a quadratic)
apart from the program's fibre solution."""
from __future__ import annotations

import math
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))

from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.design import hinges_en1998_3 as EN  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ------------------------------------------------------------------ the expressions
def test_a1_by_hand():
    # gamma_el 1.5, nu 0.2, w 0.10, w' 0.08, fc 25 MPa, Lv/h 4, alpha rho_sx fyw/fc 0.05, rho_d 0
    hand = 1 / 1.5 * 0.016 * 0.3 ** 0.2 * (0.08 / 0.10 * 25) ** 0.225 * 4 ** 0.35 * 25 ** 0.05 * 1.25 ** 0
    assert EN.theta_um(1.5, 0.2, 0.10, 0.08, 25.0, 4.0, 0.05) == pytest.approx(hand, rel=1e-12)
    # the floors 0.01 and Lv/h at most 9
    assert EN.theta_um(1.0, 0.0, 0.0, 0.0, 25.0, 12.0, 0.0) == pytest.approx(
        0.016 * (0.01 / 0.01 * 25) ** 0.225 * 9 ** 0.35, rel=1e-12)


def test_a3_by_hand():
    hand = 1 / 1.8 * 0.0145 * 0.25 ** 0.2 * (0.08 / 0.10) ** 0.3 * 25 ** 0.2 * 4 ** 0.35 * 25 ** 0.05 * 1.275 ** 0
    assert EN.theta_um_pl(1.8, 0.2, 0.10, 0.08, 25.0, 4.0, 0.05) == pytest.approx(hand, rel=1e-12)


def test_a2_by_hand():
    # sh 0.15, bo = ho = 0.33, four bars around at 0.30 apart (sum bi^2 = 4 x 0.09)
    hand = (1 - 0.15 / 0.66) * (1 - 0.15 / 0.66) * (1 - 0.36 / (6 * 0.33 * 0.33))
    assert EN.alpha_confinement(0.15, 0.33, 0.33, 0.36) == pytest.approx(hand, rel=1e-12)


def test_a10a_by_hand():
    # phi_y 0.008/m, Lv 1.5, av 1, z 0.3, h 0.4, eps_y 0.002, d 0.35, d' 0.05, dbL 0.02, fy 400, fc 28
    hand = 0.008 * (1.5 + 0.3) / 3 + 0.0014 * (1 + 1.5 * 0.4 / 1.5) + 0.002 / 0.3 * 0.02 * 400 / (6 * math.sqrt(28))
    assert EN.theta_y_a10a(0.008, 1.5, 1.0, 0.3, 0.4, 0.002, 0.35, 0.05, 0.02, 400.0, 28.0) == pytest.approx(
        hand, rel=1e-12)


# ------------------------------------------------------------------ the yield curvature
def test_yield_curvature_of_a_cracked_section_in_closed_form():
    """0.4 x 0.4, 3 bars top, 3 bottom, 2 at mid-depth (DB20), P = 0: with linear concrete (no
    tension) and elastic bars, N = 0.5 Ec b c^2 (1 - rho) + sum As Es (c - d_i) = 0 (a quadratic
    in c), then phi_y = eps_y / (d - c)."""
    b = h = 0.4
    A = math.pi * 0.02 ** 2 / 4
    top, mid, bot = 0.05, 0.20, 0.35  # depths from the compression face
    bars = [(0.2 - top, z, A) for z in (-0.15, 0, 0.15)] + [(0.0, z, A) for z in (-0.15, 0.15)] + \
        [(0.2 - bot, z, A) for z in (-0.15, 0, 0.15)]
    outline = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]
    Es, Ec, fy = 200e9, 25e9, 400e6
    rho = 8 * A / (b * h)
    qa = 0.5 * Ec * b * (1 - rho)
    qb = Es * 8 * A
    qc = -Es * A * (3 * top + 2 * mid + 3 * bot)
    c = (-qb + math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)
    hand = fy / Es / (bot - c)
    got = EN.yield_curvature(outline, bars, fy, Es, Ec, 0.0, 0.0)
    assert got == pytest.approx(hand, rel=0.01)


# ------------------------------------------------------------------ a column of the model
def _portal():
    from test_qa_hingedisp_20261221 import _portal as p
    return p()


def test_column_values_hang_together():
    m = _portal()
    sp, sn = EN.column_values(m, "C0", 200e3, 2.6, EN.ENOptions(), (1.0, 1.0), "M3")
    cs = __import__("structstudio.design.interaction", fromlist=["column_section"]).column_section(m, "C0")
    fy, fc = cs.fy / 1e6, cs.fc / 1e6
    assert sp.Lv == pytest.approx(1.3) and sp.h == pytest.approx(0.4)
    assert sp.nu == pytest.approx(200e3 / (0.4 * 0.4 * cs.fc), rel=1e-9)
    ty = EN.theta_y_a10a(sp.phi_y, sp.Lv, 1.0, sp.d - sp.d_c, sp.h, cs.fy / cs.Es, sp.d, sp.d_c, sp.dbL, fy, fc)
    assert sp.theta_y == pytest.approx(ty, rel=1e-12)
    assert sp.theta_u == pytest.approx(sp.theta_y + sp.theta_pl, rel=1e-12)  # (A.3: the plastic part)
    assert sp.sd_pl == pytest.approx(max(0.75 * sp.theta_u - sp.theta_y, 0.0), rel=1e-12)  # A.3.2.3
    assert sp.My == pytest.approx(HD.mn_at(cs, 200e3, 0.0), rel=1e-9)
    assert sp.dbL == pytest.approx(0.02, rel=1e-6) and 0.0 < sp.alpha < 1.0
    # without detailing for earthquake resistance: / 1.2 (A.3.2.2(3))
    sn2, _ = EN.column_values(m, "C0", 200e3, 2.6, EN.ENOptions(detailing=False), (1.0, 1.0), "M3")
    assert sn2.theta_pl == pytest.approx(sp.theta_pl / 1.2, rel=1e-12)
    # secondary: gamma_el 1.0 instead of 1.8
    s3, _ = EN.column_values(m, "C0", 200e3, 2.6, EN.ENOptions(primary=False), (1.0, 1.0), "M3")
    assert s3.theta_pl == pytest.approx(sp.theta_pl * 1.8, rel=1e-12)
    # (A.1): the total by (A.1) with gamma_el 1.5, the plastic part the total less theta_y
    s4, _ = EN.column_values(m, "C0", 200e3, 2.6, EN.ENOptions(expression="A.1"), (1.0, 1.0), "M3")
    assert s4.theta_pl == pytest.approx(max(s4.theta_u - s4.theta_y, 0.0), rel=1e-12) and s4.theta_u > 0


# ------------------------------------------------------------------ Auto and the analysis
def test_auto_en_makes_hinges_and_the_push_runs():
    from structstudio import analyze
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    opt = HD.AutoOptions(standard="EN 1998-3")
    rep = HD.auto_hinges(m, list(m.frames), opt, grav)
    assert not rep.skipped and len(rep.hinges) == 2 + 8
    assert any("EN 1998-3 Annex A" in n for n in rep.notes)
    HD.apply(m, rep, opt)
    p = m.hinge_properties["C0-M3-I"]
    h = next(x for x in rep.hinges if x.name == "C0-M3-I")
    a, b, c, io, ls, cp = h.params
    assert p.points == [(0.0, 1.0), (a, 1.0), (a, 0.0), (a, 0.0)] and p.acceptance == (0.0, ls, cp)
    assert p.generated.startswith("Auto (EN 1998-3 Annex A)") and p.pm_interaction
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), n_steps=30))
    r = analyze(m, ["Modal", "NLGRAV", "PUSH+X"])
    assert len(r.pushover_curve("PUSH+X")) > 10


def test_define_source_en_takes_each_member(app):
    """A hinge of Source EN 1998-3 on a column: its curve and limits are those of the member end
    (Generated... lists them; the analysis uses them)."""
    from structstudio import analyze
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.model.nonlinear import FrameHingeAssignment
    m = _portal()
    doc = Document(m)
    d = HG.HingePropertiesDialog(doc)
    d.add()
    d.source.setCurrentIndex(d.source.findData("EN 1998-3"))
    d.t_member.setCurrentIndex(d.t_member.findData("column"))
    d.t_p.setValue(0.05)
    assert d.yield_member.isChecked() and not d.yield_member.isEnabled()
    assert not d.t_expr.isHidden() and d.t_rho_t.isHidden() and d.t_mode.isHidden()
    d._store()
    name = d.current
    p = d.props[name]
    assert p.table["standard"] == "EN 1998-3" and p.table["member"] == "column" and p.yield_from_member
    d.accept()
    for c in ("C0", "C6"):
        doc.model.frames[c].hinges = [FrameHingeAssignment(name, 0.0)]
    rows = HD.generated_hinges(doc.model)
    assert len(rows) == 2 and all("theta_y" in r["values"] for r in rows)
    cs = __import__("structstudio.design.interaction", fromlist=["column_section"]).column_section(doc.model, "C0")
    sp, _ = EN.member_hinge(doc.model, "C0", "I", "M3", p.table)
    assert sp.nu == pytest.approx(0.05, rel=1e-9) and sp.My == pytest.approx(HD.mn_at(cs, 0.05 * cs.Ag * cs.fc, 0.0))
    g = HG.GeneratedHingesDialog(doc.model)
    # (22 Dec 2026) the limits it is built with, read only, named as EN 1998-3 names them (was a text column)
    lab = [g.detail.item(i, 0).text() for i in range(g.detail.rowCount())]
    k = lab.index("NC plastic (rad)")
    assert float(g.detail.item(k, 1).text()) > 0 and "DL plastic (rad)" in lab
    # the analysis builds it from the member: the hinge's B and its NC plastic rotation
    from structstudio.engine.nonlinear.builder import NonlinearBuilder
    from structstudio.engine.assembly import Assembler
    from structstudio.mesh.mesher import build_analysis_model
    am = build_analysis_model(doc.model)
    bld = NonlinearBuilder(doc.model, am, Assembler(am))
    fe = next(f for f in bld.asm.frames if f.el.object == "C0")
    hg = bld.hinge(doc.model.hinge_properties[name], fe, "I", doc.model.frames["C0"])
    assert hg.backbone_points[0][1] == pytest.approx(sp.My, rel=1e-9)
    assert hg.acceptance == pytest.approx((0.0, sp.sd_pl, sp.theta_pl))
    HD.setup_cases(doc.model, HD.CaseOptions(directions=("+X",), n_steps=20))
    assert analyze(doc.model, ["Modal", "NLGRAV", "PUSH+X"]).pushover_curve("PUSH+X")


def test_auto_window_offers_the_standards(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    d = HG.AutoHingesDialog(Document(_portal()))
    # (22 Dec 2026, changed on purpose: ASCE 41-06 / 41-13 added after the two; then 41-17)
    # (22 Dec 2026, changed on purpose - owner: concrete's standard, the newest first; steel's its own list)
    assert [d.standard.itemData(i) for i in range(d.standard.count())] == ["ASCE 41-17", "DPT 1303-57", "EN 1998-3",
                                                                          "ASCE 41-13", "ASCE 41-06"]
    assert [d.steel_std.itemData(i) for i in range(d.steel_std.count())] == ["AISC 342-22", "ASCE 41-17", "ASCE 41-13"]
    # (22 Dec 2026, changed on purpose - owner: the details are in tabs under Advanced)
    en_tab = d.tabs.indexOf(d.tabs.f_en.parentWidget())
    assert d.tabs.isHidden() and not d.tabs.isTabVisible(en_tab)
    d.advanced.setChecked(True)
    d.standard.setCurrentIndex(d.standard.findData("EN 1998-3"))
    assert not d.tabs.isHidden() and d.tabs.isTabVisible(en_tab) and "EN 1998-3 Annex A" in d.standard.toolTip()
