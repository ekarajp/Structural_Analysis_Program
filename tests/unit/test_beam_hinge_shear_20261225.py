"""(25 Dec 2026, found while the gravity V was being put in the lists - Codex 5.1) A concrete beam's hinge by ASCE 41-17 Table 10-7:
V = Vgravity + (Mn+ + Mn-) / clear span, at each end its own bars, stirrups and gravity shear.  The property took V without the
gravity part, and the bars of end I at both ends (Auto Hinges had both right)."""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.mesh.mesher import build_analysis_model  # noqa: E402
from structstudio.model import Model  # noqa: E402
from test_auto_hinge_options_20261222 import _mixed  # noqa: E402
from test_beam_rebar import _bars, _span  # noqa: E402
from structstudio.model.beam_rebar import write_span  # noqa: E402

FC, FY, B, H = 28e6 * 1.5, None, 0.3, 0.6


def _model(w=0.0, **bars):
    """The portal of 6 m (columns 0.4 m deep: clear span 5.6 m) with ``w`` kN/m of dead load on its beam."""
    m = _mixed()
    if bars:
        write_span(m, _span(m, "B0"), _bars(**bars))
    if w:
        m.add_frame_distributed_load("B0", "Dead", w)
    return m


def _prop(**inputs):
    p = HL.recommended_kinds()[("Beam", False, False)][0]
    p.table["inputs"] = dict(p.table.get("inputs") or {}, **inputs)
    return p


def _on(m, end="I", **inputs):
    return HL.member_curve(m, build_analysis_model(m), "B0", _prop(**inputs), "M3", end)


def test_v_by_hand():
    """Statics: the two end shears of the beam's own weight are together 24 kN/m3 x 0.3 x 0.6 x (6 - 0.4) = 24.192 kN."""
    m = _model()
    a, b = _on(m, "I"), _on(m, "J")
    assert a["used"]["Vg"] + b["used"]["Vg"] == pytest.approx(24192.0, rel=1e-6)
    for d in (a, b):
        assert d["used"]["V"] == pytest.approx(d["used"]["Vg"] + (d["pos"]["My"] + d["neg"]["My"]) / 5.6, rel=1e-9)


@pytest.mark.parametrize("w", (0.0, 40.0, 100.0, 160.0))
def test_the_row_at_the_shear_there_is(w):
    """Table 10-7 i, conforming, (rho - rho') / rho_bal <= 0: a 0.025, b 0.05, IO 0.010, CP = b for V / (bw d sqrt f'c) <= 3 (psi),
    0.02, 0.04, 0.005 for >= 6; between them in proportion."""
    m = _model(w)
    d = _on(m, "J", stirrups="yes", beam_condition="i", rho=0.0)
    dist = H / 2 + 0.253  # (d to the bottom bars' centre; the top bars': 0.551)
    x = d["used"]["V"] / (B * dist * math.sqrt(FC / 6894.757) * 6894.757)
    k = min(max((x - 3.0) / 3.0, 0.0), 1.0)
    assert d["pos"]["points"][1][0] == pytest.approx(0.025 - 0.005 * k, rel=2e-3)
    assert d["pos"]["points"][3][0] == pytest.approx(0.05 - 0.01 * k, rel=2e-3)
    if w == 160.0:
        assert k > 0.3  # (without the gravity part: V / ... 0.7, the first row)


def test_a_beam_whose_gravity_shear_makes_it_fail_in_shear():
    """Vn 323.5 kN; 64.5 kN by its hinges alone (flexure), 64.5 + about 280 with the gravity shear: condition ii, a 0.003."""
    m = _model(95.0)
    d = _on(m, "I")
    assert d["used"]["V"] > 323.5e3 and d["used"]["beam_condition"] == "ii" and d["pos"]["points"][1][0] == pytest.approx(0.003)
    assert _on(m, "I", V=64.5)["used"]["beam_condition"] == "i"


def test_the_same_as_auto_hinges():
    m = _model(30.0, top_start=(3, "DB20"), top_end=(5, "DB25"), bottom_end=(3, "DB16"))
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m, "ASCE 41-17"))
    rep = HD.auto_hinges(m, ["B0"], HD.AutoOptions(standard="ASCE 41-17", pm_columns=False, fc_factor=1.5, fy_factor=1.25), grav)
    got = {h.end: h for h in rep.hinges}
    a, b = _on(m, "I"), _on(m, "J")
    for end, d in (("I", a), ("J", b)):
        assert d["used"]["V"] == pytest.approx(got[end].used["V"], rel=1e-9) and d["used"]["rho"] == pytest.approx(got[end].used["rho"])
        assert d["pos"]["points"][1][0] == pytest.approx(got[end].params[0]) and d["neg"]["points"][1][0] == pytest.approx(got[end].params_neg[0])
    # by hand: (rho - rho') / rho_bal of the ends is as their bars: J has 5-DB25 where I has 3-DB20 on top
    assert abs(b["used"]["rho"][1]) > 1.8 * abs(a["used"]["rho"][1])


def test_the_analysis_builds_it_so():
    from structstudio.engine.nonlinear.hinge_place import generated
    from structstudio.engine.solvers import Engine
    m = _model(95.0)
    p = _prop()
    p.name = "H"
    m.hinge_properties["H"] = p
    for x in (0.0, 1.0):
        m.assign_hinge("B0", "H", x)
    am = build_analysis_model(m)
    rows = generated(m, am, Engine(m, am).asm)
    assert [r["error"] for r in rows] == [None, None]
    for r, end in zip(rows, "IJ"):
        assert r["used"]["points"][1][0] == pytest.approx(_on(m, end)["pos"]["points"][1][0], rel=1e-9) == pytest.approx(0.003, rel=1e-6)


def test_the_grey_values_are_of_both_ends():
    pytest.importorskip("PySide6")
    from structstudio.app.document import Document
    from structstudio.app.standard_marks import standard_values
    m = _model(95.0, top_start=(3, "DB20"), top_end=(5, "DB25"), bottom_end=(3, "DB16"))
    p = _prop()
    p.name = "H"
    m.hinge_properties["H"] = p
    v = standard_values(Document(m), p)
    ends = [_on(m, e)["neg"]["points"][1][0] for e in "IJ"]
    assert v["neg"]["C"] == pytest.approx((min(ends), max(ends)))


def test_an_older_file_says_so():
    m = _model()
    p, q = _prop(), HL.recommended_kinds()[("Beam", True, False)][0]
    p.name, q.name = "HC", "HS"
    m.hinge_properties.update(HC=p, HS=q)
    m.assign_hinge("B0", "HC", 0.0)
    m.assign_hinge("SB", "HS", 0.0)

    def said(v):
        return [x for x in Model.from_dict(json.loads(json.dumps({**m.to_dict(), "schema_version": v}))).older_hinges if "gravity shear" in x]
    assert said("2.24") == [] and len(said("2.23")) == 1 and said("2.23")[0].endswith("run the analysis again: HC")
