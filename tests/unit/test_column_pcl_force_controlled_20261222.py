"""22 Dec 2026 - steel columns with axial load of 50 % of PCL or more are force controlled (ASCE 41-13 9.4.2.4.3
item 2; Table 9-6 note b).  PCL (9.4.2.3.2 item 2): AISC 360 with phi 1 and the lower-bound yield strength - here
fy - by E3 about the weaker axis, K x the member's length (the hinges' buckling_k).  The hinge results give P/PCL
(compression +) and the flag; the window lists them.  Answers by hand."""
from __future__ import annotations

import math
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_etabs_hinge_data_20261223 import _cant, _push  # noqa: E402

from structstudio.model.nonlinear import HingeProperty  # noqa: E402

H, B, TF, TW, L = 0.4, 0.2, 0.016, 0.008, 3.0  # (_cant's steel I and column; fy 275 MPa, E 200 GPa)


def _pcl(K):
    """PCL by hand: AISC 360-10 E3 about the weaker axis with E7 for the slender web (h/tw = 46 > 1.49
    sqrt(E/Fy) = 40.2): be = 1.92 t sqrt(E/f) (1 - 0.34 / (b/t) sqrt(E/f)) <= b with f = Fcr at Q = 1 (E7.2a),
    Q = Aeff / A, Fcr = Q 0.658^(Q Fy / Fe) Fy where KL/r <= 4.71 sqrt(E / (Q Fy)), else 0.877 Fe."""
    A = 2 * B * TF + (H - 2 * TF) * TW
    Iy = 2 * TF * B ** 3 / 12 + (H - 2 * TF) * TW ** 3 / 12
    r = math.sqrt(Iy / A)
    Fy, E = 275e3, 200e6
    Fe = math.pi ** 2 * E / (K * L / r) ** 2
    f = 0.658 ** (Fy / Fe) * Fy if Fy / Fe <= 2.25 else 0.877 * Fe
    h = H - 2 * TF
    be = min(h, 1.92 * TW * math.sqrt(E / f) * (1 - 0.34 / (h / TW) * math.sqrt(E / f)))
    Q = (A - (h - be) * TW) / A
    Fcr = Q * 0.658 ** (Q * Fy / Fe) * Fy if K * L / r <= 4.71 * math.sqrt(E / (Q * Fy)) else 0.877 * Fe
    return Fcr * A


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _run(K=1.0, steel=True, n=30, target=0.06):
    p = HingeProperty("PS", "PARS", yield_from_member=True, use_yield_deformation=True, buckling_k=K)
    m, top = _cant(p, steel=steel, force=(1.0, 0, -12.0))
    if not steel:
        p.yield_from_member, p.use_yield_deformation = False, False
        p.par = {"sf_Pt": 2000.0, "sf_Pc": 2000.0, "sf_M2": 200.0, "sf_M3": 200.0, "dsf_Pt": 0.001, "dsf_Pc": 0.001,
                 "dsf_M2": 0.01, "dsf_M3": 0.01}
    return m, _push(m, top, target, n=n)


def test_p_over_pcl_and_the_flag():
    """Each step: P/PCL = compression / PCL; force controlled from 0.5 on; PCL by hand (K 1: 2032.48 kN)."""
    m, r = _run()
    rows = [r.hinge_results("PUSH", k)[0] for k in range(len(r.pushover_curve("PUSH")) - 1)]
    pcl = rows[0]["PCL"]
    assert pcl == pytest.approx(_pcl(1.0), rel=1e-9)
    seen = set()
    for h in rows:
        want = max(0.0, -h["P"]) / pcl
        assert h["P/PCL"] == pytest.approx(want, rel=1e-9, abs=1e-12)
        assert h["ForceControlled"] == (want >= 0.5)
        seen.add(h["ForceControlled"])
    assert seen == {True, False}  # (the vertical load is 12 x the lateral: it passes 0.5 PCL in the push)


def test_k_from_the_hinges_and_no_check_elsewhere():
    """K 2 doubles the length: PCL by hand (1025.29 kN, the web no longer slender at that stress); a member
    not of steel - no check."""
    _m, r1 = _run(K=1.0, n=4, target=0.004)
    _m, r2 = _run(K=2.0, n=4, target=0.004)
    p1, p2 = r1.hinge_results("PUSH", 0)[0]["PCL"], r2.hinge_results("PUSH", 0)[0]["PCL"]
    assert p1 == pytest.approx(_pcl(1.0), rel=1e-9) and p2 == pytest.approx(_pcl(2.0), rel=1e-9)
    assert r2.hinge_results("PUSH", 0)[0]["PCL_K"] == 2.0
    _m, r3 = _run(steel=False, n=4, target=0.004)
    assert "P/PCL" not in r3.hinge_results("PUSH", 0)[0]


def test_the_window_lists_p_over_pcl(app):
    from structstudio.app.document import Document
    from structstudio.app.hinge_dialogs import HingeResultsDialog
    m, r = _run(n=20)
    doc = Document(m)
    doc.results = r
    d = HingeResultsDialog(doc, None)
    heads = [d.table.horizontalHeaderItem(c).text() for c in range(d.table.columnCount())]
    assert "P/PCL" in heads and "ASCE 41" in heads
    rows = HingeResultsDialog._summary([dict(x, ForceControlled=True) for x in r.hinge_results("PUSH", -1)])
    assert "force-controlled (P >= 0.5 PCL) 1" in rows
    d.deleteLater()
