"""24 Dec 2026 (owner: do the next set) - the Parametric P-M2-M3 hinge (CSI Technical Note "Parametric P-M2-M3
Hinge Model", Aug. 2020; ETABS 21 Help, the parametric hinge forms): the steel and concrete yield surfaces,
e-p-p and trilinear (Mroz) behaviour, strength loss from the bending deformations, cyclic (energy)
degradation, the scale factors from the member and the window.  Expected values by hand."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_etabs_hinge_data_20261223 import _cant, _push  # noqa: E402

from structstudio.engine.nonlinear.pmm_hinge import ParametricHinge  # noqa: E402
from structstudio.model.nonlinear import HingeProperty  # noqa: E402

A = 2 * 0.2 * 0.016 + 0.368 * 0.008
Z33 = 0.2 * 0.016 * (0.4 - 0.016) + 0.008 * 0.368 ** 2 / 4
FY = 275e3
SF = dict(Pt=1000.0, Pc=1000.0, M2=50.0, M3=100.0)
DSF = dict(Pt=1e-3, Pc=1e-3, M2=0.01, M3=0.01)


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _walk(h, path):
    out = []
    for th in path:
        q, _K = h.set_trial([0.0, 0.0, th])
        h.commit()
        out.append(q.copy())
    return out


def _on(h, z):
    """f of the formula's surface at the normalised point z (0 on it): P / Pt or P / Pc (concrete: P / Pc both
    ways), M2 / M2 SF, M3 / M3 SF.  (Changed on purpose 22 Dec 2026, second round: the hinge's surface function is
    f(forces) now - the exact formula; fz, its version with |x| rounded at 0, was removed.)"""
    z = np.array(z, float)
    Pr = h.sf["Pc"] if (h.kind == "concrete" or z[0] < 0) else h.sf["Pt"]
    return h.f(z * np.array([Pr, h.sf["M2"], h.sf["M3"]]))


def test_steel_surface_equations():
    # (changed on purpose 22 Dec 2026: the hinge's surface function is fz now (the smooth gauge was removed);
    # the same points, f 0 on the surface - |x| is rounded within eps^2 / 2 = 5e-7 of the axes)
    h = ParametricHinge("I", {}, SF, DSF, kh=(1e9, 1e8, 1e8))
    # P-M plane: (P/PY0)^2 + (M/MY0)^1.1 = 1; M2-M3: (M2/M2Y)^1.4 + (M3/M3Y)^1.4 = 1 (Help's defaults)
    p = 0.5
    m = (1 - p ** 2.0) ** (1 / 1.1)
    assert _on(h, [p, 0.0, m]) == pytest.approx(0.0, abs=1e-12)
    assert _on(h, [-p, m, 0.0]) == pytest.approx(0.0, abs=1e-12)
    a = 0.5 ** (1 / 1.4)
    assert _on(h, [0.0, a, a]) == pytest.approx(0.0, abs=1e-12)


def test_concrete_surface_about_the_balance_point():
    # (changed on purpose 22 Dec 2026: fz in place of the removed gauge, as above)
    h = ParametricHinge("I", {"pb": 0.4}, SF, DSF, kh=(1e9, 1e8, 1e8), kind="concrete")
    # (|P - PB| / (PY0 - PB))^2 + (M / MY0)^1.1 = 1, PB = -0.4 Pc: full M at PB, none at Pt and -Pc
    assert _on(h, [-0.4, 0.0, 1.0]) == pytest.approx(0.0, abs=1e-12)
    w = (0.2 + 0.4) / (1.0 + 0.4)
    assert _on(h, [0.2, 0.0, (1 - w ** 2) ** (1 / 1.1)]) == pytest.approx(0.0, abs=1e-12)
    assert _on(h, [1.001, 0.0, 0.0]) == np.inf  # (past PY0 in tension: outside the surface)


def test_concrete_surface_when_tension_and_compression_differ():
    """22 Dec 2026 (Codex E1 C1): |P - PB| / (PY0 - PB) in forces when Pt != Pc.  Pt 1000, Pc 5000, PB 0.4 Pc =
    2000 N in compression: at P = 0, w = 2000 / (2000 + 1000) = 2/3; at P = -1000 (between PB and 0),
    w = 1000 / 3000; at P = +500, w = 2500 / 3000.  (Before: the tension side was measured in Pt units against
    PB in Pc units - w 0.286 at P = 0.)"""
    sf = dict(Pt=1000.0, Pc=5000.0, M2=50.0, M3=100.0)
    h = ParametricHinge("I", {"pb": 0.4}, sf, DSF, kh=(1e9, 1e8, 1e8), kind="concrete")
    for P, w in ((0.0, 2 / 3), (-1000.0, 1 / 3), (500.0, 2.5 / 3), (-3500.0, 1.5 / 3)):
        m = (1 - w ** 2) ** (1 / 1.1)
        z0 = P / sf["Pc"]  # (concrete: normalised by Pc both ways)
        # (|x| is rounded within eps^2 / 2 = 5e-7 at the balance point: f within 1e-4 here)
        assert _on(h, [z0, 0.0, m]) == pytest.approx(0.0, abs=1e-9), P


def test_trilinear_mroz_hardening_and_reversal():
    """U / B 1.2 at a plastic rotation 2 x 0.01: the moment 100 (1 + 0.2 theta_p / 0.02) up to 120, then flat;
    reversed at 0.01 (110, back force 0.1): elastic down to (0.1 - 1) x 100 = -90 (Mroz: Y moves, size 2)."""
    h = ParametricHinge("I", {"curve": "trilinear", "u": 1.2, "u3": 2.0, "u2": 2.0, "uT": 2.0, "uC": 2.0}, SF, DSF,
                        kh=(1e9, 1e8, 1e8))
    q = _walk(h, np.linspace(0, 0.01, 11))
    tp = h.C["ep"][2]
    assert q[-1][2] == pytest.approx(100 * (1 + 0.2 * tp / 0.02), rel=1e-6)
    h2 = ParametricHinge("I", {"curve": "trilinear", "u": 1.2, "u3": 2.0, "u2": 2.0, "uT": 2.0, "uC": 2.0}, SF, DSF,
                         kh=(1e9, 1e8, 1e8))
    _walk(h2, np.linspace(0, 0.01, 11))
    out = _walk(h2, np.linspace(0.01, -0.02, 61))
    ms = [o[2] for o in out]
    first_neg_plastic = min(m for m in ms if m < 0)
    assert first_neg_plastic == pytest.approx(-120.0, abs=0.01)  # (the last step just short of U)
    # the reverse yield at (alpha - 1): alpha 0.1 -> -90
    k = next(i for i, m in enumerate(ms) if m < -89.0)
    assert ms[k] == pytest.approx(-90.0, abs=1.0)
    q = _walk(ParametricHinge("I", {"curve": "trilinear", "u": 1.2, "u3": 2.0}, SF, DSF, kh=(1e9, 1e8, 1e8)),
              np.linspace(0, 0.05, 51))
    assert q[-1][2] == pytest.approx(120.0, rel=1e-6)


def test_strength_loss_to_d_and_failure_at_e():
    """C at 10 x 0.01 (axis 3 only: the ellipse is D3 / D3C), D / C 1.5, D / B 0.2: from 100 at C down to 20 at
    15 x 0.01 (at 12.5 x 0.01 half way: 60, a step behind - the loss is set when a step is kept), and at E (20 x
    0.01) the hinge fails."""
    h = ParametricHinge("I", {"loss": "independent", "c3": 10.0, "c2": 10.0, "dc": 1.5, "dB_bend": 0.2,
                              "dB_axial": 0.2, "e3": 20.0, "e2": 20.0}, SF, DSF, kh=(1e9, 1e8, 1e8))
    q = _walk(h, np.linspace(0, 0.125, 126))
    assert h.C["lost"] and q[-1][2] == pytest.approx(100 * (1 - 0.8 * 0.5), rel=3e-2)
    q = _walk(h, np.linspace(0.125, 0.17, 46))
    assert q[-1][2] == pytest.approx(20.0, rel=1e-3)
    _walk(h, np.linspace(0.17, 0.21, 41))
    assert h.C["failed"] and h.state_and_performance()[0] == ">E"


def test_cyclic_degradation_lowers_the_unloading_stiffness():
    p = {"cyclic": "user", "cyc_defs": [0.0, 1.0, 2.0, 3.0, 20.0], "cyc_f": [1.0, 0.5, 0.5, 0.5, 0.5]}
    h = ParametricHinge("I", p, SF, DSF, kh=(1e9, 1e8, 1e8))
    _walk(h, np.linspace(0, 0.03, 31))
    kd = h.C["kd"][2]
    # e = 0.5 at 3 x SF: kd = F / ((1 - e) dp) with the largest plastic rotation
    assert kd == pytest.approx(100.0 / (0.5 * h.C["dpmax"][2]), rel=1e-9)
    q0 = h.C["q"][2]
    q1 = _walk(h, [0.0299])[0][2]
    assert q1 == pytest.approx(q0 - kd * 1e-4, rel=1e-6)  # (no jump; the softer slope)


def test_steel_parametric_on_a_column_uses_the_member():
    p = HingeProperty("PS", "PARS", yield_from_member=True, use_yield_deformation=True)
    m, top = _cant(p, steel=True)
    r = _push(m, top, 0.08, n=40)
    rows = [r.hinge_results("PUSH", k)[0] for k in range(len(r.pushover_curve("PUSH")) - 1)]
    assert max(abs(x["M3"]) for x in rows) == pytest.approx(Z33 * FY, rel=1e-6)
    m2, top2 = _cant(HingeProperty("PS", "PARS", yield_from_member=True, use_yield_deformation=True), steel=True,
                     force=(1.0, 0, -20.0))
    r2 = _push(m2, top2, 0.08, n=40)
    x = r2.hinge_results("PUSH")[0]
    Py, Mp = A * FY, Z33 * FY
    # (tightened 22 Dec 2026: the closest point is on the formula's surface exactly - it was a polytope within
    # 0.3 % where the refinement failed)
    assert (-x["P"] / Py) ** 2 + (abs(x["M3"]) / Mp) ** 1.1 == pytest.approx(1.0, abs=1e-6)


def test_concrete_parametric_scale_factors_from_the_bars():
    """Use Yield Forces (concrete): M3 the section's Mn at the balance point, from the bars and concrete
    (design.hinges_dpt1303.mn_at); the generated-hinge row lists it.  (Changed on purpose 22 Dec 2026, Codex
    E1: the balance point is the section's balanced strain condition (balanced_point) with Use Yield Forces,
    not 0.4 Po.)"""
    from test_hinges_dpt1303_20261220 import _portal
    from structstudio.design.hinges_dpt1303 import balanced_point, mn_at
    from structstudio.design.interaction import column_section
    from structstudio.engine.nonlinear import hinge_place as HP
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    from structstudio.model.nonlinear import FrameHingeAssignment
    m = _portal()
    cs = column_section(m, "C0")
    want = mn_at(cs, balanced_point(cs, 0.0)[0], 0.0)
    m.hinge_properties["PC"] = HingeProperty("PC", "PARC", yield_from_member=True,
                                             par={"dsf_Pt": 0.001, "dsf_Pc": 0.001, "dsf_M2": 0.01,
                                                  "dsf_M3": 0.01})
    m.frames["C0"].hinges = [FrameHingeAssignment("PC", 0.0)]
    am = build_analysis_model(m)
    rows = HP.generated(m, am, Engine(m, am).asm)
    row = next(r for r in rows if r["property"] == "PC")
    assert row["error"] is None
    m3 = float(row["note"].split("M3 ")[1].split(" ")[0])
    assert m3 == pytest.approx(want, rel=1e-5)


def test_parametric_window_stores(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, _top = _cant(HingeProperty("X", "M3", points=[(0.0, 1.0), (1.0, 1.0)], force_sf=1.0), steel=True)
    p = HG.default_hinge("P1", "steel", "PARS")
    assert p.yield_from_member and p.use_yield_deformation
    props = {"P1": p}
    d = HG.ParametricHingeDialog(Document(m), None, "P1", props)
    d.w["curve"].setCurrentIndex(d.w["curve"].findData("trilinear"))
    d.w["u"].setValue(1.15)
    d.w["gamma"].setValue(1.6)
    d.cyc[1][2].setValue(0.7)  # (2: the energy factor, after bending 2 and 3)
    d.accept()
    q = props["P1"]
    assert q.par["curve"] == "trilinear" and q.par["u"] == pytest.approx(1.15) and q.par["gamma"] == pytest.approx(1.6)
    assert q.par["cyc_f"][1] == pytest.approx(0.7)
    assert ("Parametric Steel P-M2-M3", "PARS") in HG.HINGE_TYPES and not HG.HINGE_TYPE_PENDING
    assert math.isfinite(q.par["aT2"])
