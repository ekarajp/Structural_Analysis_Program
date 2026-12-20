"""P-M hinges (21 Dec 2026, the next item of the hinge plan): an M2 / M3 hinge of a concrete column
whose yield moment follows the axial force while pushed (isotropic P-M, as ETABS's P-M hinges -
the curve times Mn(P) / Mn(P of the curve)), Auto columns made so, and a fiber P-M2-M3 hinge
whose fibers come from the member's own section and bars.  The expected values: the section's
nominal strength Mn(P) of its bars (ACI stress block, phi 1), worked out apart from the analysis."""
from __future__ import annotations

import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model  # noqa: E402

from structstudio import analyze  # noqa: E402
from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.design.interaction import column_section  # noqa: E402
from structstudio.model.column_rebar import ColumnRebar  # noqa: E402
from structstudio.model.loads import LoadPattern  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty, NonlinearStaticCase  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _column(prop: HingeProperty, N: float, target=0.05, n=20):
    """A 3 m cantilever column C40 (0.4 x 0.4, 12 DB20) with ``prop`` at its base; ``N`` kN of
    compression held, then pushed sideways at the top (no P-delta)."""
    m = _model(xs=(0,), cols=(0,))
    m.frames["C0"].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                        tie_size="RB9", bars_2=3, bars_3=3, tie_spacing=0.15)
    m.hinge_properties[prop.name] = prop
    m.frames["C0"].hinges = [FrameHingeAssignment(prop.name, 0.0)]
    m.load_patterns["G"] = LoadPattern("G", "Dead", 0.0)
    m.load_patterns["L"] = LoadPattern("L", "Other", 0.0)
    m.add_point_load("P0", "G", force=(0, 0, -N))
    m.add_point_load("P0", "L", force=(1.0, 0, 0))
    m.load_cases["G"] = NonlinearStaticCase("G", {"G": 1.0}, control="Load", n_steps=5, geometric_nonlinearity="None")
    m.load_cases["PX"] = NonlinearStaticCase("PX", {"L": 1.0}, initial_case="G", control="Displacement",
                                             monitored_point="P0", monitored_dof="UX", target_displacement=target,
                                             n_steps=n, geometric_nonlinearity="None")
    return m


def _mn(m, N_kN):
    return HD.mn_at(column_section(m, "C0"), N_kN * 1e3, 0.0) / 1e3  # kN m


@pytest.mark.parametrize("N", [0.0, 1000.0, -300.0])
def test_pm_hinge_moment_follows_the_axial_force(N):
    """Flat curve of My at P = 0; under N the base moment reaches Mn(N), not Mn(0)."""
    m0 = _column(HingeProperty("H", "M3"), 0.0)
    M0 = _mn(m0, 0.0)
    m = _column(HingeProperty("H", "M3", points=[(0.0, 1.0), (0.1, 1.0)], force_sf=M0, deformation_sf=1.0,
                              drop_after_e=False, pm_interaction=True, pm_p_ref=0.0), N)
    r = analyze(m, ["G", "PX"])
    h = r.hinge_results("PX")[0]
    assert h["Force"] == pytest.approx(_mn(m, N), rel=2e-3)
    assert h["P"] == pytest.approx(-N, abs=1e-6)  # (tension +)
    assert h["MyRatio"] == pytest.approx(_mn(m, N) / M0, rel=2e-3)
    assert h["AxialLimit"] is False


def test_without_pm_the_moment_stays():
    m0 = _column(HingeProperty("H", "M3"), 0.0)
    M0 = _mn(m0, 0.0)
    m = _column(HingeProperty("H", "M3", points=[(0.0, 1.0), (0.1, 1.0)], force_sf=M0, deformation_sf=1.0,
                              drop_after_e=False), 1000.0)
    h = analyze(m, ["G", "PX"]).hinge_results("PX")[0]
    assert h["Force"] == pytest.approx(M0, rel=1e-6) and "MyRatio" not in h


def test_pm_curve_is_one_at_its_reference():
    m = _column(HingeProperty("H", "M3"), 0.0)
    for p_ref in (0.0, 500e3, -200e3):
        P, rp, rn = HD.pm_curve(m, "C0", "M3", p_ref)
        assert P == sorted(P) and len(P) > 20
        import numpy as np
        assert float(np.interp(p_ref, P, rp)) == pytest.approx(1.0, rel=1e-6)
        assert float(np.interp(p_ref, P, rn)) == pytest.approx(1.0, rel=1e-6)
    with pytest.raises(ValueError, match="M2 / M3"):
        HD.pm_curve(m, "C0", "P", 0.0)


def test_pm_needs_the_columns_bars():
    from structstudio.model.base import ModelError
    m = _column(HingeProperty("H", "M3", points=[(0.0, 1.0), (0.1, 1.0)], force_sf=100.0, deformation_sf=1.0,
                              pm_interaction=True), 0.0)
    m.frames["C0"].rebar = None
    with pytest.raises(ModelError, match="P-M interaction"):
        analyze(m, ["G", "PX"])


def test_pm_reference_in_units():
    m = _column(HingeProperty("H", "M3", pm_interaction=True, pm_p_ref=500.0), 0.0)  # kN
    m2 = m.convert_units("N mm C") or m
    assert m2.hinge_properties["H"].pm_p_ref == pytest.approx(500e3)


# ------------------------------------------------------------------ Auto
def _portal():
    sys.path.insert(0, os.path.dirname(__file__))
    from test_qa_hingedisp_20261221 import _portal as p
    return p()


def test_auto_columns_follow_p_and_beams_do_not():
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    rep = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(), grav)
    HD.apply(m, rep, HD.AutoOptions())
    cols = [p for n, p in m.hinge_properties.items() if n.startswith("C")]
    beams = [p for n, p in m.hinge_properties.items() if n.startswith("B")]
    assert cols and all(p.pm_interaction for p in cols) and not any(p.pm_interaction for p in beams)
    # the curve's P: the gravity P each was made at (> 0, compression)
    assert all(p.pm_p_ref > 0 for p in cols)
    assert any("follows the axial force" in n for n in rep.notes)
    off = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(pm_columns=False), grav)
    m2 = _portal()
    HD.apply(m2, off, HD.AutoOptions(pm_columns=False))
    assert not any(p.pm_interaction for p in m2.hinge_properties.values())


def test_auto_pushover_runs_with_pm_and_the_columns_differ():
    """Pushed in +X the columns' axial forces part (one more, one less compression): their
    My/My curve part the same way (compression below the balance point: more moment)."""
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    HD.apply(m, HD.auto_hinges(m, list(m.frames), HD.AutoOptions(), grav), HD.AutoOptions())
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), n_steps=30))
    r = analyze(m, ["Modal", "NLGRAV", "PUSH+X"])
    rows = [x for x in r.hinge_results("PUSH+X") if x["Frame"] in ("C0", "C6") and x["End"] == "I"
            and x["DOF"] == "M3"]
    assert len(rows) == 2
    a, b = sorted(rows, key=lambda x: x["P"])  # a: the more compressed (P tension +)
    assert a["P"] < b["P"] and a["MyRatio"] > b["MyRatio"]


# ------------------------------------------------------------------ fiber hinge from the member
@pytest.mark.parametrize("N", [0.0, 1000.0])
def test_fiber_hinge_from_the_member(N):
    """Fiber P-M2-M3 hinge made from the column's own section and bars: its peak moment is of the
    order of the section's nominal Mn(N) (fibers with Kent-Park concrete and hardening steel
    against the ACI stress block: within -5 % / +10 %), and rises with the compression."""
    m = _column(HingeProperty("F", "PMM", fiber_from_member=True), N, target=0.06, n=30)
    r = analyze(m, ["G", "PX"])
    Vmax = max(abs(x["BaseForce"]) for x in r.pushover_curve("PX"))
    Mn = _mn(m, N)
    assert 0.95 * Mn <= Vmax * 3.0 <= 1.10 * Mn
    h = r.hinge_results("PX")[0]
    assert h["DOF"] == "PMM" and h["State"] == "B to C" and h["P"] == pytest.approx(-N, abs=1e-3)


def test_fiber_hinge_from_a_frame_with_no_bars_is_refused():
    from structstudio.model.base import ModelError
    m = _column(HingeProperty("F", "PMM", fiber_from_member=True), 0.0)
    m.frames["C0"].rebar = None
    with pytest.raises(ModelError, match="fiber hinge from the member"):
        analyze(m, ["G", "PX"])


# ------------------------------------------------------------------ the windows
def test_define_window_pm_and_fiber(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _column(HingeProperty("H", "M3", points=[(0.0, 1.0), (0.1, 1.0)], force_sf=100.0, deformation_sf=1.0), 0.0)
    doc = Document(m)
    d = HG.HingePropertiesDialog(doc)
    d.source.setCurrentIndex(d.source.findData("user"))
    assert not d.pmgroup.isHidden() and d.fgroup.isHidden()
    d.pm_on.setChecked(True)
    d.pm_p.setValue(250.0)
    d.dof.setCurrentText("M3")
    d._store()
    p = d.props["H"]
    assert p.pm_interaction and p.pm_p_ref == 250.0
    assert "P-M" in d.list.currentItem().text()
    d.dof.setCurrentText("PMM")
    assert not d.fgroup.isHidden() and d.pmgroup.isHidden() and d.dgroup.isHidden()
    d.f_lp.setValue(0.2)
    d.f_acc[0].setValue(0.005)
    d._store()
    p = d.props["H"]
    assert p.dof == "PMM" and p.fiber_from_member and p.fiber_section is None and p.hinge_length == 0.2
    assert p.acceptance == (0.005, 0.0, 0.0) and not p.pm_interaction
    assert "Fiber P-M2-M3" in d.list.currentItem().text()
    d.accept()
    assert doc.model.hinge_properties["H"].dof == "PMM"


def test_auto_window_offers_pm(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    d = HG.AutoHingesDialog(Document(_portal()))
    assert d.pm_cols.isChecked() and "P-M" in d.pm_cols.text()


def test_hinge_results_show_p_and_ratio(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m0 = _column(HingeProperty("H", "M3"), 0.0)
    M0 = _mn(m0, 0.0)
    m = _column(HingeProperty("H", "M3", points=[(0.0, 1.0), (0.1, 1.0)], force_sf=M0, deformation_sf=1.0,
                              drop_after_e=False, pm_interaction=True), 1000.0)
    doc = Document(m)
    doc.results = analyze(m, ["G", "PX"])
    d = HG.HingeResultsDialog(doc)
    cols = [d.table.horizontalHeaderItem(i).text() for i in range(d.table.columnCount())]
    assert cols[-2:] == ["P (kN, tension +)", "My/My curve"]
    assert d.table.item(0, len(cols) - 2).text() == "-1000"
    assert float(d.table.item(0, len(cols) - 1).text()) == pytest.approx(_mn(m, 1000.0) / M0, rel=2e-3)
