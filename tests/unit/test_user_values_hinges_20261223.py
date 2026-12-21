"""23 Dec 2026 - braces whose ASCE 41 table has no row for one side (a double channel in tension, a stocky
single angle): the program computes PCE, Pye, Delta_c, Delta_T and keeps the table's row for the other side;
the engineer's own values make the missing side, marked USER VALUES with their source.  Nothing is guessed
by the program: without the engineer's values no hinge is made."""
from __future__ import annotations

import math
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))

from test_hinges_steel_asce41_17_20261222 import _steel_portal  # noqa: E402

FY = 275e6
E = 200e9


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _braced(shape, **dims):
    from structstudio.model.model import Frame
    from structstudio.model.properties import FrameSection
    m = _steel_portal()
    s = FrameSection("BR", material="S275", shape=shape, **dims)
    s.update_properties()
    m.add_frame_section(s)
    m.frames["D1"] = Frame("D1", "Q0", "P6", "BR", type="Brace", story="S1")
    return m


def _2c():
    return _braced("DoubleChannel", t3=0.2, t2=0.08, tf=0.01, tw=0.007, dis=0.01)


def _auto(m, std="ASCE 41-17", **kw):
    from structstudio.design import hinges_dpt1303 as HD
    opt = HD.AutoOptions(standard=std, brace_stitch_a=0.5, **kw)
    loads = HD.gravity_case_loads(m, std)
    rep = HD.auto_hinges(m, list(m.frames), opt, HD.gravity_forces(m, loads))
    return rep, opt


def test_double_channel_partial_then_user_values():
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.design.steel_axial import axial_section, pn_360_16
    m = _2c()
    rep, opt = _auto(m)
    assert not any(h.frame == "D1" for h in rep.hinges)  # (no hinge without the engineer's values)
    (ph,) = rep.partial
    assert ph.frame == "D1" and ph.missing == ["t"] and ph.t is None and ph.c is not None
    assert any(f == "D1" and "none in tension" in why for f, why in rep.skipped)
    # what is computed: the program's own Chapter E and the table's 2C compression row
    ax = axial_section(m, m.frame_sections["BR"], m.materials["S275"])
    Fye = 1.10 * FY
    L = math.hypot(6.0, 3.5)
    d = pn_360_16(ax, Fye, L, a=0.5, inplane=HD.inplane_axis(m, "D1"))
    assert ph.Pc == pytest.approx(d["Pn"]) and ph.Pt == pytest.approx(ax.A * Fye)
    assert ph.dT == pytest.approx(ph.Pt * L / (E * ax.A)) and ph.dc == pytest.approx(ph.Pc * L / (E * ax.A))
    # the engineer's values (multiples of Delta_T) make the tension side; compression keeps the table's
    mine = (9.0, 11.0, 0.6, 0.5, 8.0, 11.0)
    h = HD.user_values_hinge(m, ph, {"t": mine}, "tests of ... (ASCE 41 7.6)")
    assert h.params == pytest.approx(tuple(x * ph.dT if i != 2 else x for i, x in enumerate(mine)))
    assert h.params_neg == pytest.approx(ph.c)
    assert HD.USER_VALUES in h.row and "tests of" in h.row and h.info["user_values"]["sides"] == ["t"]
    HD.apply(m, HD.AutoReport(hinges=[h]), opt)
    hp = m.hinge_properties["D1-P"]
    assert "user values" in hp.generated and HD.USER_VALUES in hp.generated
    assert hp.force_sf == pytest.approx(ph.Pt / 1e3)  # (kN in the model)


def test_user_values_refused_without_source_or_out_of_order():
    from structstudio.design import hinges_dpt1303 as HD
    m = _2c()
    rep, _opt = _auto(m)
    ph = rep.partial[0]
    with pytest.raises(ValueError, match="where the values come from"):
        HD.user_values_hinge(m, ph, {"t": (9, 11, 0.6, 0.5, 8, 11)}, "  ")
    for bad in ((11, 9, 0.6, 0.5, 8, 9), (9, 11, 1.2, 0.5, 8, 11), (9, 11, 0.6, 8, 0.5, 11), (9, 11, 0.6, 0.5, 8, 12)):
        with pytest.raises(ValueError, match="out of order"):
            HD.user_values_hinge(m, ph, {"t": bad}, "src")
    with pytest.raises(ValueError, match="no values for the tension"):
        HD.user_values_hinge(m, ph, {}, "src")


def test_stocky_single_angle_partial_compression_side():
    # L 150 x 150 x 15, KL = 0.35 x 6.95 m = 2.43 m: E5-1 Lc/r 72 + 0.75 L/ra about 112 < 4.2 sqrt(E/Fy) 113
    m = _braced("Angle", t3=0.15, t2=0.15, tf=0.015, tw=0.015)
    rep, _opt = _auto(m, brace_k=0.35)
    (ph,) = rep.partial
    assert ph.missing == ["c"] and ph.c is None and ph.t is not None
    assert "slender row only" in ph.why
    # tension keeps the table's single-angle row: 10, 11, 0.6, 0.5, 8, 10 x Delta_T
    assert ph.t == pytest.approx(tuple(x * ph.dT if i != 2 else x for i, x in enumerate((10, 11, 0.6, 0.5, 8, 10))))


def test_41_13_double_channel_both_sides_missing():
    """341-10 Table D1.1 has no highly ductile limit for channel webs used as braces (note d): the
    compression row cannot be finished either - both sides are the engineer's."""
    m = _2c()
    rep, _opt = _auto(m, "ASCE 41-13")
    (ph,) = rep.partial
    assert sorted(ph.missing) == ["c", "t"] and "D1.1" in ph.why


def test_user_values_window(app, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    doc = Document(_2c())
    seen = {}

    def report_exec(self):
        seen["rows"] = self.table.rowCount()
        self.user_values()
        return 0

    def values_exec(self):
        seen["user_rows"] = self.table.rowCount()
        self.accept()  # nothing filled: refused, stays open
        seen["empty_refused"] = not self.made
        for k, x in zip(range(4, 10), ("9", "11", "0.6", "0.5", "8", "11")):
            self.table.item(0, k).setText(x)
        self.accept()  # no source: refused
        seen["no_source_refused"] = not self.made
        self.source.setText("tests of ... (ASCE 41 7.6)")
        self.accept()
        return QtWidgets.QDialog.Accepted if self.made else 0

    monkeypatch.setattr(HG.AutoReportDialog, "exec", report_exec)
    monkeypatch.setattr(HG.UserValuesDialog, "exec", values_exec)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: None)
    d = HG.AutoHingesDialog(doc)
    i = d.standard.findData("ASCE 41-17")
    assert i >= 0
    d.standard.setCurrentIndex(i)
    d.brace_opts["brace_stitch_a"] = 0.5
    d.g2.setChecked(False)
    d.accept()
    assert seen["user_rows"] == 1 and seen["empty_refused"] and seen["no_source_refused"]
    hp = doc.model.hinge_properties["D1-P"]
    assert "USER VALUES" in hp.generated and "tests of" in hp.generated
    assert any(a.property == "D1-P" for a in doc.model.frames["D1"].hinges)


def test_user_values_kept_on_a_new_auto_with_the_new_strength():
    """Auto run again after the section changed: the USER VALUES hinge is made again with the same multiples
    of Delta on the PCE, Pye and Delta computed now (not left with the old numbers)."""
    from structstudio.design import hinges_dpt1303 as HD
    m = _2c()
    rep, opt = _auto(m)
    ph = rep.partial[0]
    mine = (9.0, 11.0, 0.6, 0.5, 8.0, 11.0)
    HD.apply(m, HD.AutoReport(hinges=[HD.user_values_hinge(m, ph, {"t": mine}, "src A")]), opt)
    sec = m.frame_sections["BR"]
    sec.tf = 0.012
    sec.update_properties()
    rep2, opt2 = _auto(m)
    assert not rep2.partial and not any(f == "D1" and w.startswith("P:") for f, w in rep2.skipped)
    (h,) = [x for x in rep2.hinges if x.frame == "D1"]
    assert h.my_pos > ph.Pt and "src A" in h.row and any("kept from the earlier hinge" in n for n in h.notes)
    # the multiples are the same; Delta_T is the new one (Pye L / (E A) = Fye L / E, unchanged by the area)
    assert h.params[0] == pytest.approx(9.0 * ph.dT)
    HD.apply(m, rep2, opt2)
    assert m.hinge_properties["D1-P"].force_sf == pytest.approx(h.my_pos / 1e3)


def test_user_values_survive_save_and_open():
    import json

    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.model.model import Model
    m = _2c()
    rep, opt = _auto(m)
    HD.apply(m, HD.AutoReport(hinges=[HD.user_values_hinge(m, rep.partial[0], {"t": (9, 11, 0.6, 0.5, 8, 11)},
                                                           "src B")]), opt)
    m2 = Model.from_dict(json.loads(json.dumps(m.to_dict())))
    uv = m2.hinge_properties["D1-P"].source_info["user_values"]
    assert uv["sides"] == ["t"] and uv["source"] == "src B" and list(uv["values"]["t"]) == [9, 11, 0.6, 0.5, 8, 11]
    rep2, _ = _auto(m2)
    assert not rep2.partial and any(h.frame == "D1" for h in rep2.hinges)
