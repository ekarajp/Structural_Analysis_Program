"""22 Dec 2026 (owner): Define sets the starting values of a hinge by a standard, all of them - the curve B to E, IO, LS, CP
(+ and - apart), scale factors, the inputs of its table for every member, P and V of a load case or combination -; an
assignment's own go before.  Nothing set: as before."""
import dataclasses
import json

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment  # noqa: E402
from structstudio.units import UnitSystem  # noqa: E402
from test_auto_hinge_options_20261222 import _generated, _mixed  # noqa: E402
from test_hinge_member_curve_20261222 import _built, _make  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


SET = {"C": 0.021, "E": 0.044, "hard": 1.07, "c": 0.31, "io": 0.004, "ls": 0.015, "cp": 0.019}


@pytest.mark.parametrize("material,use,frame,std", [
    ("concrete", "Beam", "B0", None), ("concrete", "Beam", "B0", "EN 1998-3"), ("steel", "Beam", "SB", None)])
def test_what_is_set_is_analysed_and_the_rest_is_the_standards(app, material, use, frame, std):
    m, p = _mixed(), _make(material, use, std=std)
    base = HL.member_curve(m, None, frame, p, "M3")
    q = dataclasses.replace(p, table=dict(p.table, set=dict(SET, my=1.2)))
    row = _built(m, frame, q)
    got = row["used"] if "used" in row else row
    my = 1.2 * base["pos"]["My"]
    want = [(0.0, my), (0.021, 1.07 * my), (0.021, 0.31 * my), (0.044, 0.31 * my)]
    for (x, y), (u, v) in zip(got["points"], want):
        assert (x, y) == pytest.approx((u, v), rel=1e-9, abs=1e-12)
    assert tuple(got["acceptance"]) == pytest.approx((0.004, 0.015, 0.019))
    d = HL.member_curve(m, None, frame, q, "M3")  # (the curve drawn: the same)
    assert [v for a in d["pos"]["points"] for v in a] == pytest.approx([v for a in want for v in a], rel=1e-9, abs=1e-12)
    # one value and a factor on the others
    q = dataclasses.replace(p, table=dict(p.table, set={"E": 0.2, "rot": 0.5}))
    d = HL.member_curve(m, None, frame, q, "M3")
    assert d["pos"]["points"][1][0] == pytest.approx(0.5 * base["pos"]["points"][1][0])
    assert d["pos"]["points"][3][0] == 0.2 and d["pos"]["My"] == pytest.approx(base["pos"]["My"])
    assert d["pos"]["acceptance"] == pytest.approx([0.5 * v for v in base["pos"]["acceptance"]])
    # the negative side its own
    q = dataclasses.replace(p, table=dict(p.table, set={"my": 1.5, "neg": {"C": 0.5 * base["neg"]["points"][1][0]}}))
    d = HL.member_curve(m, None, frame, q, "M3")
    assert d["pos"]["points"][1][0] == pytest.approx(base["pos"]["points"][1][0])
    assert d["neg"]["points"][1][0] == pytest.approx(0.5 * base["neg"]["points"][1][0])
    assert d["neg"]["My"] == pytest.approx(base["neg"]["My"]) and d["pos"]["My"] == pytest.approx(1.5 * base["pos"]["My"])


@pytest.mark.parametrize("material,frame", [("concrete", "C0"), ("steel", "SC")])
def test_columns_take_what_is_set(app, material, frame):
    m, p = _mixed(), _make(material, "Column")
    k = {k: v for k, v in SET.items()}
    par = p.dof in ("PARS", "PARC")
    q = dataclasses.replace(p, **({"par": dict(p.par, set=k)} if par else {"table": dict(p.table, set=k)}))
    m.hinge_properties[q.name] = q
    m.frames[frame].hinges = [FrameHingeAssignment(q.name, 0.0)]
    row = next(r for r in _generated(m) if r["frame"] == frame)
    assert not row["error"]
    d = HL.member_curve(m, None, frame, q, "M3")["pos"]
    assert [a[0] for a in d["points"]] == pytest.approx([0.0, 0.021, 0.021, 0.044])
    assert [a[1] / d["My"] for a in d["points"]] == pytest.approx([1.0, 1.07, 0.31, 0.31])
    assert d["acceptance"] == pytest.approx((0.004, 0.015, 0.019))
    if par:
        from structstudio.engine.nonlinear.hinge_place import _used_rotations
        u = _used_rotations(row, "M3")
        assert u[0] == pytest.approx((0.021, 0.004, 0.015, 0.019))
        assert row["hinge"]["par"]["u"] == pytest.approx(1.07) and row["hinge"]["par"]["curve"] == "trilinear"
    else:
        assert row["own"]["M3"] == pytest.approx((0.021, 0.004, 0.015, 0.019))


def test_out_of_order_with_the_standards_is_said(app):
    m, p = _mixed(), _make("concrete", "Beam")
    q = dataclasses.replace(p, table=dict(p.table, set={"io": 0.5}))
    with pytest.raises(ValueError, match="out of order"):
        HL.member_curve(m, None, "B0", q, "M3")


def test_inputs_for_every_member_and_the_assignments_first(app):
    m, p = _mixed(), _make("concrete", "Column")
    from structstudio.design.interaction import column_section
    cs = column_section(m, "C0")
    P = 0.25 * cs.Ag * cs.fc / m.units.factor("force")
    x = {"P": P, "NUD": 1.2 * P, "rho_t": 0.0100, "ratio": 0.5}
    q = dataclasses.replace(p, table=dict(p.table, inputs=x))
    a = 0.042 - 0.043 * 0.30 + 0.63 * 0.0100 - 0.023 * 0.5  # (ASCE 41-17 Table 10-8)
    assert _built(m, "C0", q)["own"]["M3"][0] == pytest.approx(a, rel=1e-9)
    assert _built(m, "C0", q, rho_t=0.0060)["own"]["M3"][0] == pytest.approx(a - 0.63 * 0.0040, rel=1e-9)
    # the program's own back for one input of one frame
    own = HL.member_curve(m, None, "C0", p, "M3")["used"]["rho_t"]
    assert _built(m, "C0", q, rho_t="auto")["own"]["M3"][0] == pytest.approx(a + 0.63 * (own - 0.0100), rel=1e-9)
    # other units: the same hinge
    n = q.convert_units(m.units, UnitSystem("N", "mm"))
    assert n.table["inputs"]["P"] == pytest.approx(1000 * P) and n.table["inputs"]["rho_t"] == 0.0100


def test_parametric_property_takes_p_and_k_for_every_member(app):
    m, p = _mixed(), _make("steel", "Column")
    q = dataclasses.replace(p, par=dict(p.par, inputs={"P": 400.0, "K": 2.0}))
    a = HL.member_curve(m, None, "SC", HL.with_inputs(p, {"P": 400.0, "K": 2.0}), "M3")
    row, two = _built(m, "SC", q), _built(m, "SC", p, P=400.0, K=2.0)
    assert row["hinge"]["sf"] == two["hinge"]["sf"]
    same = {k: v for k, v in row["hinge"]["par"].items() if k != "inputs"}
    assert same == {k: v for k, v in two["hinge"]["par"].items() if k != "inputs"}
    d = HL.member_curve(m, None, "SC", HL.with_inputs(q, None), "M3")
    assert d["P"] == pytest.approx(400e3) and d["pos"] == a["pos"]


def test_p_and_v_of_a_load_case_or_combination(app):
    """A vertical load on the column's top: P by hand; the combination: 1.4 times the case."""
    m, p = _mixed(), _make("concrete", "Column")
    m.add_load_pattern("N", "Other", 0.0)
    m.add_point_load(m.frames["C0"].point_j, "N", force=(0.0, 0.0, -500.0))
    m.add_linear_static_case("N", {"N": 1.0})
    m.add_combination("1.4N", {"N": 1.4})
    m.add_combination("Env", {"N": 1.0}, "Envelope")
    assert "N" in HL.force_cases(m) and "1.4N" in HL.force_cases(m) and "Env" not in HL.force_cases(m)
    P = HL.case_force(m, None, "C0", "N", "P")
    assert P == pytest.approx(500.0, rel=0.02)  # (what the beam carries across: small)
    assert HL.case_force(m, None, "C0", "1.4N", "P") == pytest.approx(1.4 * P, rel=1e-9)
    q = dataclasses.replace(p, table=dict(p.table, inputs=dict(p.table["inputs"], P="case:1.4N")))
    a, b = _built(m, "C0", q), _built(m, "C0", p, P=1.4 * P)
    assert a["own"]["M3"] == pytest.approx(b["own"]["M3"], rel=1e-9)
    assert q.convert_units(m.units, UnitSystem("N", "mm")).table["inputs"]["P"] == "case:1.4N"
    m.hinge_properties[q.name] = dataclasses.replace(q, table=dict(q.table, inputs={"P": "case:gone"}))
    m.frames["C0"].hinges = [FrameHingeAssignment(q.name, 0.0)]
    row = next(r for r in _generated(m) if r["frame"] == "C0")
    assert "gone" in row["error"]


def test_the_windows_keep_what_is_typed(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _mixed()
    m.add_linear_static_case("Dead", {"Dead": 1.0})
    P = {}
    for mat, use in (("concrete", "Beam"), ("concrete", "Column"), ("steel", "Column"), ("steel", "Beam")):
        q = _make(mat, use)
        P[q.name] = q
    doc = Document(m)

    def fill(s, two):
        for (r, c), key in s.CELLS.items():
            s.tab.item(r, 1 + c).setText(str(SET[key]))
        s.f[("rot", "pos")].setValue(0.9)
        if two:
            s.sym.setChecked(False)
            s.tab.item(1, 4).setText("0.012")
            s.f[("my", "pos")].setValue(1.1)
    for name, make in (("Concrete Beam", lambda: HG.HingePropertiesDialog(doc, None, edit="Concrete Beam", props=P)),
                       ("Steel Beam", lambda: HG.HingePropertiesDialog(doc, None, edit="Steel Beam", props=P)),
                       ("Concrete Column", lambda: HG.InteractingHingeDialog(doc, None, "Concrete Column", P)),
                       ("Steel Column", lambda: HG.ParametricHingeDialog(doc, None, "Steel Column", P))):
        d = make()
        s = d.shape
        assert not s.isHidden() and all(s.tab.item(r, 1 + c).text() == "" for r, c in s.CELLS)
        kind = {"Concrete Beam": "beam", "Concrete Column": "column"}.get(name, "steel")
        assert [k for k, b in s.boxes.items() if not b.isHidden()] == [kind]
        d.accept()
        q = P[name]
        t = q.par if q.dof == "PARS" else q.table
        # (nothing typed: nothing kept; 24 Dec 2026, on purpose: concrete starts at its expected strength)
        first = {"strength": "expected"} if "Concrete" in name else None
        assert "set" not in t and t.get("inputs") == first and t["ends"] == "auto"
        d = make()
        s, two = d.shape, name.endswith("Beam")
        fill(s, two)
        w = next(x for x in s.boxes[kind].findChildren(HG._Input) if x.key == ("V" if kind == "beam" else "P"))  # (the one seen)
        w.how.setCurrentIndex(w.how.findData("case:Dead"))
        d.accept()
        q = P[name]
        t = q.par if q.dof == "PARS" else q.table
        want = dict(SET, rot=0.9)
        if two:
            want.update(my=1.1, neg={"C": 0.012})
        assert t["set"] == want and t["inputs"] == dict(first or {}, **{"V" if kind == "beam" else "P": "case:Dead"})
        json.dumps(t)
        d = make()  # (opened again: shown)
        assert d.shape.values() == (want, t["inputs"])
        d.deleteLater()


def test_the_window_refuses_what_is_out_of_order(app, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    q = _make("concrete", "Beam")
    P = {q.name: q}
    d = HG.HingePropertiesDialog(Document(_mixed()), None, edit=q.name, props=P)
    d.shape.tab.item(4, 2).setText("0.02")
    d.shape.tab.item(5, 2).setText("0.01")
    d.accept()
    assert said == ["IO is over LS."] and d.result() != QtWidgets.QDialog.Accepted
    d.deleteLater()


def test_assign_shows_what_the_property_gives(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, p = _mixed(), _make("concrete", "Column")
    q = dataclasses.replace(p, table=dict(p.table, inputs={"P": 300.0, "hooks": "90"}))
    m.hinge_properties[q.name] = q
    d = HG.HingeValuesDialog(None, Document(m), q, ["C0"], {})
    w, h = d.curve.rows["P"], d.curve.rows["hooks"]
    assert w.how.currentText() == "Property" and float(w.edit.text()) == pytest.approx(300.0)
    assert h.how.currentText() == "Property: Closed, 90-degree hooks"
    assert d.curve.data["P"] == pytest.approx(300e3)
    w.how.setCurrentIndex(w.how.findData("auto"))
    assert d.curve.inputs == {"P": "auto"} and d.curve.data["P"] != pytest.approx(300e3)
    d.deleteLater()


def test_every_table_input_seen_is_kept(app):
    """(23 Dec 2026) Whatever is typed in the box shown is what the property keeps - P of concrete columns was lost."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    for (mat, use), kind in ((("concrete", "Beam"), "beam"), (("concrete", "Column"), "column"), (("steel", "Beam"), "steel"),
                             (("steel", "Column"), "steel")):
        q = _make(mat, use)
        P = {q.name: q}
        doc = Document(_mixed())
        d = HG.HingePropertiesDialog(doc, None, edit=q.name, props=P) if q.dof == "M3" else HG.InteractingHingeDialog(
            doc, None, q.name, P) if q.dof != "PARS" else HG.ParametricHingeDialog(doc, None, q.name, P)
        want = {}
        seen = [w for w in d.shape.boxes[kind].findChildren(HG._Input) if not w.isHidden()]
        assert len(seen) >= 2
        for w in seen:
            assert w.edit is None or not w.edit.isEnabled(), w.key  # (each member's: nothing to type)
            w.how.setCurrentIndex(1)
            if w.edit is not None:
                w.edit.setText("0.25")
                w.edit.editingFinished.emit()
            want[w.key] = 0.25 if w.edit is not None else w.how.itemData(1)
        d.accept()
        t = P[q.name].par if P[q.name].dof == "PARS" else P[q.name].table
        assert t["inputs"] == want, (mat, use)
        d.deleteLater()
