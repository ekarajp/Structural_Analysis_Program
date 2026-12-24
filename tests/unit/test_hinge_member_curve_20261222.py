"""22 Dec 2026 (owner): Define holds the rule (the shape of the standard, always drawn), Assign what is of the member: its
curve, each value of its table row the program's or typed for the frames picked; steel shows steel, concrete concrete; columns P-M2-M3 first; the interacting hinge's choices of ETABS's form
(curvature, yield rotation, points BC / CD, symmetry, the axial force of M2-M3)."""
import dataclasses
import math

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.engine.nonlinear import pmm_hinge as PH  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty  # noqa: E402
from structstudio.units import UnitSystem  # noqa: E402
from test_auto_hinge_options_20261222 import _generated, _mixed  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _make(material, use, dof=None, std=None):
    from structstudio.app import hinge_dialogs as HG
    d = HG.HingeDefaultsDialog(None, _mixed())
    getattr(d, material).setChecked(True)
    if std:
        d.standard.setCurrentText(std)
    d.member.setCurrentText(use)
    if dof:
        d.kind.setCurrentIndex(d.kind.findData(dof))
    p = d.make()
    d.deleteLater()
    return p


def _built(m, frame, p, **inputs):
    """The hinge the analysis builds on ``frame``."""
    m.hinge_properties[p.name] = p
    m.frames[frame].hinges = [FrameHingeAssignment(p.name, 0.0, inputs=inputs)]
    rows = [r for r in _generated(m) if r["frame"] == frame]
    assert len(rows) == 1 and not rows[0]["error"], rows
    return rows[0]


@pytest.mark.parametrize("material,use,frame,std", [
    ("concrete", "Beam", "B0", None), ("concrete", "Beam", "B0", "EN 1998-3"), ("steel", "Beam", "SB", None)])
def test_the_curve_drawn_is_the_one_analysed(app, material, use, frame, std):
    m, p = _mixed(), _make(material, use, std=std)
    d = HL.member_curve(m, None, frame, p, "M3")
    u = _built(m, frame, p)
    pts = u["used"]["points"] if "used" in u else u["points"]
    assert [x for q in d["pos"]["points"] for x in q] == pytest.approx([x for q in pts for x in q], rel=1e-9, abs=1e-12)
    neg = (u["used"] if "used" in u else u)["points_neg"] or pts
    assert [x for q in d["neg"]["points"] for x in q] == pytest.approx([x for q in neg for x in q], rel=1e-9, abs=1e-12)


def test_the_curve_of_a_column_is_the_one_analysed(app):
    m, p = _mixed(), _make("concrete", "Column")
    assert p.dof == "IPMM"
    row = _built(m, "C0", p)
    for ax in ("M2", "M3"):
        d = HL.member_curve(m, None, "C0", p, ax)
        assert (d["pos"]["points"][1][0], *d["pos"]["acceptance"]) == pytest.approx(row["own"][ax])


def test_table_inputs_change_the_row_as_the_standard_says(app):
    """ASCE 41-17 Table 10-8 by hand: a = 0.042 - 0.043 n + 0.63 rho_t - 0.023 V (V not under 0.2)."""
    m, p = _mixed(), _make("concrete", "Column")
    from structstudio.design.interaction import column_section
    cs = column_section(m, "C0")
    P = 0.25 * cs.Ag * 1.5 * cs.fc / m.units.factor("force")  # (24 Dec 2026, on purpose: a new column at the expected f'c)
    x = {"P": P, "NUD": 1.2 * P, "rho_t": 0.0100, "ratio": 0.5}
    n = 0.30
    a = 0.042 - 0.043 * n + 0.63 * 0.0100 - 0.023 * 0.5
    d = HL.member_curve(m, None, "C0", HL.with_inputs(p, x), "M3")
    assert p.table["inputs"] == {"strength": "expected"} and d["pos"]["points"][1][0] == pytest.approx(a, rel=1e-9)
    assert d["pos"]["points"][2][1] / d["pos"]["My"] == pytest.approx(0.24 - 0.4 * n, rel=1e-9)
    assert d["P"] == pytest.approx(0.25 * cs.Ag * 1.5 * cs.fc) and d["used"]["rho_t"] == 0.0100
    row = _built(m, "C0", p, **x)
    assert row["own"]["M3"][0] == pytest.approx(a, rel=1e-9)  # (the analysis too)
    # only that frame: another with the same property keeps the program's
    m.frames["C6"].hinges = [FrameHingeAssignment(p.name, 0.0)]
    other = next(r for r in _generated(m) if r["frame"] == "C6")
    assert other["own"]["M3"][0] == pytest.approx(HL.member_curve(m, None, "C6", p, "M3")["pos"]["points"][1][0])
    assert abs(other["own"]["M3"][0] - a) > 1e-4
    # the same in other units
    q = m.frames["C0"].hinges[0].convert_units(m.units, UnitSystem("N", "mm"))
    assert q.inputs["P"] == pytest.approx(P * m.units.factor("force")) and q.inputs["rho_t"] == 0.0100


def test_beam_condition_and_stirrups_given(app):
    m, p = _mixed(), _make("concrete", "Beam")
    base = HL.member_curve(m, None, "B0", p, "M3")
    assert base["used"]["stirrups"] == "yes" and base["used"]["beam_condition"] == "i"
    # not conforming, rho - rho' 0.5 rho bal, V under 3: 0.01, 0.015, 0.2 (Table 10-7)
    d = HL.member_curve(m, None, "B0", HL.with_inputs(p, {"stirrups": "no", "rho": 0.5, "V": 0.0}), "M3")
    pt = d["pos"]["points"]
    assert (pt[1][0], pt[3][0], pt[3][1] / d["pos"]["My"]) == pytest.approx((0.01, 0.015, 0.2))
    d = HL.member_curve(m, None, "B0", HL.with_inputs(p, {"beam_condition": "ii"}), "M3")  # (shear, chosen)
    assert d["used"]["beam_condition"] == "ii" and d["pos"]["points"][1][0] == pytest.approx(0.0030)


def test_each_material_shows_its_own(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _mixed()
    P = {}
    for mat, use in (("steel", "Beam"), ("concrete", "Beam")):
        p = _make(mat, use)
        P[p.name] = p
    P["U"] = HG.default_hinge("U", "user", "M3", m.units)
    doc = Document(m)

    def src(d):
        return [d.source.itemText(i) for i in range(d.source.count())]
    s, c, u = (HG.HingePropertiesDialog(doc, None, edit=n, props=P) for n in ("Steel Beam", "Concrete Beam", "U"))
    try:
        assert src(s) == ["User Defined", "AISC 342-22", "Section analysis"]
        assert src(c) == ["User Defined", "DPT 1303-57", "EN 1998-3", "ASCE 41-17", "Section analysis"]
        for d in (s, c):  # (the rule: a shape with no member's number, drawn without a member too)
            assert not d.shape.isHidden() and d.shape.plot.series and d.shape.plot.schematic
        assert "AISC 342-22" in s.shape.text.text() and "ASCE 41-17" in c.shape.text.text()
        assert "ASCE" not in s.shape.text.text() and "AISC" not in c.shape.text.text()
        # User Defined: the two standards apart, the one picked says the material
        assert "ASCE 41-17 (concrete)" in src(u) and "AISC 342-22 (steel)" in src(u)
        u.source.setCurrentText("AISC 342-22 (steel)")
        assert u.material == "steel" and u.shape.plot.series
        u.source.setCurrentText("DPT 1303-57")
        assert u.material == "concrete" and P["U"].table["standard"] == "DPT 1303-57"
        u.source.setCurrentText("User Defined")
        assert u.material == "" and P["U"].table == {}
        for d in (s, c, u):  # (no words of explanation in the way)
            text = " ".join(w.text() for w in d.findChildren(QtWidgets.QLabel) if not w.isHidden())
            assert "each member" not in text.lower() and "Generated" not in text
    finally:
        for d in (s, c, u):
            d.deleteLater()


def _assign(app, m, frames, prop):
    """Assign > Frame > Hinges on ``frames`` with ``prop`` added at both ends."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m.hinge_properties[prop.name] = prop
    doc = Document(m)
    d = HG.AssignHingesDialog(doc, frames)
    d.prop.setCurrentText(prop.name)
    d.add_btn.click()
    return HG, doc, d


def test_values_are_seen_and_typed_in_assign(app, monkeypatch):
    m, p = _mixed(), _make("concrete", "Column")
    HG, doc, d = _assign(app, m, ["C0"], p)
    seen = {}

    def use(self):
        c = self.curve
        assert [c.frame.itemText(i) for i in range(c.frame.count())] == ["C0"]
        assert {k for k, w in c.rows.items() if not w.isHidden()} == {
            "P", "NUD", "ratio", "rho_t", "s_d", "hooks", "condition", "strength"}
        seen["a0"] = c.data["pos"]["points"][1][0]
        w = c.rows["rho_t"]
        assert float(w.edit.text()) == pytest.approx(c.data["used"]["rho_t"], rel=1e-3) and w.edit.isReadOnly()
        w.how.setCurrentIndex(1)
        w.edit.setText("0.01")
        w.edit.editingFinished.emit()
        seen["a1"] = c.data["pos"]["points"][1][0]
        assert c.tab.item(1, 2).text() == HG._num(seen["a1"])
        self.accept()
        return self.result()
    monkeypatch.setattr(HG.HingeValuesDialog, "exec", use)
    d.values()
    assert seen["a1"] > seen["a0"] and "User Defined values" in d.list.topLevelItem(0).text(1)
    d.accept()
    m = doc.model
    assert [h.inputs for h in m.frames["C0"].hinges] == [{"rho_t": 0.01}] * 2 and m.hinge_properties[p.name].table["inputs"] == {"strength": "expected"}
    rows = [r for r in _generated(m) if r["frame"] == "C0"]
    assert [r["own"]["M3"][0] for r in rows] == pytest.approx([seen["a1"]] * 2)
    # kept through the window, copies and the file; the program's again with Program Values
    d = HG.AssignHingesDialog(doc, ["C0"])
    d.accept()
    assert doc.model.frames["C0"].hinges[0].inputs == {"rho_t": 0.01}
    from structstudio.model import Model
    assert Model.from_dict(doc.model.to_dict()).frames["C0"].hinges[1].inputs == {"rho_t": 0.01}

    def reset(self):
        self.reset.click()
        assert self.curve.data["pos"]["points"][1][0] == pytest.approx(seen["a0"])
        self.accept()
        return self.result()
    monkeypatch.setattr(HG.HingeValuesDialog, "exec", reset)
    d = HG.AssignHingesDialog(doc, ["C0"])
    d.values()
    d.accept()
    assert doc.model.frames["C0"].hinges[0].inputs == {}


def test_values_of_several_frames(app, monkeypatch):
    """Looking changes nothing of a frame's own; typed: for every frame picked."""
    m, p = _mixed(), _make("concrete", "Column")
    m.hinge_properties[p.name] = p
    m.frames["C0"].hinges = [FrameHingeAssignment(p.name, 0.0, inputs={"s_d": 0.3})]
    m.frames["C6"].hinges = [FrameHingeAssignment(p.name, 0.0)]
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    doc = Document(m)

    def look(self):
        got = []
        for f in ("C0", "C6"):
            self.curve.frame.setCurrentText(f)
            got.append(self.curve.rows["s_d"].how.currentIndex())
        assert got == [1, 0] and "2 frames" in self.applies.text()
        self.accept()
        return self.result()
    monkeypatch.setattr(HG.HingeValuesDialog, "exec", look)
    d = HG.AssignHingesDialog(doc, ["C0", "C6"])
    d.values()
    d.accept()
    assert [doc.model.frames[f].hinges[0].inputs for f in ("C0", "C6")] == [{"s_d": 0.3}, {}]

    def typed(self):
        self.curve.rows["condition"].how.setCurrentIndex(1)
        self.accept()
        return self.result()
    monkeypatch.setattr(HG.HingeValuesDialog, "exec", typed)
    d = HG.AssignHingesDialog(doc, ["C0", "C6"])
    d.values()
    d.accept()
    assert [doc.model.frames[f].hinges[0].inputs for f in ("C0", "C6")] == [{"s_d": 0.3, "condition": "iv"}] * 2


@pytest.mark.parametrize("use,frame,inputs", [("Column", "SC", {"P": 100.0, "LC": 1.0, "Lb": 0.5, "K": 0.8}),
                                              ("Beam", "SB", {"Lb": 0.0, "P": 10.0})])
def test_inputs_of_steel_reach_the_analysis(app, use, frame, inputs):
    """The same hinge as a property with those values itself."""
    m, p = _mixed(), _make("steel", use)
    a = _built(m, frame, p, **inputs)
    x = dict(inputs)
    if p.dof == "PARS":
        q = dataclasses.replace(p, lc_ratio=x["LC"], buckling_k=x["K"], par=dict(p.par, lb=x["Lb"], pg="typed",
                                                                                stiff_P=x["P"]))
        b = _built(_mixed(), frame, q)
        assert a["hinge"]["par"]["c3"] == pytest.approx(b["hinge"]["par"]["c3"])
        assert a["hinge"]["sf"] == pytest.approx(b["hinge"]["sf"])
        base = _built(_mixed(), frame, _make("steel", use))
        assert abs(a["hinge"]["par"]["c3"] / base["hinge"]["par"]["c3"] - 1.0) > 1e-3
    else:
        q = dataclasses.replace(p, table=dict(p.table, lb_ratio=0.0))
        b = _built(_mixed(), frame, q, P=10.0)
        # (22 Dec 2026: point by point - nested lists are not for approx in every pytest; the same values and tolerance)
        assert len(a["used"]["points"]) == len(b["used"]["points"])
        for u, v in zip(a["used"]["points"], b["used"]["points"]):
            assert tuple(u) == pytest.approx(tuple(v))


@pytest.mark.parametrize("material,use,frame", [("concrete", "Beam", "B0"), ("steel", "Beam", "SB"),
                                                ("concrete", "Column", "C0")])
def test_edit_as_user_defined_keeps_the_hinge(app, monkeypatch, material, use, frame):
    """Assign > Values > Edit as User Defined: a new property with the member's curve as typed points, for this frame."""
    m, p = _mixed(), _make(material, use)
    before = _built(m, frame, p)
    m.frames[frame].hinges = []
    HG, doc, d = _assign(app, m, [frame], p)
    for c in (HG.HingePropertiesDialog, HG.InteractingHingeDialog):
        monkeypatch.setattr(c, "exec", lambda self: (self.accept(), self.result())[1])

    def use_it(self):
        self.curve.typed.click()
        return self.result()
    monkeypatch.setattr(HG.HingeValuesDialog, "exec", use_it)
    d.values()
    d.accept()
    m = doc.model
    n = m.frames[frame].hinges[0].property
    q = m.hinge_properties[n]
    assert n == p.name + " User" and q.table == {} and m.hinge_properties[p.name].table
    after = next(r for r in _generated(m) if r["frame"] == frame)
    if p.is_interacting:
        pts = q.pm_curves[0]["points"]
        assert pts[1][0] == pytest.approx(before["own"]["M2"][0], rel=1e-5) and q.par["measure"] == "rotation"
        return
    a, b = before["used"], after["used"]
    assert [x for q_ in b["points"] for x in q_] == pytest.approx([x for q_ in a["points"] for x in q_], rel=1e-4, abs=1e-9)
    # (the points as typed: 6 digits; steel's My there Z Fye, here also of the beam's own small P)
    assert b["acceptance"] == pytest.approx(a["acceptance"], abs=1.01e-5)  # (its fields: 5 decimals)


def _coupled(dims, curves, **k):
    c = [(1e6, 0, 0), (-1e6, 0, 0), (0, 1e5, 0), (0, -1e5, 0), (0, 0, 2e5), (0, 0, -2e5)]
    s = PH.Surface(c, (1e6, 1e5, 2e5))
    return PH.CoupledHinge(dims, "I", s, curves, [1e9] * len(dims), **k)


def test_symmetry_and_the_axial_force_of_m2_m3():
    def cv(a, r):
        return {"P": 0.0, "angle": a, "points": [(0.0, 1.0), (r, 1.0), (r, 0.2), (2 * r, 0.2)], "acceptance": None}
    h = _coupled(("M2", "M3"), [cv(0.0, 0.01), cv(90.0, 0.03)], symmetric=True)
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):  # (45 degrees in each quadrant: halfway)
        assert h._first_yield([sx * 1e4, sy * 1e4])["pts"][1, 0] == pytest.approx(0.02)
    # the surface |P|/1e6 + |M2|/1e5 + |M3|/2e5 = 1 cut at P: M3 = (1 - 0.4) 2e5
    h = _coupled(("M2", "M3"), [cv(0.0, 0.01)], P=-4e5)
    G, b = h._G(1.0)
    assert min(bb / g for g, bb in zip(G[:, 1], b) if g > 0) == pytest.approx(0.6 * 2e5)
    with pytest.raises(ValueError, match="beyond"):
        _coupled(("M2", "M3"), [cv(0.0, 0.01)], P=-1.1e6)._G(1.0)


def test_extra_points_keep_the_states():
    pts = [(0.0, 1.0), (0.01, 1.05), (0.03, 1.1), (0.03, 0.2), (0.06, 0.2)]
    h = _coupled(("M3",), [{"P": 0.0, "angle": 90.0, "points": pts, "acceptance": (0.005, 0.02, 0.03)}],
                 fixed_angle=90.0, names=("B", "BC", "C", "D", "E"))
    y = h._first_yield([2e5])
    for r, want in ((0.02, "B to C"), (0.05, "D to E"), (0.07, ">E")):
        h.T = dict(h.T, ep=[r], x=[r], W=r, **{"yield": y})
        assert h.state_and_performance()[0] == want


def test_curvature_and_yield_rotation_of_an_interacting_hinge(app):
    """Rotation = curvature x hinge length; Use Yield Rotation = x Z Fye L / (6 E I) about each axis."""
    from structstudio.engine.nonlinear import builder as B
    m = _mixed()
    fr = m.frames["SC"]
    a, b = m.points[fr.point_i], m.points[fr.point_j]
    L = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * m.units.factor("length")
    base = HingeProperty("K", "IPMM", [(0.0, 1.0), (0.05, 1.1), (0.05, 0.2), (0.1, 0.2)], force_sf=0.0, deformation_sf=1.0,
                         acceptance=(0.01, 0.02, 0.03), hysteresis="Isotropic", pm_surface="AISC 342-22",
                         yield_from_member=True)
    got = {}
    made = B.NonlinearBuilder.coupled_hinge

    def spy(self, prop, *x, **k):
        got[prop.name] = made(self, prop, *x, **k)
        return got[prop.name]
    B.NonlinearBuilder.coupled_hinge = spy
    try:
        _built(m, "SC", dataclasses.replace(base, curve_kind="curvature", curve_length_relative=True, curve_length_rel=0.1))
        c = got["K"].curves[0]
        per_m = m.units.factor("inverse_length")
        # (22 Dec 2026, changed on purpose - Codex P0-02) of the clear length: the beam at its top takes 0.30 m
        whole, L = L, L - 0.30 * m.units.factor("length")
        assert c["points"][1][0] == pytest.approx(0.05 * per_m * 0.1 * L)
        assert c["acceptance"][0] == pytest.approx(0.01 * per_m * 0.1 * L)
        L = whole
        _built(m, "SC", dataclasses.replace(base, use_yield_deformation=True, yield_factor=1.0))
        cv = {round(c["angle"]): c for c in got["K"].curves}
        from structstudio.model.section_shapes import section_properties
        sp = section_properties(m.frame_sections[fr.section], torsion=False)
        mat = m.materials["ST"] if "ST" in m.materials else m.materials[m.frame_sections[fr.section].material]
        fy = mat.fye or mat.fy
        for ang, Z, I_ in ((0, sp.Z22, sp.I22), (90, sp.Z33, sp.I33)):
            want = Z * fy * (L / m.units.factor("length")) / (6 * mat.E * I_)
            assert cv[ang]["points"][1][0] == pytest.approx(0.05 * want)
        q = dataclasses.replace(base, curve_kind="curvature", deformation_sf=2.0).convert_units(m.units, UnitSystem("N", "mm"))
        k = m.units.factor("inverse_length") / UnitSystem("N", "mm").factor("inverse_length")
        assert q.deformation_sf == pytest.approx(2.0 * k)
    finally:
        B.NonlinearBuilder.coupled_hinge = made


def test_interacting_window_keeps_its_choices(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _mixed()
    p = HG.default_hinge("K", "steel", "M2-M3", m.units)
    P = {"K": p}
    d = HG.InteractingHingeDialog(Document(m), None, "K", P)
    assert not d.pfix.isHidden() and not d.sym.isHidden() and d.clen.isHidden()
    d.ctype.setCurrentIndex(1)
    assert not d.clen.isHidden() and d.use_yd.isHidden()
    d.clen.setValue(0.2)
    d.extra["BC"].setChecked(True)
    d.sym.setChecked(True)
    d.pfix.setValue(-50.0)
    assert d.tab.rowCount() == 5 and d.tab.verticalHeaderItem(1).text() == "BC"
    d.accept()
    d.deleteLater()
    assert (p.curve_kind, p.curve_length_rel, p.point_labels) == ("curvature", 0.2, ["B", "BC", "C", "D", "E"])
    assert p.par["symmetry"] == "double" and p.par["P_fixed"] == -50.0 and len(p.pm_curves[0]["points"]) == 5
    d = HG.InteractingHingeDialog(Document(m), None, "K", P)
    assert d.ctype.currentData() == "curvature" and d.extra["BC"].isChecked() and d.sym.isChecked()
    d.extra["BC"].setChecked(False)
    d.accept()
    d.deleteLater()
    assert p.point_labels is None and len(p.pm_curves[0]["points"]) == 4
