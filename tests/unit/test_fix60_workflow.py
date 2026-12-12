"""The 60-item list of 12 Dec 2026: one model taken through the whole way of work - a drawing
linked, members made and changed, bars given, the units changed, undo / redo, analysis, the
picture's value and the tables read, Save As, another project opened in between, the file
opened again, the results exported - and the data compared at every stop.

Through the Document and the forms without a screen (the main window is not driven here).
"""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from structstudio import Model, analyze

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

DETAIL = Path(__file__).parents[1] / "data" / "fix60" / "detail"


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _plan(folder, length_mm):
    from test_references import dxf, line
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "plan.dxf"
    p.write_text(dxf(line(0, 0, length_mm, 0), insunits=4), encoding="ascii")
    return p


def _drawn_length(doc):
    from structstudio.app import cadref
    ref = next(iter(doc.model.references.values()))
    d, why = cadref.drawing_of(ref, doc.model, doc.path)
    assert d is not None, why
    return float(d.seg[:, [0, 2]].max() - d.seg[:, [0, 2]].min())


def _bars(model):
    from structstudio.app.rebar_3d import model_bars
    b = model_bars(model)
    L = model.units.factor("length")
    return (len(b.long), len(b.tie), len(b.splice),
            round(sum(float(np.linalg.norm(np.diff(p * L, axis=0), axis=1).sum()) for p, _d, _o, _s in b.long), 6))


def test_one_model_from_a_linked_drawing_to_the_exported_results(app, tmp_path):
    from structstudio.app import cadref, scene
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.document import Document
    from structstudio.model.column_rebar import copy_to_columns, own_bars
    from structstudio.provenance import model_hash, provenance
    from structstudio.results.equilibrium import equilibrium

    # 1. the project, saved, with a drawing linked (6000 mm long in the drawing's own mm)
    job = tmp_path / "งาน A"
    doc = Document()
    doc.open(str(_copy(DETAIL / "input-two-storey.ssj.json", job / "tower.ssj.json")))
    cadref.add_reference(doc, str(_plan(job / "cad", 6000)))
    assert _drawn_length(doc) == pytest.approx(6000.0)

    # 2. members made and changed: a load pattern and a case, a point load, a beam's joint moved and put back
    def loads(m):
        m.add_load_pattern("Live", "Live")
        m.add_linear_static_case("Live")
        m.add_point_load("R0_1", "Live", force=(25.0, -10.0, -60.0))
        m.add_frame_distributed_load("B0", "Live", 8.0)
    doc.edit(loads, "model")
    before_move = model_hash(doc.model)
    doc.edit(lambda m: setattr(m.points["R6_1"], "x", m.points["R6_1"].x + 0.25), "model")
    assert model_hash(doc.model) != before_move
    doc.undo()
    assert model_hash(doc.model) == before_move  # (undo: the model as it was, to the last bit of its file)
    doc.redo()
    doc.undo()

    # 3. bars: taken off a column and copied back, then edited in the form
    doc.edit_design(lambda m: setattr(m.frames["U6"], "rebar", None), "design")
    doc.edit_design(lambda m: copy_to_columns(m, "C6", ["U6"]), "design")
    assert own_bars(doc.model.frames["U6"]).bar_size == own_bars(doc.model.frames["C6"]).bar_size
    w = ColumnRebarDialog(doc, ["C0", "U0"])
    w.tab_of["U0"].bars_2.setValue(4)
    pending = [(x.get("severity"), x["text"]) for x in w.checks.items]
    w.accept()
    assert own_bars(doc.model.frames["U0"]).bars_2 == 4
    again = ColumnRebarDialog(doc, ["C0", "U0"])
    again.redraw()
    assert [(x.get("severity"), x["text"]) for x in again.checks.items] == pending  # (before OK = after OK)
    again.reject()
    bars_m = _bars(doc.model)

    # 4. the units changed and back by undo; the bars and the drawing are the same things
    doc.change_units("N mm")
    assert doc.model.units.length == "mm" and _bars(doc.model) == bars_m
    assert _drawn_length(doc) == pytest.approx(6000.0)
    doc.undo()
    assert doc.model.units.length == "m" and _bars(doc.model) == bars_m
    doc.redo()
    assert doc.model.units.length == "mm"

    # 5. analysis: statics by hand, the picture's value against the table
    doc.results = analyze(doc.model)
    eq = equilibrium(doc.results, "Live")
    L = 6.0  # (the beam B0, 8 kN/m over its length)
    assert eq["checked"] and eq["ok"]
    rows = dict(eq["rows"])
    applied = np.array(rows["Applied"][:3], float) * doc.model.units.force_factor / 1000.0  # kN
    assert applied == pytest.approx([25.0, -10.0, -60.0 - 8.0 * L], abs=1e-6)
    assert np.abs(np.array(rows["Difference"][:3], float)).max() <= eq["limit"][0]
    tr = doc.results.displacement_trace("Live")
    k = scene.display_length(doc.model)[0]
    table = {r["Point"]: r for r in doc.results.joint_displacements("Live")}
    if tr["point"]:
        row = table[tr["point"]]
        assert np.linalg.norm([row["Ux"], row["Uy"], row["Uz"]]) == pytest.approx(tr["value"], rel=1e-12)
    shown_mm = tr["value"] * k
    assert shown_mm > 0 and scene.trace_lines(doc.model, tr)[0].startswith(f"{shown_mm:.4g} mm at ")

    # 6. Save As into another folder; another project opened in between; then this one again
    other = tmp_path / "งาน B" / "tower copy.ssj.json"
    other.parent.mkdir()
    doc.save(str(other))
    saved_hash, saved_bars = model_hash(doc.model), _bars(doc.model)
    assert _drawn_length(doc) == pytest.approx(6000.0)  # (the drawing of A, from B's folder)
    between = Document()
    between.open(str(_copy(DETAIL / "CD01-Tee.ssj.json", tmp_path / "อื่น" / "tee.ssj.json")))
    assert "T1200x600-w300" in between.model.frame_sections and model_hash(doc.model) == saved_hash
    back = Document()
    back.open(str(other))
    assert model_hash(back.model) == saved_hash and _bars(back.model) == saved_bars
    assert back.model.units.length == "mm" and _drawn_length(back) == pytest.approx(6000.0)
    assert own_bars(back.model.frames["U0"]).bars_2 == 4

    # 7. the file opened again gives the same answer, and the export says which model it is of
    back.results = analyze(back.model)
    tr2 = back.results.displacement_trace("Live")
    assert tr2["value"] == pytest.approx(tr["value"], rel=1e-9) and tr2["point"] == tr["point"]
    data = {"provenance": provenance(back.model, back.results, path=back.path, status=back.results_status()[0]),
            **back.results.to_dict()}
    out = tmp_path / "งาน B" / "results.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    read = json.loads(out.read_text(encoding="utf-8"))
    assert read["provenance"]["model"]["sha256"] == saved_hash and read["provenance"]["model"]["file"] == "tower copy.ssj.json"
    assert read["provenance"]["units"] == {"force": "N", "length": "mm", "temperature": "C"}
    base = read["cases"]["Live"]["base_reaction"]["max"]
    assert np.array(base[:3]) / 1000.0 == pytest.approx([-25.0, 10.0, 60.0 + 8.0 * L], abs=1e-6)  # (reactions = minus the loads)


def _copy(src, dst):
    import shutil
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst
