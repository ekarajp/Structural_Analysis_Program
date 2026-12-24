"""24 Dec 2026 (Codex's Windows retest, E2): the generated hinges exported with what was given, what the analysis takes and why -
read back from the file and set beside the window and the hinge the analysis builds."""
import csv

import pytest

from test_hinge_defaults_fit_20261224 import _mixed, _new, _on, app  # noqa: F401  (the fixture)
from structstudio.engine.nonlinear.builder import NonlinearBuilder
from structstudio.engine.solvers import Engine
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model.nonlinear import HingeProperty


def _file(m, tmp_path, monkeypatch, ext="csv"):
    """(the window's rows, the exported file read back)."""
    from PySide6 import QtWidgets
    from structstudio.app import hinge_dialogs as HG
    before = m.to_json()
    d = HG.GeneratedHingesDialog(m)
    path = str(tmp_path / f"hinges.{ext}")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (path, ""))
    assert d.export() == path and m.to_json() == before  # (nothing of the model touched)
    if ext == "csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            got = list(csv.DictReader(f))
    else:
        from openpyxl import load_workbook
        ws = load_workbook(path).worksheets[0]
        head, *body = ws.iter_rows(values_only=True)
        got = [dict(zip(head, ["" if x is None else str(x) for x in r])) for r in body]
    rows, words = d.rows, [d.changed_words(r) for r in d.rows]
    d.deleteLater()
    return rows, words, got


def _cantilever(m, frame):
    """The other steel member away: this one's far end is joined to nothing."""
    del m.frames["SC" if frame == "SB" else "SB"]


@pytest.mark.parametrize("ext", ("csv", "xlsx"))
@pytest.mark.parametrize("use,frame", (("Beam", "SB"), ("Column", "SC")))
def test_a_free_end_with_both_values_and_the_reason(app, tmp_path, monkeypatch, use, frame, ext):  # noqa: F811
    m = _mixed()
    p = _new("steel", use, model=m)
    _on(m, frame, p)
    _r, _w, held = _file(m, tmp_path, monkeypatch, ext)
    assert not any(x["Given"] or x["Reason"] for x in held)  # (held at both ends: as given)
    _cantilever(m, frame)
    rows, words, got = _file(m, tmp_path, monkeypatch, ext)
    by = {x["Item"]: x for x in got}
    lc = by["LC / L"]
    assert (float(lc["Given"]), float(lc["Used"]), lc["Unit"], lc["Reason"]) == (0.5, 1.0, "", "the member has a free end")
    assert lc["Frame"] == frame and lc["Name"] == f"{frame}H1" and lc["DOF"] and lc["Location"] == "Start (I)" and lc["Status"] == "Used"
    assert "LC / L: 0.5 given, 1 used - the member has a free end" in words[0]
    assert float(by["Lb / L"]["Used"]) == 0.99 and "Cb 1" in by["Lb / L"]["Reason"]
    # the same as what the hinge is built with
    from structstudio.design.hinge_limits import assigned
    am = build_analysis_model(m)
    q = assigned(m, m.frames[frame].hinges[0], am, frame)
    own = q.dof in ("PARS", "PARC")
    assert (q.lc_ratio if own else q.table["lv_ratio"]) == float(lc["Used"])
    assert (q.par["lb"] if own else q.table["lb_ratio"]) == float(by["Lb / L"]["Used"])


def test_every_other_value_the_program_puts_in_place_of_the_given_one(app, tmp_path, monkeypatch):  # noqa: F811
    """No scale factor given, a negative stiffness over the member's own, a place within a rigid end offset."""
    m = _mixed()
    p = HingeProperty("U", "M3", [(0.0, 100.0), (0.02, 110.0)], acceptance=(0.005, 0.01, 0.02))
    _on(m, "SB", p)
    f = m.frames["SB"]
    f.hinge_negative_stiffness = 0.8
    rows, words, got = _file(m, tmp_path, monkeypatch)
    by = {x["Item"].removesuffix(" +"): x for x in got}
    assert (by["Force SF"]["Given"], float(by["Force SF"]["Used"]), by["Force SF"]["Unit"]) == ("none", 1.0, "kN-m")
    n = by["Limiting negative stiffness"]
    assert (float(n["Given"]), float(n["Used"]), n["Status"]) == (0.8, 0.5, "Used, not as given")
    e = Engine(m, build_analysis_model(m))
    hg = next(h for q in NonlinearBuilder(m, e.am, e.asm).frames().values() for h in getattr(q, "hinges", ()))
    assert float(by["Yield force B"]["Used"]) * 1e3 == pytest.approx(hg.material.backbone.pf[1], rel=1e-9)
    assert len(rows[0]["changed"]) == len(words[0].split("; ")) == sum(bool(x["Reason"]) for x in got if not x["Item"].endswith(" -"))


def test_in_the_units_shown_and_the_cases_too(app, tmp_path, monkeypatch):  # noqa: F811
    m = _mixed()
    _on(m, "SB", HingeProperty("U", "M3", [(0.0, 1.0)], force_sf=100.0, acceptance=(0.005, 0.01, 0.02)))
    m.add_time_history_case("TH", [], method="FNA", n_steps=2, dt=0.01, geometric_nonlinearity="LargeDisplacement")
    m.options.hinges_in_fna = True
    _r, _w, a = _file(m, tmp_path, monkeypatch)
    m2 = m.convert_units("N mm")
    _r, _w, b = _file(m2, tmp_path, monkeypatch)
    x, y = ({r["Item"]: r for r in q} for q in (a, b))
    assert float(y["Yield force B +"]["Used"]) == pytest.approx(1e6 * float(x["Yield force B +"]["Used"]), rel=1e-9)
    assert x["Yield force B +"]["Unit"] == "kN-m" and y["Yield force B +"]["Unit"] == "N-mm"
    c = x["Load case"]
    assert (c["Name"], c["Given"], c["Used"]) == ("TH", "Large displacements", "P-Delta") and "no large displacements" in c["Reason"]
