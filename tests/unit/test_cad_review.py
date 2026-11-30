"""CAD references: the faults found by the review of 2026-11-28 (reports/CAD-Review-20261128),
one test (or more) each.  The test names say what is checked; the review's numbers are kept
where it gave them.

* snapping to a curve is on the curve, not on its chords (a chord of 7.5 degrees of a
  circle of 100 m lies 214 mm inside it): lines across circles / arcs / ellipses / splines /
  Bezier curves of a PDF, the nearest point, the foot of a perpendicular - and a beam drawn
  with the Beam tool over them has its joints there after Save and Open;
* an entity in its own coordinate system (an extrusion direction other than Z) lies where
  CAD puts it, with its height;
* the unit of a DXF: every $INSUNITS code (the US survey foot of 1200 / 3937 m), a code
  that is no unit said so; numbers typed with a decimal comma;
* a new version of a file, another file, another page: the unit and scale it states are
  checked against the ones the reference was placed with (follow or keep, the sizes shown);
  a page with several scales is told;
* a model made by the New Model form is unsaved; a JSON file that is no model is not opened;
* files and stories: a moved project keeps its links through Save; a copied project reads
  its own drawings (and says the original is there too); a linked file that cannot be read
  is said, with the age of the copy shown instead; a drawing whose story (or tower) was
  deleted is shown and snapped on no plan until a story is chosen;
* what CAD does not show is not shown or snapped to: invisible entities, blocks inserted on
  a frozen layer, layer names in another case; XREFs and incomplete entities are told; the
  survey points count in the extents; a PDF's crop box, form boxes, clip rules (W / W*),
  white masks only where they are painted, transparent strokes, texts outside their clip,
  snap points under a mask; lines read as hatch patterns are counted and can be shown;
* the forms: a PDF whose first page is blank opens on the first page with lines; several
  files dropped are all placed and the result said; Place is one undo step; Start Align
  from Manage starts the tool; Enter in a field of Manage presses no button; a hidden
  drawing is not zoomed to an empty place; the right-click finds a drawing whatever its
  snapping; a line of one drawing crossing a line of another, or a member, is a snap point;
  the Place form scrolls on a small screen with OK in sight;
* the document: an analysis setting stays unsaved through an edit and its undo; a file
  saved by another window since it was opened is not overwritten unasked; Save As to a
  folder that is not there is said and asked again; the command line reads files as the
  window does and fails when nothing is read; embedded copies no one holds are let go.

The window part runs in a child interpreter, as the other window tests."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_references import (_click, _doc, _g, _plan, _plan_pdf, arc, block, circle, dxf,  # noqa: E402
                             insert, line, lwpoly, pdf)

from structstudio.app import cadref  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.numbers import parse_number  # noqa: E402
from structstudio.io.dxf_read import INSUNITS, UNIT_TO_M, read_dxf  # noqa: E402
from structstudio.model import Model, ModelError  # noqa: E402
from structstudio.model import references as model_refs  # noqa: E402
from structstudio.io.pdf_read import PT_TO_MM, read_pdf  # noqa: E402
from structstudio.model.references import CadReference  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data", "cad_review")
CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")

RAY = math.radians(3.75)  # the review's ray: half way along a chord of a circle, where it is furthest off


def _snapper(dwg, unit="m"):
    ref = CadReference(name="R", path="x", unit=unit)
    return cadref.RefSnapper([(ref, dwg)], unit)


def _kind(snap, uv, kind, r=0.5, **kw):
    return [h[0] for h in snap.hits(uv, r, kinds=[kind], nearest=kind == "nearest", **kw)]


# ------------------------------------------------------------------- curves, as curves
@core
def test_a_line_across_a_circle_snaps_on_the_circle_not_on_its_chord():
    """Review G1/U1: circle R = 100 m, a ray at 3.75 deg; the snap was 214.11 mm inside."""
    d = read_dxf(os.path.join(DATA, "circle-snap.dxf"))
    snap = _snapper(d)
    exact = (100 * math.cos(RAY), 100 * math.sin(RAY))
    for r in (0.5, 0.005):  # (the review's 0.5 m, and a click within 5 mm)
        got = _kind(snap, exact, "intersection", r)
        assert len(got) == 1 and math.dist(got[0], exact) < 1e-9
    # the chord there: 214.11 mm inside (what was snapped to)
    S = d.seg[d.seg_curve]
    u = np.array([math.cos(RAY), math.sin(RAY)])
    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])
    dist = [cross(s[2:] - s[:2], -s[:2]) / cross(s[2:] - s[:2], u) for s in S if abs(cross(s[2:] - s[:2], u)) > 0]
    on = [x for x in dist if 0 < x < 100.0001]
    assert 100 - max(on) == pytest.approx(100 * (1 - math.cos(math.radians(3.75))), rel=1e-6)
    # nearest point and the foot of a perpendicular: on the circle too
    q = (100 * math.cos(0.3), 100 * math.sin(0.3) + 0.2)
    (p,) = _kind(snap, q, "nearest")
    assert math.hypot(*p) == pytest.approx(100.0, abs=1e-9)
    assert math.atan2(p[1], p[0]) == pytest.approx(math.atan2(q[1], q[0]), abs=1e-12)
    (f,) = _kind(snap, (0.05, 100.02), "perpendicular", previous=(0.0, 0.5))
    assert f == pytest.approx((0.0, 100.0), abs=1e-9)


@core
def test_arcs_bulges_ellipses_and_scaled_blocks_snap_exactly():
    a = math.radians(20)
    blk = block("RING", circle(0, 0, 10))
    ents = (arc(0, 0, 50, 0, 90) + line(0, 0, 80 * math.cos(a), 80 * math.sin(a)) +
            # a polyline with a bulge: a half circle from (100, 0) to (140, 0), centre (120, 0), R 20
            lwpoly([(100, 0, 1.0), (140, 0)]) + line(120, 0, 120 + 30 * math.cos(1.0), -30 * math.sin(1.0)) +
            # a circle of R 10 inserted at (200, 0) twice as wide, turned 30 deg: an ellipse
            insert("RING", 200, 0, sx=2.0, sy=1.0, rot=30) + line(200, 0, 230, 0) +
            # two circles crossing
            circle(300, 0, 10) + circle(312, 0, 10))
    d = read_dxf(dxf(ents, blocks=blk).encode())
    snap = _snapper(d)
    p = (50 * math.cos(a), 50 * math.sin(a))
    assert _kind(snap, p, "intersection", 0.01) == [pytest.approx(p, abs=1e-9)]
    # (bulge + 1: a half circle turning to the left - from (100, 0) round below (120, 0))
    p = (120 + 20 * math.cos(1.0), -20 * math.sin(1.0))
    assert _kind(snap, p, "intersection", 0.05) == [pytest.approx(p, abs=1e-9)]
    assert d.seg[d.seg_curve][:, (1, 3)].min() == pytest.approx(-20.0, abs=1e-9)
    # the ellipse: semi axes 20 (at 30 deg) and 10; the line along X from its centre
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    t = math.atan2(-s / 10, c / 20)  # where (20 c cos t - 10 s sin t, 20 s cos t + 10 c sin t) has y = 0
    x = 200 + 20 * c * math.cos(t) - 10 * s * math.sin(t)
    x = x if x > 200 else 200 + (200 - x)
    got = _kind(snap, (x, 0.0), "intersection", 0.2)
    assert len(got) == 1 and got[0] == pytest.approx((x, 0.0), abs=1e-9)
    # the two circles: at x = 306, y = +-8
    assert _kind(snap, (306.0, 8.0), "intersection", 0.3) == [pytest.approx((306.0, 8.0), abs=1e-9)]


@core
def test_a_spline_crossed_by_a_line_snaps_on_the_spline():
    from scipy.interpolate import BSpline
    from scipy.optimize import brentq
    ctrl = [(0, 0), (30, 60), (70, -40), (100, 20), (140, 10)]
    knots = [0, 0, 0, 0, 0.4, 1, 1, 1, 1]
    body = [(0, "SPLINE"), (8, "0"), (70, 8), (71, 3), (72, len(knots)), (73, len(ctrl))]
    body += [(40, k) for k in knots]
    for x, y in ctrl:
        body += [(10, x), (20, y), (30, 0)]
    ents = _g(*body) + line(50, -50, 50, 50)
    d = read_dxf(dxf(ents).encode())
    b = BSpline(np.array(knots, float), np.array(ctrl, float), 3)
    u = brentq(lambda t: b(t)[0] - 50.0, 0.2, 0.6)
    exact = (50.0, float(b(u)[1]))
    got = _kind(_snapper(d), exact, "intersection", 0.2)
    assert len(got) == 1 and math.dist(got[0], exact) < 1e-7
    # (its chords would have put it this far off)
    S = d.seg[d.seg_curve]
    k = np.flatnonzero((np.minimum(S[:, 0], S[:, 2]) <= 50) & (np.maximum(S[:, 0], S[:, 2]) >= 50))[0]
    y_chord = S[k, 1] + (50 - S[k, 0]) / (S[k, 2] - S[k, 0]) * (S[k, 3] - S[k, 1])
    assert abs(y_chord - exact[1]) > 1e-3


@core
def test_a_pdf_curve_crossed_by_a_line_snaps_on_the_curve():
    pytest.importorskip("pypdf")
    k = 0.5522847498 * 50
    circle_ = f"""450 300 m 450 {300 + k} {400 + k} 350 400 350 c {400 - k} 350 350 {300 + k} 350 300 c
                 350 {300 - k} {400 - k} 250 400 250 c {400 + k} 250 450 {300 - k} 450 300 c S"""
    ray = f" 400 300 m {400 + 80 * math.cos(RAY)} {300 + 80 * math.sin(RAY)} l S"
    d = read_pdf(pdf([circle_ + ray]))
    assert len(d.bez) == 4 and (d.seg_cid[d.seg_curve] != 0).all()
    # the Bezier curve itself where the ray crosses it (by bisection on the curve)
    b = d.bez[0]

    def at(t):
        u = 1 - t
        w = (u ** 3, 3 * u * u * t, 3 * u * t * t, t ** 3)
        return np.array([sum(w[i] * b[2 * i] for i in range(4)), sum(w[i] * b[2 * i + 1] for i in range(4))])
    c = np.array([400 * PT_TO_MM, 300 * PT_TO_MM])
    lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p = at(mid) - c
        lo, hi = (mid, hi) if math.atan2(p[1], p[0]) < RAY else (lo, mid)
    exact = at(lo)
    got = _kind(_snapper(d, "mm"), exact, "intersection", 0.5)
    assert len(got) == 1 and math.dist(got[0], exact) < 1e-9


@core
def test_an_entity_in_its_own_coordinate_system_lies_where_cad_puts_it():
    """Review D3: a circle R 2 at (0, 0, 10) of extrusion (0, 0.6, 0.8): centre (0, 6, 8) in the
    world, Y from 4.4 to 7.6 (it read 0 and -1.6 to 1.6)."""
    d = read_dxf(os.path.join(DATA, "inclined-ocs.dxf"))
    assert d.extents == pytest.approx((-2.0, 4.4, 2.0, 7.6), abs=1e-9)
    snap = _snapper(d)
    assert _kind(snap, (0.0, 6.0), "center", 0.001) == [pytest.approx((0.0, 6.0), abs=1e-12)]
    assert _kind(snap, (0.0, 0.0), "center", 0.001) == []
    # a polyline with an elevation and a bulge in such a plane: the arc foreshortened as an ellipse
    n = (0.0, 0.6, 0.8)
    ents = _g((0, "LWPOLYLINE"), (8, "0"), (90, 2), (70, 0), (38, 10.0), (10, -2), (20, 0), (42, 1.0),
              (10, 2), (20, 0), (210, n[0]), (220, n[1]), (230, n[2]))
    d = read_dxf(dxf(ents).encode())
    ys = d.seg[:, (1, 3)]
    # OCS X = (1, 0, 0), Y = N x X = (0, 0.8, -0.6): the half circle below its chord (bulge + = left
    # going from -2 to 2 is +Y of the OCS) -> world Y from 6 to 6 + 0.8 * 2
    assert ys.min() == pytest.approx(6.0, abs=1e-9) and ys.max() == pytest.approx(7.6, abs=1e-3)
    assert d.arcs[0][:2] == pytest.approx((0.0, 6.0))


# ------------------------------------------------------------------- units and numbers
def _width(doc, name):
    """The width of a reference's picture in the model (model length)."""
    r = doc.model.references[name]
    d, why = cadref.drawing_of(r, doc.model, doc.path)
    assert d is not None, why
    P = np.array([r.to_plane(t, doc.model.units.length) for t in d.seg.reshape(-1, 2)])
    return float(P[:, 0].max() - P[:, 0].min())


@core
def test_every_insunits_code_and_the_us_survey_foot():
    """Review D1: geo-survey-feet.dxf states INSUNITS 21; 600 units are 182.88036576 m (it was
    offered as inches: 15.24 m)."""
    assert UNIT_TO_M == model_refs.UNIT_TO_M  # (the reader and the model agree)
    assert set(INSUNITS) == set(range(1, 17)) | {21, 22, 23, 24}
    assert UNIT_TO_M["usft"] == 1200 / 3937
    for name in ("geo-survey-feet.dxf", "survey-us-feet.dxf"):
        d = read_dxf(os.path.join(DATA, name))
        assert (d.unit, d.unit_code) == ("usft", 21)
        doc = Document(Model("t", "kN m"))
        n = cadref.add_reference(doc, os.path.join(DATA, name))
        assert doc.model.references[n].unit == "usft"
        assert _width(doc, n) == pytest.approx(182.88036576, abs=1e-8)
    # a code that is no drawing unit (light years): the size is guessed and the form says so
    d = read_dxf(dxf(line(0, 0, 6000, 0), insunits=19).encode())
    assert d.unit is None and d.unit_unknown() and d.guess_unit() == "mm"
    assert not read_dxf(dxf(line(0, 0, 1, 0), insunits=0).encode()).unit_unknown()


@core
def test_numbers_with_a_decimal_comma():
    """Review U2: "0,5" was read as 5, "1:12,5" as 125."""
    for text, dec, v in (("0,5", ".", 0.5), ("0,5", ",", 0.5), ("12,5", ".", 12.5), ("1,000", ".", 1000.0),
                         ("1,000", ",", 1.0), ("1.000", ",", 1000.0), ("1.234,5", ".", 1234.5),
                         ("1,234.5", ",", 1234.5), ("0,500", ".", 0.5), ("2,5e3", ".", 2500.0), ("-0.25", ".", -0.25)):
        assert parse_number(text, dec) == v, text
    for bad in ("1,23,4", "1,2.3", "abc", "", "1..2"):
        with pytest.raises(ValueError):
            parse_number(bad, ".")


def _line_file(path, coords=(0, 0, 5000, 0), units=4):
    path.write_text(dxf(line(*coords), insunits=units), encoding="ascii")
    return str(path)


@core
def test_a_new_version_in_another_unit_is_followed_or_kept_with_the_sizes_shown(tmp_path):
    """Review R1 (reload_units): a line of 5 m in mm sent again in m: after Reload it was 0.005 m."""
    doc = _doc()
    fn = tmp_path / "arch.dxf"
    n = cadref.add_reference(doc, _line_file(fn))
    r = doc.model.references[n]
    assert (r.kind, r.file_unit, r.unit) == ("dxf", "mm", "mm")
    assert _width(doc, n) == pytest.approx(5.0)
    _line_file(fn, (0, 0, 5, 0), 6)
    got = cadref.reload_check(doc)
    rd = got[n]
    assert rd["ask"] and rd["default"] == "follow"
    assert rd["before"][0] == pytest.approx(5.0) and rd["sizes"]["follow"][0] == pytest.approx(5.0)
    assert rd["sizes"]["keep"][0] == pytest.approx(0.005)
    depth = len(doc._undo)
    cadref.refresh_embedded(doc, None, None, cadref.changes_for(got))
    assert _width(doc, n) == pytest.approx(5.0) and doc.model.references[n].unit == "m"
    assert len(doc._undo) == depth + 1
    # asked again: nothing to ask (the file states what was accepted)
    assert cadref.reload_check(doc) == {}
    # keep: the unit stays, the new statement is remembered
    _line_file(fn, (0, 0, 5000, 0), 4)
    got = cadref.reload_check(doc)
    cadref.refresh_embedded(doc, None, None, cadref.changes_for(got, {n: "keep"}))
    r = doc.model.references[n]
    assert (r.unit, r.file_unit) == ("m", "mm") and _width(doc, n) == pytest.approx(5000.0)


@core
def test_relink_keeps_a_calibration_of_the_same_sheet_and_resets_for_another_kind(tmp_path):
    """Review R2 (relink_pdf): an embedded PDF at 1:125 linked to the same PDF became 1:100; linked
    to a DXF of 5 m it was 625 m."""
    pytest.importorskip("pypdf")
    f = _plan_pdf(tmp_path)
    doc = _doc()
    n = cadref.add_reference(doc, f, embed=True, link=False, scale=125)
    cadref.relink(doc, n, f)
    assert doc.model.references[n].scale == 125.0
    doc = _doc()
    n = cadref.add_reference(doc, f, embed=True, link=False, scale=125)
    rd = cadref.relink_check(doc, n, _line_file(tmp_path / "true5000mm.dxf"))
    assert rd["kind_changed"] and not rd["ask"]
    cadref.relink(doc, n, str(tmp_path / "true5000mm.dxf"))
    r = doc.model.references[n]
    assert (r.kind, r.unit, r.scale) == ("dxf", "mm", 1.0) and _width(doc, n) == pytest.approx(5.0)
    # a model saved before the reference kept what its file said: told from the drawing itself
    doc = _doc()
    n = cadref.add_reference(doc, f, embed=True, link=False, scale=125)
    r = doc.model.references[n]
    r.kind, r.file_scale = "", None
    assert cadref.kind_of(r, cadref.drawing_of(r, doc.model)[0]) == "pdf"
    cadref.relink(doc, n, f)
    assert doc.model.references[n].scale == 125.0


@core
def test_another_page_takes_its_own_scale_and_several_scales_are_told():
    """Review R3: Manage, page 1 (1:100) -> page 2 (1:200): it stayed 1:100, 3.53 m for 7.06 m."""
    pytest.importorskip("pypdf")
    doc = Document(Model("t", "kN m"))
    n = cadref.add_reference(doc, os.path.join(DATA, "mixed-scales.pdf"))
    assert doc.model.references[n].scale == 100.0
    rd = cadref.page_check(doc, n, 2)
    assert not rd["ask"] and rd["sizes"]["follow"][0] == pytest.approx(7.0556, abs=1e-3)
    cadref.set_page(doc, n, 2)
    assert doc.model.references[n].scale == 200.0 and _width(doc, n) == pytest.approx(7.0556, abs=1e-3)
    # calibrated by hand on page 2: going back to page 1 asks (the default follows the page)
    cadref.change_reference(doc, n, scale=150.0)
    rd = cadref.page_check(doc, n, 1)
    assert rd["ask"] and rd["sizes"]["keep"][0] == pytest.approx(3.5278 * 1.5, abs=1e-3)
    cadref.set_page(doc, n, 1, choice="keep")
    assert doc.model.references[n].scale == 150.0
    # one page, two viewports 1:100 and 1:20: both stated, the largest offered
    from structstudio.app.ref_ui import scales_note
    from structstudio.io.pdf_read import read_pdf as rp
    d = rp(os.path.join(DATA, "two-scales.pdf"))
    assert d.plot_scales == [100.0, 20.0] and d.plot_scale == 100.0
    assert "1:100, 1:20" in scales_note(d)


@core
def test_a_new_model_is_unsaved_and_a_json_file_that_is_no_model_is_not_opened(tmp_path):
    """Review F1 / F2: a model of 144 joints from the New Model form was not dirty; a settings
    file opened as an empty model and was overwritten on Save."""
    from structstudio.app.templates import new_building
    doc = Document()
    doc.set_new(new_building(x_spacings=(6,), y_spacings=(5,), story_heights=(3,), grid_only=False))
    assert doc.dirty and doc.path is None
    doc.set_new(Model("Untitled", "kN m"))
    assert not doc.dirty
    foreign = tmp_path / "project-settings.json"
    foreign.write_text(json.dumps({"preferences": {"theme": "blue"}, "activeView": "plan"}), encoding="utf8")
    doc = Document()
    with pytest.raises(ModelError) as e:
        doc.open(str(foreign))
    assert e.value.code == "NOT_A_MODEL" and doc.path is None
    assert json.loads(foreign.read_text(encoding="utf8")) == {"preferences": {"theme": "blue"}, "activeView": "plan"}
    for bad in ("{}", "{\"activeView\": \"plan\"}"):
        with pytest.raises(ModelError):
            Model.from_json(bad)
    # a model of a version before (no schema version written) still opens
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"units": {"force": "kN", "length": "m"}, "points": {}}), encoding="utf8")
    assert Model.from_json(str(old)).units.length == "m"


# ------------------------------------------------------------------- files, revisions, stories
def _src(doc, n):
    kind, where = cadref.source_of(doc.model.references[n], doc.model, doc.path)
    return kind, (os.path.basename(os.path.dirname(where)) + "/" + os.path.basename(where)) if kind == "file" else where


@core
def test_a_moved_project_keeps_its_drawings_through_save_and_open(tmp_path):
    """Review P1 (moved_link): model and DXF moved together; found before Save, lost after."""
    a = tmp_path / "original"
    a.mkdir()
    fn = _line_file(a / "arch.dxf")
    d = _doc()
    n = cadref.add_reference(d, fn)
    d.save(str(a / "project.json"))
    b = tmp_path / "relocated"
    a.rename(b)
    d2 = Document()
    d2.open(str(b / "project.json"))
    assert _src(d2, n) == ("file", "relocated/arch.dxf")
    d2.save()
    assert d2.model.references[n].rel_path == "arch.dxf"
    assert os.path.normcase(d2.model.references[n].path) == os.path.normcase(str(b / "arch.dxf"))
    d3 = Document()
    d3.open(str(b / "project.json"))
    assert _src(d3, n) == ("file", "relocated/arch.dxf") and _width(d3, n) == pytest.approx(5.0)
    assert not [t for lv, t in d3.notes if lv == "warning"]
    # saved as another file in another folder: the relative path is from there
    other = tmp_path / "elsewhere"
    other.mkdir()
    d3.save(str(other / "copy.json"))
    assert d3.model.references[n].rel_path == "../relocated/arch.dxf"


@core
def test_a_copied_project_reads_its_own_drawing_and_says_the_other_is_there(tmp_path):
    """Review P2 (copied_project): the copy read the original's drawing, not its own (changed) one."""
    import shutil
    a = tmp_path / "original"
    a.mkdir()
    fn = _line_file(a / "arch.dxf")
    d = _doc()
    n = cadref.add_reference(d, fn)
    d.save(str(a / "project.json"))
    b = tmp_path / "branch"
    shutil.copytree(a, b)
    _line_file(b / "arch.dxf", (0, 0, 12000, 0))
    d2 = Document()
    d2.open(str(b / "project.json"))
    assert _src(d2, n) == ("file", "branch/arch.dxf") and _width(d2, n) == pytest.approx(12.0)
    assert any("beside the model is used" in t and "original" in t for _lv, t in d2.notes)
    assert cadref.other_file(d2.model.references[n], d2.path) == str(a / "arch.dxf")
    # the original project still reads its own
    d1 = Document()
    d1.open(str(a / "project.json"))
    assert _src(d1, n) == ("file", "original/arch.dxf") and _width(d1, n) == pytest.approx(5.0)


@core
def test_a_linked_file_that_cannot_be_read_is_said_with_the_copy_shown(tmp_path):
    """Review P3 (stale_link): the file damaged, the old copy shown with "Linked drawings read again"."""
    d = _doc()
    f = tmp_path / "arch.dxf"
    n = cadref.add_reference(d, _line_file(f), embed=True)
    f.write_text("unreadable CAD export", encoding="ascii")
    cadref.reload_check(d)
    r = d.model.references[n]
    assert cadref.drawing_of(r, d.model)[0] is not None  # (the copy is shown)
    why = cadref.fallback_of(r, d.model)
    assert why and "arch.dxf" in why and "not a DXF" in why
    assert cadref.copy_age(r, d.model)  # (when the copy was taken: kept with it)
    assert "cannot be read" in cadref.describe(r, d.model)
    # the copy's age is saved with the model
    d.save(str(tmp_path / "m.json"))
    m2 = Model.from_json(str(tmp_path / "m.json"))
    assert m2.attachments[r.embedded].when == d.model.attachments[r.embedded].when


@core
def test_a_drawing_of_a_deleted_story_or_tower_is_on_no_plan_until_one_is_chosen(tmp_path):
    """Review P4 (story_delete): Story1 deleted, Story2 down to +3.5 m: the drawing of Story1 was
    shown and snapped on Story2; the drawing of a deleted tower's story on the main tower."""
    d = _doc()
    n = cadref.add_reference(d, _line_file(tmp_path / "arch.dxf"), stories=["Story1"])
    old = [(st.name, st.elevation) for st in d.model.stories_bottom_up()]

    def edit(m):
        m.delete_on_levels(["Story1"])
        m.carry_levels(old, [("Base", 0), ("Story2", 3.5)])
        m.set_stories([("Story2", 3.5)])
    d.edit(edit)
    r = d.model.references[n]
    assert r.stories == ["Story1"] and cadref.shown_in(d.model, "plan", 3.5, "Story2") == []
    # a story chosen again: shown there
    cadref.change_reference(d, n, stories=["Story2"])
    assert [x.name for x in cadref.shown_in(d.model, "plan", 3.5, "Story2")] == [n]
    # undo: the story is back, the drawing on it
    d.undo()
    d.undo()
    assert [x.name for x in cadref.shown_in(d.model, "plan", 3.5, "Story1")] == [n]
    # a tower deleted with its stories
    d = _doc()
    m = d.model
    m.add_tower("T2")
    m.add_story("T2-Base", 0, 0, tower="T2")
    m.add_story("T2-S1", 3.5, 3.5, tower="T2")
    n = cadref.add_reference(d, _line_file(tmp_path / "t2.dxf"), stories=["T2-S1"])
    d.edit(lambda mm: mm.delete_tower("T2"))
    assert cadref.shown_in(d.model, "plan", 3.5, "Story1") == []
    assert d.model.references[n].stories == ["T2-S1"]


# ------------------------------------------------------------------- what is seen
def _shown(d, off=None):
    ref = CadReference(name="R", path="x", unit="m", layers_off=list(d.layers_off if off is None else off))
    m = cadref.seg_shown(d, cadref.visible_layers(ref, d))
    return sorted(tuple(round(v, 6) for v in r) for r in d.seg[m].tolist())


@core
def test_dxf_what_cad_hides_is_not_drawn_nor_snapped():
    """Review D2 (visibility.dxf): an invisible line, a line in a block inserted on a layer that
    is off, a line on "archived" (the layer "Archived", off) - all three were drawn and snapped.

    As CAD does it: an insert on a layer that is off hides what in its block is on layer 0 (it
    takes the insert's layer); what is on a layer of its own stays.  An insert on a *frozen*
    layer hides all of its block.  (The review counted the BEAM line in the block of an insert
    on an off layer as hidden; CAD shows it - so it is kept here.)"""
    d = read_dxf(os.path.join(DATA, "visibility.dxf"))
    assert d.skipped == {"invisible": 1} and d.layers == ["0", "Archived", "BEAM"]
    assert _shown(d) == [(0.0, 2.0, 10.0, 2.0), (50.0, 4.0, 60.0, 4.0)]
    snap = cadref.RefSnapper([(CadReference("R", unit="m", layers_off=list(d.layers_off)), d)], "m")
    assert snap.hits((0, 3), 0.001, kinds=["end"]) == [] and snap.hits((0, 5), 0.001, kinds=["end"]) == []
    # frozen and off, a block with a line on its own layer and one on layer 0
    from test_references import layer_def
    blk = block("M", line(0, 0, 10, 0, "BEAM") + line(0, 1, 10, 1, "0"))
    ents = insert("M", 0, 0, "FRZ") + insert("M", 0, 10, "OFFL") + line(0, 20, 10, 20, "beam")
    d = read_dxf(dxf(ents, layer_def("FRZ", 1, flags=1) + layer_def("OFFL", -2) + layer_def("BEAM", 3), blk).encode())
    assert d.layers == ["0", "FRZ", "OFFL", "BEAM"] and d.layers_frozen == ["FRZ"]
    assert _shown(d) == [(0.0, 10.0, 10.0, 10.0), (0.0, 20.0, 10.0, 20.0)]
    snap = cadref.RefSnapper([(CadReference("R", unit="m", layers_off=list(d.layers_off)), d)], "m")
    assert snap.hits((0, 0), 0.01, kinds=["end"]) == [] and len(snap.hits((0, 10), 0.01, kinds=["end"])) == 1
    # the frozen layer turned on in the list: its block is shown
    assert len(_shown(d, ["OFFL"])) == 4  # (both of the frozen insert, the BEAM line of the other, the loose one)


@core
def test_dxf_xrefs_and_incomplete_entities_are_told_and_points_are_in_the_extents():
    """Review D4, D6, D7."""
    from structstudio.app.ref_ui import drawing_text
    d = read_dxf(os.path.join(DATA, "xref-layout.dxf"))
    assert d.xrefs == [("FLOOR_PLAN", "xref-base.dxf")] and "xref-base.dxf" in drawing_text(d)
    d = read_dxf(os.path.join(DATA, "incomplete.dxf"))
    assert d.skipped == {"LINE (incomplete)": 1} and len(d.seg) == 1
    assert "incomplete" in drawing_text(d)
    assert _snapper(d).hits((8, 8), 0.01, kinds=["end"]) == []
    d = read_dxf(os.path.join(DATA, "independent-points.dxf"))
    assert d.extents == (0.0, 0.0, 25.0, 9.0)
    ref = CadReference(name="R", path="x", unit="m")
    box = cadref.outline(ref, d, "m")
    assert box.min(axis=0).tolist() == [0.0, 0.0] and box.max(axis=0).tolist() == [25.0, 9.0]


@core
def test_dxf_layer_names_in_another_case_and_thai_names_of_an_older_version():
    """Review D8: R2000 writes the layer "แนวเสา" as \\U+0E41...; layers differ only in case."""
    for name in ("grid-thai-R2000.dxf", "grid-thai-R2018.dxf"):
        assert "แนวเสา" in read_dxf(os.path.join(DATA, name)).layers
    # a model saved before kept the escaped name off: it still turns the layer off
    d = read_dxf(os.path.join(DATA, "grid-thai-R2000.dxf"))
    off = ["\\U+0E41\\U+0E19\\U+0E27\\U+0E40\\U+0E2A\\U+0E32"]
    assert not cadref.layers_on(d, off)[d.layers.index("แนวเสา")]


@core
def test_dxf_mtext_angle_is_in_degrees():
    """Review D5: GRID-30 at 30 degrees read as 1718.87 degrees."""
    ents = _g((0, "MTEXT"), (8, "0"), (10, 0), (20, 0), (40, 2.5), (71, 1), (1, "GRID-30"), (50, 30))
    d = read_dxf(dxf(ents + line(0, 0, 1, 0)).encode())
    assert d.texts[0][3] == pytest.approx(30.0)


def _pts(d):
    return sorted((round(x / PT_TO_MM, 3), round(y / PT_TO_MM, 3)) for x, y in d.pts.tolist())


def _ptsegs(d):
    return sorted(tuple(round(v / PT_TO_MM, 3) for v in r) for r in d.seg.tolist())


@core
def test_pdf_what_is_not_seen_on_the_sheet_is_not_drawn_nor_snapped():
    """Review P1-P4 (pdf-cases, import): the numbers are page points from the crop box."""
    pytest.importorskip("pypdf")
    rd = lambda n: read_pdf(os.path.join(DATA, n))  # noqa: E731
    # P1 the crop box and the box of a form cut what reaches past them
    assert _ptsegs(rd("cropbox.pdf")) == [(0.0, 30.0, 100.0, 30.0)]
    assert _ptsegs(rd("cropped-page.pdf")) == [(0.0, 40.0, 90.0, 40.0)]
    assert _ptsegs(rd("form-bbox.pdf")) == [(20.0, 20.0, 60.0, 20.0)]
    # P3 W (nonzero: a ring in a ring turning the same way is no hole) and W* (even-odd)
    assert _ptsegs(rd("winding.pdf")) == [(12.0, 45.0, 108.0, 45.0)]
    assert _ptsegs(rd("even-odd.pdf")) == [(12.0, 45.0, 40.0, 45.0), (70.0, 45.0, 108.0, 45.0)]
    assert _ptsegs(rd("clip-rule.pdf")) == [(20.0, 60.0, 180.0, 60.0)]
    # P2 a white shape under a clipping path covers only where it is painted
    assert _ptsegs(rd("white-clipped.pdf")) == [(10.0, 60.0, 50.0, 60.0), (80.0, 60.0, 190.0, 60.0)]
    assert _ptsegs(rd("clipped-white-mask.pdf")) == [(5.0, 50.0, 20.0, 50.0), (40.0, 50.0, 110.0, 50.0)]
    # a stroke wholly transparent: not seen, not snapped
    d = rd("opacity-zero.pdf")
    assert _ptsegs(d) == [(10.0, 20.0, 190.0, 20.0)] and d.skipped == {"invisible": 1}
    # the ends and centre of a circle under a white mask are no snap points
    d = rd("masked-curve.pdf")
    assert _pts(d) == [] and _ptsegs(d) == [(10.0, 10.0, 30.0, 10.0)]
    # P4 a text wholly outside its clipping path
    assert rd("clipped-text.pdf").texts == []


@core
def test_pdf_lines_read_as_hatch_patterns_are_counted():
    """Review P5 (stair-treads.pdf): the treads read as a hatch, hidden; now named and counted."""
    pytest.importorskip("pypdf")
    d = read_pdf(os.path.join(DATA, "pdf-cases-stair-treads.pdf"))
    assert d.hatch_layers and set(d.hatch_layers) <= set(d.layers_off)
    n = sum(d.layer_counts()[x] for x in d.hatch_layers)
    assert n == 12


# ------------------------------------------------------------------- the forms (core part)
@core
def test_a_pdf_with_a_blank_first_page_opens_on_the_first_page_with_lines():
    """Review U3 (blank-cover-plan.pdf): Place stopped at "no lines" before a page could be chosen."""
    pytest.importorskip("pypdf")
    d = cadref.first_drawing(os.path.join(DATA, "blank-cover-plan.pdf"))
    assert d.page == 2 and d.pages == 2 and len(d.seg) == 2 and "Page 1 has no lines" in d.note
    assert cadref.first_drawing(os.path.join(DATA, "plan.dxf")).note == ""


@core
def test_a_line_of_one_drawing_crossing_another_drawing_or_a_member_is_a_snap_point(tmp_path):
    """Review U4 (cross_snap): two lines in one DXF crossed; in two DXFs, or one with a beam, not."""
    from structstudio.app.snap import SnapEngine, SnapOptions
    from structstudio.app.tools import Plane
    from structstudio.model import FrameSection
    horiz, vert = line(1, 4, 8, 4), line(5, 1, 5, 9)
    d = Document(Model("Snap", "kN m"))
    m = d.model

    def result(inputs):
        items = []
        for i, ents in enumerate(inputs):
            f = tmp_path / f"d{len(m.references)}_{i}.dxf"
            f.write_text(dxf(ents, insunits=6), encoding="ascii")
            name = cadref.add_reference(d, str(f))
            r = m.references[name]
            items.append((r, cadref.drawing_of(r, m)[0]))
        sn = cadref.RefSnapper(items, "m")
        e = SnapEngine(m, Plane("plan", 0), SnapOptions(), lambda t: (t[0] * 100, t[1] * 100),
                       lambda x, y: (x / 100, y / 100, 0))
        e.cad = sn
        e.override = "intersection"
        got = [(h.xyz, h.kind, h.target) for h in e.find(501, 401)]
        for nm in list(m.references):
            cadref.delete_references(d, [nm])
        return got
    one = result([horiz + vert])
    assert one and one[0][0] == pytest.approx((5.0, 4.0, 0.0)) and one[0][1] == "intersection"
    two = result([horiz, vert])
    assert two and two[0][0] == pytest.approx((5.0, 4.0, 0.0)) and " x " in two[0][2]
    m.add_material("C", E=25e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("B", "C", 0.3, 0.2))
    fr = m.add_frame((1, 4, 0), (8, 4, 0), "B")
    mixed = result([vert])
    assert mixed and mixed[0][0] == pytest.approx((5.0, 4.0, 0.0)) and mixed[0][1] == "intersection"
    assert str(getattr(fr, "name", fr)) in mixed[0][2] or "frame" in mixed[0][2]


# ------------------------------------------------------------------- the document
@core
def test_an_analysis_setting_stays_unsaved_through_an_edit_and_its_undo(tmp_path):
    """Review F3 (fine_mesh_dirty): Use fine mesh on, an edit undone: the star was gone."""
    d = Document()
    d.new()
    d.save(str(tmp_path / "mesh.json"))
    d.model.options.use_fine_mesh = True
    d.changed_outside()
    assert d.dirty
    d.edit(lambda m: m.add_point(5, 0, 0, name="P5"))
    d.undo()
    assert d.dirty and d.model.options.use_fine_mesh
    d.save()
    assert not d.dirty


@core
def test_a_file_saved_by_another_window_is_not_overwritten_unasked(tmp_path):
    """Review F4 (two_documents): B saved over A's P11."""
    f = str(tmp_path / "shared.json")
    a = Document()
    a.save(f)
    b = Document()
    b.open(f)
    a.edit(lambda m: m.add_point(1, 1, 0, name="P11"))
    a.save()
    b.edit(lambda m: m.add_point(2, 2, 0, name="P22"))
    with pytest.raises(ModelError) as e:
        b.save()
    assert e.value.code == "FILE_CHANGED"
    assert list(Model.from_json(f).points) == ["P11"]
    b.save(force=True)  # (asked: overwrite)
    assert list(Model.from_json(f).points) == ["P22"]
    a.edit(lambda m: m.add_point(3, 3, 0, name="P33"))
    with pytest.raises(ModelError):
        a.save()
    a.save(str(tmp_path / "other.json"))  # (Save As elsewhere: fine)


@core
def test_save_to_a_folder_that_is_not_there_leaves_the_document_as_it_was(tmp_path):
    """Review F5 (failed_save_as): FileNotFoundError reached the program's last-resort handler."""
    d = _doc()
    n = cadref.add_reference(d, _line_file(tmp_path / "arch.dxf"))
    d.save(str(tmp_path / "m.json"))
    d.edit(lambda m: m.add_point(9, 9, 0, name="QX9"))
    before = (d.path, d.dirty, d.model.references[n].rel_path, d.model.references[n].path)
    with pytest.raises(OSError):
        d.save(str(tmp_path / "absent" / "B.json"))
    assert (d.path, d.dirty, d.model.references[n].rel_path, d.model.references[n].path) == before


@core
def test_the_command_line_reads_files_as_the_window_does_and_fails_when_nothing_is_read(tmp_path, capsys):
    """Review C1 (cli-results.json): Example 01 tables: 0 joints written, exit 0."""
    from structstudio import cli
    src = os.path.join(os.path.dirname(__file__), "..", "verification", "data", "etabs", "tables",
                       "Example 01.ETABS.tables.txt")
    if not os.path.isfile(src):
        pytest.skip("the example tables are not here")
    out = tmp_path / "converted.ssj.json"
    assert cli.main(["import", src, "-o", str(out)]) == 0
    m = Model.from_json(str(out))
    assert (len(m.points), len(m.frames)) == (6, 5)
    bad = tmp_path / "nothing.txt"
    bad.write_text("not a model of anything\n", encoding="utf8")
    assert cli.main(["import", str(bad), "-o", str(tmp_path / "x.json")]) != 0
    assert not (tmp_path / "x.json").exists()
    assert cli.main(["info", str(tmp_path / "missing.json")]) == 2
    assert "FILE_NOT_FOUND" in capsys.readouterr().err


@core
def test_embedded_copies_no_one_holds_are_let_go(tmp_path):
    """Review M1 (retained_data): four embedded copies were still held after their deletion and a
    new model; the undo history keeps a deleted one while it can bring it back."""
    import gc
    d = _doc()
    keys = []
    for i in range(4):
        n = cadref.add_reference(d, _line_file(tmp_path / f"{i}.dxf", (91 + i, 13, 3492 + i, 71)), embed=True)
        keys.append(d.model.references[n].embedded)
    names = list(d.model.references)
    cadref.delete_references(d, names)
    gc.collect()
    assert all(k in model_refs._BLOBS for k in keys)  # (Undo can bring them back)
    d.undo()
    assert all(d.model.attachments[k].data for k in keys)
    d.new()
    gc.collect()
    assert not any(k in model_refs._BLOBS for k in keys)


# ------------------------------------------------------------------- the window
def test_gui_in_subprocess():
    import shutil
    pytest.importorskip("vtk")
    pytest.importorskip("PySide6.QtWidgets")
    if CHILD:
        pytest.skip("the child")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), \
        "\n".join(lines[-60:])


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app, tmp_path):
    from PySide6 import QtCore
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(_doc(), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1500, 950)
    w.show()
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


@gui
def test_a_beam_traced_over_a_circle_has_its_joint_on_the_circle_after_save_and_open(win, app, tmp_path):
    """Review U1 (trace-beam.py): Beam tool, intersection snap at the ray of 3.75 deg on a circle
    of R 100 m; the joint was at (99.572243, 6.526310), 214 mm inside."""
    from structstudio.model import Model
    vp = _plan(win, app)
    name = cadref.add_reference(win.doc, os.path.join(DATA, "circle-snap.dxf"), stories=["Story1"])
    app.processEvents()
    win.reference_zoom(name)
    win.state.set_tool("beam")
    app.processEvents()
    m = win.doc.model
    before = set(m.frames)
    exact = (100 * math.cos(RAY), 100 * math.sin(RAY), 3.5)
    win.state.snap_override = "intersection"
    _click(vp, app, exact)
    _click(vp, app, (73.1, 30.4, 3.5))
    new = sorted(set(m.frames) - before)
    assert len(new) == 1
    fr = m.frames[new[0]]
    pi = m.points[fr.point_i].xyz
    assert math.dist(pi, exact) < 1e-6, pi
    fn = tmp_path / "traced.json"
    win.doc.save(str(fn))
    m2 = Model.from_json(str(fn))
    assert math.dist(m2.points[m2.frames[new[0]].point_i].xyz, exact) < 1e-6


@gui
def test_manage_reads_a_decimal_comma_and_a_page_takes_its_scale(win, app, monkeypatch):
    """Review U2 / R3 through the window (Edit Reference): an angle "12,5" in a German locale;
    page 2 of 1:200 offers its own scale."""
    from PySide6 import QtCore, QtWidgets
    from structstudio.app import ref_ui
    _plan(win, app)
    n = cadref.add_reference(win.doc, os.path.join(DATA, "plan.dxf"), stories=["Story1"])
    was = QtCore.QLocale()
    QtCore.QLocale.setDefault(QtCore.QLocale(QtCore.QLocale.German, QtCore.QLocale.Germany))
    try:
        w0 = _width(win.doc, n)

        def comma(d2):
            d2.pos_keep.setChecked(True)
            d2.keep_angle.setText("12,5")
            return QtWidgets.QDialog.Accepted
        monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", comma)
        assert win.reference_edit(n) == "done"
        assert win.doc.model.references[n].rotation == pytest.approx(12.5) and _width(win.doc, n) != w0
    finally:
        QtCore.QLocale.setDefault(was)
    p = cadref.add_reference(win.doc, os.path.join(DATA, "mixed-scales.pdf"), stories=["Story1"])
    asked = []
    monkeypatch.setattr(ref_ui, "ask_reading", lambda *a: asked.append(a[3]) or a[3]["default"])
    seen = {}

    def page2(d2):
        d2.pos_keep.setChecked(True)
        d2.page.setValue(2)
        app.processEvents()
        seen["plot"] = d2.plot.text()
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", page2)
    win.reference_edit(p)
    app.processEvents()
    r = win.doc.model.references[p]
    assert seen["plot"] == "200" and (r.page, r.scale) == (2, 200.0)
    dlg = ref_ui.ManageReferencesDialog(win)
    dlg.refresh(p)
    assert dlg.size.text() == "7.06 x 7.06 m   (1:200, page 2)"
    dlg.close()
    dlg.deleteLater()


@gui
def test_a_model_from_the_new_model_form_asks_to_be_saved(win, app, monkeypatch):
    from PySide6 import QtWidgets
    from structstudio.app import new_model
    from structstudio.app.templates import new_building
    win.doc.dirty = False
    monkeypatch.setattr(new_model.NewModelWizard, "exec", lambda self: True)
    monkeypatch.setattr(new_model.NewModelWizard, "model",
                        lambda self: new_building(x_spacings=(6, 6), y_spacings=(5,), story_heights=(3,),
                                                  grid_only=False))
    win.new_model()
    app.processEvents()
    assert win.doc.dirty and win.doc.path is None and len(win.doc.model.points) > 0
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.Cancel))
    assert not win.maybe_save_changes("Close") and asked


@gui
def test_place_counts_the_lines_read_as_hatch_and_shows_them_on_request(win, app, monkeypatch):
    """Review P5: the stair treads were hidden as a hatch pattern with nothing said."""
    from test_references import _place
    _plan(win, app)
    seen = {}

    def answer(dlg):
        seen["text"], seen["shown"] = dlg.c_hatch.text(), dlg.c_hatch.isVisibleTo(dlg)
        seen["hidden"] = all(x in dlg.layers.off() for x in dlg._hatch)
        seen["orange"] = set(dlg.preview._highlight)
        dlg.c_hatch.setChecked(False)  # show them
        seen["after"] = [x for x in dlg._hatch if x in dlg.layers.off()]
        dlg.align.setChecked(False)
    name, _ = _place(win, app, monkeypatch, os.path.join(DATA, "pdf-cases-stair-treads.pdf"), answer)
    assert seen["shown"] and "12 lines read as hatch" in seen["text"] and seen["hidden"]
    assert seen["orange"] == {"Hatch patterns"} and seen["after"] == []
    assert "Hatch patterns" not in win.doc.model.references[name].layers_off


@gui
def test_place_is_one_undo_step_and_start_align_from_manage_starts_the_tool(win, app, monkeypatch):
    """Review U5: Place with Start Align off took two Undo; Manage > Place with Start Align left Select."""
    from PySide6 import QtWidgets
    from structstudio.app import ref_ui
    from test_references import _place
    _plan(win, app)
    steps = len(win.doc._undo)
    name, _ = _place(win, app, monkeypatch, os.path.join(DATA, "plan.dxf"), lambda d: d.align.setChecked(False))
    assert len(win.doc._undo) == steps + 1
    win.doc.undo()
    assert name not in win.doc.model.references
    # Manage > Place Drawing... with Start Align ticked: the list closes, the Align tool starts
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *a, **k: ([os.path.join(DATA, "plan.dxf")], "")))
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec",
                        lambda dlg: (dlg.pos_pick.setChecked(True), QtWidgets.QDialog.Accepted)[1])

    def manage_exec(dlg):
        dlg._add()
        return dlg.result()
    monkeypatch.setattr(ref_ui.ManageReferencesDialog, "exec", manage_exec)
    win.reference_manage()
    app.processEvents()
    # (by points: point 1 offered on the drawing - the clicks in the model that put it there start)
    assert win.state.tool.name == "ref_put"
    win.state.set_tool("select")


@gui
def test_enter_in_a_field_of_manage_presses_no_button_and_a_hidden_drawing_is_not_zoomed_to(win, app,
                                                                                              monkeypatch):
    from PySide6 import QtCore, QtTest, QtWidgets
    from structstudio.app import ref_ui
    vp = _plan(win, app)
    n = cadref.add_reference(win.doc, os.path.join(DATA, "plan.dxf"), stories=["Story1"])
    opened = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: opened.append(1) or ("", "")))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *a, **k: opened.append(1) or ([], "")))
    dlg = ref_ui.ManageReferencesDialog(win)
    dlg.show()
    app.processEvents()
    dlg.color.setFocus()
    QtTest.QTest.keyClick(dlg.color, QtCore.Qt.Key_Return)
    app.processEvents()
    assert opened == [] and dlg.isVisible()
    dlg.close()
    # hidden: Zoom To says so and leaves the view
    cadref.change_reference(win.doc, n, visible=False)
    told = []
    monkeypatch.setattr(win, "_info", told.append)
    cam = vp.renderer.GetActiveCamera().GetPosition()
    win.reference_zoom(n)
    app.processEvents()
    assert told and "hidden" in told[-1] and vp.renderer.GetActiveCamera().GetPosition() == cam


@gui
def test_the_right_click_finds_a_drawing_whatever_its_snapping(win, app, tmp_path):
    """Review U6: on REF2 with snapping off, the right-click depended on REF1's snapping."""
    vp = _plan(win, app)
    a, b = tmp_path / "a.dxf", tmp_path / "b.dxf"
    a.write_text(dxf(line(0, 0, 10, 0), insunits=6), encoding="ascii")
    b.write_text(dxf(line(0, 2, 10, 2), insunits=6), encoding="ascii")
    n1 = cadref.add_reference(win.doc, str(a), stories=["Story1"])
    n2 = cadref.add_reference(win.doc, str(b), stories=["Story1"])
    cadref.change_reference(win.doc, n2, snap=False)
    app.processEvents()
    win.reference_zoom(n1)
    app.processEvents()
    x, y = vp._display((5.0, 2.0, 3.5))
    assert vp.reference_under(int(x), int(y)) == (n2, "0")
    cadref.change_reference(win.doc, n1, snap=False)
    app.processEvents()
    assert vp.reference_under(int(x), int(y)) == (n2, "0")
    x, y = vp._display((5.0, 0.0, 3.5))
    assert vp.reference_under(int(x), int(y)) == (n1, "0")


@gui
def test_several_files_dropped_are_all_placed_and_the_result_said(win, app, monkeypatch, tmp_path):
    """Review U7: five DXF files dropped, four placed, nothing said of the fifth.  Since 2026-11-29
    several files come in one form (a row each): the ones ticked are placed, in one undo step."""
    from PySide6 import QtCore, QtWidgets
    from structstudio.app import ref_ui
    _plan(win, app)
    files = []
    for k in range(5):
        f = tmp_path / f"Story{k}.dxf"
        f.write_text(dxf(line(0, k, 10, k), insunits=6), encoding="ascii")
        files.append(str(f))
    seen = {}

    def run(dlg):
        t = dlg.rows_table
        seen["rows"] = t.rowCount()
        for r in range(t.rowCount()):  # (a story each: Story1 / Story2 are in the model - the others chosen)
            box = t.cellWidget(r, 3)
            if box.currentData() is None:
                box.setCurrentIndex(1)
        t.item(2, 0).setCheckState(QtCore.Qt.Unchecked)  # (the third one left out)
        dlg.align.setChecked(False)
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", run)
    steps = len(win.doc._undo)
    lead = win.reference_place_files(files)
    m = win.doc.model
    assert seen["rows"] == 5 and lead in m.references and len(m.references) == 4
    assert len(win.doc._undo) == steps + 1
    assert "Story2.dxf" not in {r.source_label() for r in m.references.values()}
    # cancelled: none
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", lambda dlg: QtWidgets.QDialog.Rejected)
    assert win.reference_place_files(files) is None and len(m.references) == 4


@gui
def test_the_place_form_scrolls_on_a_small_screen_with_ok_in_sight(win, app):
    """Review U8: the form needed 718 px of height; a smaller screen hid OK."""
    from structstudio.app import ref_ui
    _plan(win, app)
    dwg = cadref.read_drawing(os.path.join(DATA, "plan.dxf"))
    m = win.doc.model
    dlg = ref_ui.PlaceReferenceDialog(m, os.path.join(DATA, "plan.dxf"), dwg, "plan", "Story1", 0.0, True, win)
    dlg.show()
    dlg.resize(1000, 420)
    app.processEvents()
    assert dlg.height() <= 480
    from PySide6 import QtWidgets
    ok = dlg.buttons.button(QtWidgets.QDialogButtonBox.Ok)
    top_left = ok.mapTo(dlg, ok.rect().topLeft())
    assert ok.isVisible() and 0 <= top_left.y() and top_left.y() + ok.height() <= dlg.height()
    assert dlg._scroll.verticalScrollBar().maximum() > 0
    dlg.reject()


@gui
def test_save_as_to_a_folder_that_is_not_there_is_said_and_asked_again(win, app, monkeypatch, tmp_path):
    """Review F5 through the window; and Save over a file another window saved asks first."""
    from PySide6 import QtWidgets
    B = QtWidgets.QMessageBox
    win.doc.edit(lambda m: m.add_point(9, 9, 0, name="QX9"))
    asked = []
    answers = iter([str(tmp_path / "absent" / "B.json"), str(tmp_path / "B.json")])
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (next(answers), "")))
    monkeypatch.setattr(B, "warning", staticmethod(lambda *a, **k: asked.append(a[2]) or B.Retry))
    assert win.save_model_as() is True
    assert asked and "absent" in asked[0] and win.doc.path == str(tmp_path / "B.json") and not win.doc.dirty
    # the file saved by another window meanwhile: Save asks (here: Cancel) and writes nothing
    other = Document()
    other.open(win.doc.path)
    other.edit(lambda m: m.add_point(7, 7, 0, name="QX7"))
    other.save()
    win.doc.edit(lambda m: m.add_point(8, 8, 0, name="QX8"))
    shown = []
    monkeypatch.setattr(B, "exec", lambda box: shown.append(box.text()) or B.Cancel)
    assert win.save_model() is False and shown and "another window" in shown[0]
    assert "QX7" in Model.from_json(win.doc.path).points and win.doc.dirty
    win.doc.dirty = False
