"""Deck / precast, 20 Dec 2026:
* a reviewer's finding - a catalog with tables of the other way of building only (shored tables,
  an unshored floor) gave the shored value and could show OK; now no table is used: No capacity;
* the owner's ask - the strands of a precast unit checked against ACI 318-19: cover 20 mm to the
  bottom, the sides and (taken so) the cores (Table 20.5.1.3.3), spacing 5 db for wires (25.2.5),
  4 db for strands (Table 25.2.4, f'ci < 28 MPa), (4/3) dagg + db when the aggregate is given."""
from __future__ import annotations

import copy
import json
import math
import os

import pytest
from PySide6 import QtWidgets

from structstudio.app.templates import new_building
from structstudio.design import deck_check as DC
from structstudio.design import precast as PC
from structstudio.model import deck as D

G = 9.80665
SHORED_ONLY = {
    "format": D.CATALOG_FORMAT, "version": 1, "country": "Testland", "company": "Shored Only Co",
    "title": "Synthetic plank, shored tables only",
    "units": {"length": "mm", "span": "m", "load": "kgf/m2", "weight": "kgf/m2"},
    "products": [{"name": "P50", "kind": "solid_plank", "geometry": {"h": 50, "width": 350}, "self_weight": 120,
                  "load_tables": [{"variant": "5 wires", "topping": 50, "shoring": "shored", "spans": [3.0, 4.0],
                                   "loads": [900, 300]}]}]}
UNLABELLED = copy.deepcopy(SHORED_ONLY)
UNLABELLED["company"] = "Says Neither Co"
del UNLABELLED["products"][0]["load_tables"][0]["shoring"]


@pytest.fixture
def cats(tmp_path, monkeypatch):
    d = tmp_path / "cats"
    d.mkdir()
    (d / "shored.json").write_text(json.dumps(SHORED_ONLY), encoding="utf-8")
    (d / "neither.json").write_text(json.dumps(UNLABELLED), encoding="utf-8")
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(d))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    return d


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _product(m, company):
    path, cat = next((p, c) for p, c in D.catalogs() if c["company"] == company)
    return D.deck_from_product(cat, cat["products"][0], "5 wires", 50.0, m.units, path)


def _one_span_model():
    return new_building(x_spacings=(3.0,), y_spacings=(5.4,), story_heights=(3.0,), grid_only=False)


def _assign(m, d, name="PK"):
    sec = copy.deepcopy(next(iter(m.shell_sections.values())))
    sec.name, sec.deck = name, d
    D.apply_deck(m, sec)
    m.shell_sections[name] = sec
    for a in m.areas.values():
        a.section = name
    return sec


# ----------------------------------------------------------------- the reviewer's case
def test_unshored_floor_with_shored_tables_only_has_no_capacity(cats):
    """One span, unshored, the catalog's tables shored only: no usable table - not OK."""
    m = _one_span_model()
    d = _product(m, "Shored Only Co")
    d.shored = False
    assert D.tables_for(d) == []
    v, shore, how = D.allowable_load(d, 3.0, 1)
    assert v is None and how == "no table for unshored construction (the catalog's: shored)"
    _assign(m, d)
    m.add_area_load("F1", "Live", 2.0)  # (well under the shored table's 900 kgf/m2)
    cs = DC.deck_checks(m)
    assert cs and {c.status for c in cs} == {"No capacity"}
    assert all(c.allowable is None and c.ratio is None and "no table for unshored" in c.how for c in cs)
    # shored as the catalog: its table (900 kgf/m2 at 3.0 m)
    d.shored = True
    assert D.allowable_load(d, 3.0, 1)[0] == pytest.approx(900 * G / 1000)
    assert {c.status for c in DC.deck_checks(m)} == {"OK"}


def test_tables_that_say_neither_still_apply(cats):
    m = _one_span_model()
    d = _product(m, "Says Neither Co")
    for shored in (False, True):
        d.shored = shored
        assert D.allowable_load(d, 3.0, 1)[0] == pytest.approx(900 * G / 1000)


def test_form_says_no_table_in_red(app, tmp_path, monkeypatch):
    from structstudio.app.deck_dialog import DeckSectionsDialog
    from structstudio.app.document import Document
    d_ = tmp_path / "only"
    d_.mkdir()
    (d_ / "shored.json").write_text(json.dumps(SHORED_ONLY), encoding="utf-8")
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(d_))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    dl = DeckSectionsDialog(Document(_one_span_model()))
    dl.add()
    assert dl.from_cat.isChecked() and dl.product.currentText().startswith("P50")
    dl.shored.setChecked(False)
    assert "No table for unshored construction" in dl.cap_label.text() and dl.cap_table.isHidden()
    assert "200,30,30" in dl.cap_label.styleSheet()
    dl.shored.setChecked(True)
    assert not dl.cap_table.isHidden() and dl.cap_label.styleSheet() == ""
    dl.reject()


# ------------------------------------------------------------------------- the strands
def test_cores_have_webs_of_one_width():
    xc = PC.core_centres(0.6, 5, 0.078)
    w = (0.6 - 5 * 0.078) / 6
    assert xc[0] == pytest.approx(w + 0.039) and xc[-1] == pytest.approx(0.6 - w - 0.039)
    assert all(b - a == pytest.approx(0.078 + w) for a, b in zip(xc, xc[1:]))
    # the section's area and inertia do not depend on where the cores are across it
    s = PC.unit_shape("hollow_core", 0.6, 0.12, 5, 0.078)
    assert len(s.holes) == 5


def test_strand_check_by_hand():
    """HC 600 x 120, 5 cores of 78 mm, wires of 5 mm at 30 mm: webs 35 mm.
    Inner webs: the wire to the next core's centre sqrt((17.5 + 39)^2 + 30^2) = 63.97 mm, less
    39 + 2.5: 22.47 mm >= 20.  Edge webs: 17.5 - 2.5 = 15 mm to the side < 20: NG."""
    r = PC.strand_check("hollow_core", 0.6, 0.12, 5, 0.078, 4, 0.030, 0.005)
    assert r.ok and len(r.positions) == 4
    g = math.hypot(0.0175 + 0.039, 0.030) - 0.039 - 0.0025
    assert any(f"{g * 1000:.1f}" in x for x in r.lines)
    r6 = PC.strand_check("hollow_core", 0.6, 0.12, 5, 0.078, 6, 0.030, 0.005)
    assert not r6.ok and r6.bad == [0, 5] and any("sides 15 mm" in x and x.endswith("NG") for x in r6.lines)
    # more strands than webs: never in a core (owner, 20 Dec 2026; before: under a core's centre) -
    # a second wire in the middle inner webs, the two at 35/3 = 11.7 mm steps: spacing 11.7 < 25 and
    # to the core (centre 30 mm higher) sqrt((39 + 11.67)^2 + 30^2) - 39 - 2.5 = 17.4 mm < 20: NG, said
    r8 = PC.strand_check("hollow_core", 0.6, 0.12, 5, 0.078, 8, 0.030, 0.005)
    assert not r8.ok and not any("cuts into a core" in x for x in r8.lines)
    assert any(x.startswith("spacing 11.7 mm") and ": NG" in x for x in r8.lines)
    assert any("concrete to the cores 17.4 mm" in x for x in r8.lines)
    # bottom cover: c 20 mm, wire 5 mm: 17.5 < 20
    assert not PC.strand_check("solid_plank", 0.35, 0.05, 0, 0, 5, 0.020, 0.005).ok


def test_strand_spacing_rules():
    # plank 350, 7 wires of 4 mm: spacing 50 mm >= 5 x 4 = 20 (25.2.5); the edge ones 25 - 2 = 23 mm
    # from the sides (10 wires: 17.5 - 2 = 15.5 < 20, NG)
    assert PC.strand_check("solid_plank", 0.35, 0.05, 0, 0, 7, 0.025, 0.004).ok
    assert not PC.strand_check("solid_plank", 0.35, 0.05, 0, 0, 10, 0.025, 0.004).ok
    # 7-wire strands of 12.7 mm, 8 in 350 mm: spacing 43.75 mm < 4 x 12.7 = 50.8 (Table 25.2.4)
    r = PC.strand_check("solid_plank", 0.35, 0.08, 0, 0, 8, 0.04, 0.0127, "strand")
    assert not r.ok and any("4 db" in x and ": NG" in x for x in r.lines)
    # with the aggregate given: (4/3) 20 + 4 = 30.7 mm > 20, 50 mm spacing still OK; 40 mm aggregate: 57.3 > 50
    assert PC.strand_check("solid_plank", 0.35, 0.05, 0, 0, 7, 0.025, 0.004, "wire", 0.020).ok
    r = PC.strand_check("solid_plank", 0.35, 0.05, 0, 0, 7, 0.025, 0.004, "wire", 0.040)
    assert not r.ok and any("(4/3) dagg + db" in x for x in r.lines)
    assert any("not checked" in x for x in PC.strand_check("solid_plank", 0.35, 0.05, 0, 0, 5, 0.025, 0.004).lines)


def test_strands_that_do_not_fit_make_the_check_ng():
    m = new_building(x_spacings=(6.0,), y_spacings=(4.8,), story_heights=(3.0,), grid_only=False)
    m.materials[next(iter(m.materials))].fc = 28e3
    d = D.typical_deck("hollow_core", m.units)
    d.h, d.width, d.cores, d.core_d = 0.2, 1.2, 6, 0.15
    d.strands, d.strand_d, d.strand_area, d.strand_fpu, d.strand_cover = 5, 0.0127, 98.7e-6, 1860e3, 0.04
    d.strand_form = "strand"
    _assign(m, d, "HC")
    for a in m.areas:
        m.add_area_load(a, "Live", 1.0)
    assert {c.status for c in DC.deck_checks(m)} == {"OK"}
    d.strands = 9  # (7 webs: two under the cores)
    cs = DC.deck_checks(m)
    assert {c.status for c in cs} == {"NG"} and any(p.startswith("strands: ") for p in cs[0].problems)
    # spacing alone (its line also says the aggregate part): still NG
    d.strands, d.dagg = 5, 0.2
    cs = DC.deck_checks(m)
    assert {c.status for c in cs} == {"NG"} and any("spacing" in p for p in cs[0].problems)


def test_form_shows_the_strands_red_or_green(app, tmp_path, monkeypatch):
    from structstudio.app.deck_dialog import DeckSectionsDialog
    from structstudio.app.document import Document
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    dl = DeckSectionsDialog(Document(_one_span_model()))
    dl.kind.setCurrentIndex(dl.kind.findData("hollow_core"))
    assert dl.strand_info.text().startswith("Strands fit") and "20,130,40" in dl.strand_info.styleSheet()
    assert dl.preview.bad == []
    dl.strands.setValue(6)
    assert dl.strand_info.text().startswith("Strands do not fit") and "200,30,30" in dl.strand_info.styleSheet()
    assert dl.preview.bad == [0, 5]
    dl.form.setCurrentIndex(dl.form.findData("strand"))
    dl.dagg.setValue(20.0)
    d = dl._deck_from_form()
    assert d.strand_form == "strand" and d.dagg == pytest.approx(0.020)
    dl.reject()



@pytest.mark.parametrize("b,h,cores,d,n,c", [
    (0.3, 0.06, 4, 0.036, 6, 0.030),    # the owner's picture (20 Dec 2026): HC 60 x 300, 4 cores, 6 wires
    (0.6, 0.12, 5, 0.078, 8, 0.030), (0.6, 0.12, 5, 0.078, 13, 0.030),
    (1.2, 0.2, 6, 0.15, 1, 0.04), (1.2, 0.2, 6, 0.15, 5, 0.04), (1.2, 0.2, 6, 0.15, 7, 0.04),
    (1.2, 0.2, 6, 0.15, 6, 0.04), (0.6, 0.12, 1, 0.078, 3, 0.030)])
def test_strands_never_in_a_core(b, h, cores, d, n, c):
    """A strand's centre is never within a core's circle, however many strands are typed; they
    stay in the panel; their number is the one typed."""
    pos = PC.strand_positions("hollow_core", b, cores, d, n, c)
    xc = PC.core_centres(b, cores, d)
    assert len(pos) == n
    for x, y in pos:
        assert 0 < x < b
        assert all(abs(x - cx) > d / 2 for cx in xc), (x, xc)


def test_owners_picture_case():
    """HC 60 x 300, 4 cores of 36 mm, 6 wires of 5 mm at 30 mm: webs (300 - 144) / 5 = 31.2 mm; the
    6th wire goes into the middle web with another - none in a core; the check fails (the cores and
    the spacing), it does not pass."""
    pos = PC.strand_positions("hollow_core", 0.3, 4, 0.036, 6, 0.030)
    w = (0.3 - 4 * 0.036) / 5
    xs = [x for x, _ in pos]
    xc = PC.core_centres(0.3, 4, 0.036)
    mid = [x for x in xs if xc[1] < x < xc[2]]
    assert len(mid) == 2 and mid[1] - mid[0] == pytest.approx(w / 3)
    r = PC.strand_check("hollow_core", 0.3, 0.06, 4, 0.036, 6, 0.030, 0.005)
    assert not r.ok and not any("cuts into a core" in x for x in r.lines)
