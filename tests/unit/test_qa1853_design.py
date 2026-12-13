"""Codex QA report Recheck-1853 (12 Dec 2026), detailing and slab checks: DS01 - DS08, E12-01.

DS01  hooked development: psi_c was cut at 40 MPa (0.981 -> 1.0, a jump) where ACI 318M-19 Table
      25.4.3.2 has 42 MPa (no jump): f'c = 40 MPa gave 491.9 or 482.5 mm by the model's units.
DS02  a bar of 25.5 mm: the hook's bend 153 or 204 mm by the model's units.
DS03  a column 600 -> 400: the bars below went straight up, 50 mm outside the column above.
DS04  the wider tie spacing (120) reached into the top end's closer zone (100).
DS05  the faces' check read a clear gap of 40 mm where the bars as placed have 37.1 mm.
DS06  "ties at the ends @75 > 75 mm" for a limit of 74.75 mm.
DS07  the set back of a column's faces was named by the other local axis.
DS08  fpc = 0.900 MPa was "prestressed" or not by the model's units.
E12-01  two PT slabs alike but for fpc: the answer followed which name came first."""
import math
from pathlib import Path

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.app.rebar_3d import hooks_of, model_bars
from structstudio.model import FrameSection
from structstudio.model.column_rebar import ColumnRebar, column_problems, face_setbacks, offset_notes
from structstudio.model.project_settings import detailing_rows, hooked_development, standard_hook, tie_hook
from structstudio.model.properties import RebarSize

UNITS = ["kN m", "N mm", "kip in", "kgf cm"]
DATA = Path(__file__).resolve().parents[1] / "data" / "fix60" / "engine"


def stack(width=0.4, depth=None, flip=False, upper=True, lt=0.53, above=(0.4, 0.4)):
    m = Model("QA-stack")
    m.add_material("C28", E=25e6, fc=28000.0)
    m.add_material("SD40", E=200e6, type="Rebar", fy=400000.0, fu=560000.0)
    m.add_material("SR24", E=200e6, type="Rebar", fy=240000.0, fu=385000.0)
    for name, db in (("DB20", 0.020), ("DB16", 0.016), ("RB10", 0.010)):
        m.rebar_sizes[name] = RebarSize(name, db, math.pi * db ** 2 / 4)
    m.add_frame_section(FrameSection.rectangular("base", "C28", depth or width, width))
    m.add_frame_section(FrameSection.rectangular("above", "C28", *above))
    for i in range(3):
        m.add_point(0.0, 0.0, 3.0 * i, name=f"P{i}")
    for i, (name, sec) in enumerate((("C0", "base"), ("U0", "above"))):
        a, b = f"P{i}", f"P{i + 1}"
        m.add_frame(b if flip else a, a if flip else b, sec, name=name, type="Column", cardinal_point=10)
        if i == 0 or upper:
            m.frames[name].rebar = ColumnRebar(
                long_material="SD40", tie_material="SR24", bar_size="DB20", bars_2=3, bars_3=3, cover=0.04,
                cover_own=True, tie_size="RB10", tie_spacing=0.12, tie_spacing_end=0.10,
                end_length=max(width, 0.55), end_length_top=max(width, lt))
    m.design.concrete_frame.seismic = True
    return m


# ------------------------------------------------------------------ DS01 / DS02
def ldh_by_hand(fc, db_mm=20.0, fy=400.0):
    psi_c = fc / 105 + 0.6 if fc < 42 else 1.0  # (ACI 318M-19 Table 25.4.3.2)
    return max(fy * 1.0 * 1.6 * 1.25 * psi_c / (23 * min(math.sqrt(fc), 8.3)) * db_mm ** 1.5, 8 * db_mm, 150.0)


@pytest.mark.parametrize("fc", [28.0, 39.999, 40.0, 40.001, 41.999, 42.0, 42.001, 50.0])
def test_ds01_hooked_development_by_table_25_4_3_2_in_any_units(fc):
    assert hooked_development(0.020, 400.0, fc) * 1000 == pytest.approx(ldh_by_hand(fc), rel=1e-12)
    got = []
    for units in UNITS:
        m = stack(upper=False)
        m.materials["C28"].fc = fc * 1000.0
        m = m.convert_units(units)
        m = Model.from_json(m.to_json())
        got.append(next(r for r in detailing_rows(m, "C28", "SD40") if r["size"] == "DB20")["ldh"] * 1000)
    assert got == pytest.approx([ldh_by_hand(fc)] * len(UNITS), rel=1e-9)  # (it was 491.9 / 482.5 at 40 MPa)


def test_ds01_the_factor_has_no_jump():
    assert hooked_development(0.020, 400.0, 40.0) * 1000 == pytest.approx(482.530838673, rel=1e-9)
    a, b = hooked_development(0.020, 400.0, 42.0 - 1e-9), hooked_development(0.020, 400.0, 42.0 + 1e-9)
    assert a == pytest.approx(b, rel=1e-8)
    assert hooked_development(0.020, 400.0, 50.0) < hooked_development(0.020, 400.0, 42.0)  # (sqrt(f'c) only)


@pytest.mark.parametrize("db_mm,times", [(25.499, 6), (25.5, 6), (25.501, 8), (36.5, 8), (36.501, 10)])
def test_ds02_the_hooks_bend_is_the_same_in_any_units(db_mm, times):
    for units in UNITS:
        m = stack(upper=False)
        db = db_mm / 1000.0
        m.rebar_sizes["own"] = RebarSize("own", db, math.pi * db ** 2 / 4)
        m.frames["C0"].rebar.bar_size = "own"
        m = Model.from_json(m.convert_units(units).to_json())
        row = next(r for r in detailing_rows(m, "C28", "SD40") if r["size"] == "own")
        assert row["hook_bend"] * 1000 == pytest.approx(times * db_mm, rel=1e-9), units
        assert hooks_of(m, "own", row["db"])["bend"] * 1000 == pytest.approx(times * db_mm, rel=1e-9), units
    assert standard_hook(0.0255 * (1 + 1e-13))["bend"] == pytest.approx(6 * 0.0255)
    assert tie_hook(0.0165 * (1 + 1e-13))["bend"] == pytest.approx(4 * 0.0165)
    assert tie_hook(0.0166)["bend"] == pytest.approx(6 * 0.0166)


# ------------------------------------------------------------------ DS07 / DS06
@pytest.mark.parametrize("depth,width,want,axis", [(0.6, 0.4, (0.1, 0.0), "local 2"), (0.4, 0.6, (0.0, 0.1), "local 3"),
                                                   (0.6, 0.6, (0.1, 0.1), "both sides")])
def test_ds07_the_set_back_is_named_by_its_own_axis(depth, width, want, axis):
    for units in UNITS:
        m = stack(width=width, depth=depth).convert_units(units)
        assert face_setbacks(m, "base", "above") == pytest.approx(want, abs=1e-9)  # (m: depth along local 2)
        notes = offset_notes(m, "C0", "U0", "base", "above", 1000.0 * m.units.factor("length"), "mm")
        assert len(notes) == 1 and f"({axis}," in notes[0] and "set back 100 mm" in notes[0], notes


@pytest.mark.parametrize("side,said", [(296, "@75 > 74 mm"), (299, "@75 > 74.8 mm"), (299.6, "@75 > 74.9 mm"), (300, None)])
def test_ds06_a_value_and_its_limit_never_read_the_same(side, said):
    for units in UNITS:
        m = stack(width=side / 1000.0, upper=False)
        m.frames["C0"].rebar.tie_spacing_end = 0.075
        m = m.convert_units(units)
        msgs = [t for _s, code, t, _f in column_problems(m) if code == "REBAR_SEISMIC_SPACING" and "at the ends" in t]
        assert (msgs == []) if said is None else (len(msgs) == 1 and said in msgs[0]), (units, msgs)


# ------------------------------------------------------------------ DS05
@pytest.mark.parametrize("side,warn", [(299, True), (300, True), (306, True), (308.5, True), (309, False), (320, False)])
def test_ds05_the_clear_gap_is_of_the_bars_as_placed(side, warn):
    from itertools import combinations
    for units in UNITS:
        m = stack(width=side / 1000.0, upper=False)
        r = m.frames["C0"].rebar
        r.bars_2 = r.bars_3 = 4
        m = m.convert_units(units)
        L = m.units.factor("length")
        bars = [(p[0, :2] * L * 1000, db * 500) for p, db, owner, _ in model_bars(m).long if owner == "C0"]
        assert len(bars) == 12
        gap = min(math.dist(a, b) - ra - rb for (a, ra), (b, rb) in combinations(bars, 2))
        msgs = [t for _s, code, t, _f in column_problems(m) if code == "REBAR_BARS_DONT_FIT"]
        assert (gap < 40 - 1e-6) == warn == bool(msgs), (units, gap, msgs)
        if side == 300:  # (the faces alone read 40 mm: fits; the corner bar in the tie's bend is nearer)
            assert gap == pytest.approx(37.146176, abs=1e-5) and "37.1 mm < 40 mm" in msgs[0] and "corner" in msgs[0]


# ------------------------------------------------------------------ DS04
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("lt", [0.53, 0.531, 0.6, 0.45, 0.777])
def test_ds04_no_space_wider_than_the_ends_spacing_in_the_ends(flip, lt):
    for units in ("kN m", "N mm", "kip in"):
        m = stack(flip=flip, upper=False, lt=lt).convert_units(units)
        L = m.units.factor("length")
        z = sorted({round(float(p[:, 2].min() * L * 1000), 6) for p, _db, owner, _ in model_bars(m).tie if owner == "C0"})
        lo_bot, lo_top = 550.0, 3000.0 - max(400.0, lt * 1000)  # (the closer zones: 0 - 550 and from lo_top up)
        gaps = [(a, b) for a, b in zip(z, z[1:])]
        assert max(b - a for a, b in gaps) <= 120 + 1e-6 and z[0] == pytest.approx(50.0) and z[-1] == pytest.approx(2950.0)
        top = [b - a for a, b in gaps if b > lo_top + 1e-6]
        bot = [b - a for a, b in gaps if a < lo_bot - 1e-6]
        assert top and max(top) <= 100 + 1e-6, (units, lt, [g for g in gaps if g[1] > lo_top])  # (it was 120)
        assert bot and max(bot) <= 100 + 1e-6
        assert any(abs((b - a) - 120) < 1e-6 for a, b in gaps)  # (the middle keeps its own spacing)


# ------------------------------------------------------------------ DS03
def cut(m, owner, z):
    """(x, y in mm, db in mm) of the bars of ``owner`` where they pass the level ``z`` (m)."""
    L = m.units.factor("length")
    out = []
    for p, db, who, _size in model_bars(m).long:
        if who != owner:
            continue
        q = p * L
        for a, b in zip(q, q[1:]):
            if min(a[2], b[2]) <= z < max(a[2], b[2]):
                xy = a[:2] + (b[:2] - a[:2]) * (z - a[2]) / (b[2] - a[2])
                out.append((float(xy[0] * 1e3), float(xy[1] * 1e3), float(db * L * 1e3)))
    return out


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
def test_ds03_a_face_set_back_75_mm_or_more_bars_stop_and_dowels_go_on(flip, units):
    m = stack(width=0.6, flip=flip).convert_units(units)
    L = m.units.factor("length")
    low = [p * L for p, _db, who, _ in model_bars(m).long if who == "C0"]
    assert len(low) == 8 and cut(m, "C0", 4.0) == []  # (none of the bars below passes into the column above)
    assert max(float(p[:, 2].max()) for p in low) < 3.0 and min(float(p[:, 2].max()) for p in low) > 2.9  # (in the floor)
    assert all(np.linalg.norm(p[-1, :2]) < np.linalg.norm(p[0, :2]) - 1e-6 for p in low)  # (turned inwards)
    # the dowels: on the lines of the 8 bars above, inside its 400 x 400, a lap down and the lap up
    through = cut(m, "U0", 3.3)
    assert len(through) == 8 and max(max(abs(x), abs(y)) + db / 2 for x, y, db in through) <= 200 - 40 - 10 + 1e-6
    ups = [p * L for p, _db, who, _ in model_bars(m).long if who == "U0"]
    dowels = [p for p in ups if float(p[:, 2].min()) < 3.0 - 1e-6]
    own = [p for p in ups if float(p[:, 2].min()) >= 3.0 - 1e-6]
    assert len(dowels) == 8 and len(own) == 8
    from structstudio.model.column_rebar import column_splice
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "lap"
    assert any("bars stop, dowels" in t for t in offset_notes(m, "C0", "U0", "base", "above", 1000.0 * L, "mm"))
    for d in dowels:
        assert float(d[:, 2].min()) == pytest.approx(3.0 - sp["length"], abs=1e-6)
        assert float(d[:, 2].max()) == pytest.approx(3.0 + sp["start"] + sp["length"], abs=1e-6)
        assert any(np.allclose(d[0, :2], o[0, :2], atol=1e-6) for o in own)  # (each on a bar above's line)
    # the bars above start where the lap starts, as before
    assert min(float(o[:, 2].min()) for o in own) == pytest.approx(3.0 + sp["start"], abs=1e-6)


def test_ds03_a_face_set_back_less_than_75_mm_bars_bent_over_at_1_in_6():
    m = stack(width=0.5)  # (500 -> 400: 50 mm each side)
    low = [p for p, _db, who, _ in model_bars(m).long if who == "C0"]
    assert len(low) == 8 and all(len(p) == 4 for p in low)
    at4 = cut(m, "C0", 3.5)
    assert len(at4) == 8 and max(max(abs(x), abs(y)) for x, y, _db in at4) == pytest.approx(140.0, abs=1e-6)  # (190 - 50)
    for p in low:
        run = float(np.linalg.norm(p[2, :2] - p[1, :2]))
        assert run > 0 and float(p[2, 2] - p[1, 2]) == pytest.approx(6 * run, rel=1e-9)  # (1 in 6)
        assert float(p[2, 2]) == pytest.approx(3.0) and np.allclose(p[2, :2], p[3, :2])  # (straight from the floor up)
    assert any("1 in 6" in t for t in offset_notes(m, "C0", "U0", "base", "above", 1000.0, "mm"))


def test_ds03_columns_of_one_size_are_drawn_as_before():
    m = stack(width=0.4)
    low = [p for p, _db, who, _ in model_bars(m).long if who == "C0"]
    assert len(low) == 8 and all(len(p) == 2 and np.allclose(p[0, :2], p[1, :2]) for p in low)
    assert len([1 for _p, _db, who, _ in model_bars(m).long if who == "U0"]) == 8  # (no dowels)


# ------------------------------------------------------------------ E12-01 / DS08
def t11(m):
    from structstudio.design.slab_column_drift import check_slab_column_drift
    rep = check_slab_column_drift(analyze(m), model=m)
    return next(q for q in rep.checks if q.point == "T11")


def pt(m, fa, fz):
    for k, f in zip(("A", "Z"), (fa, fz)):
        s = m.shell_sections[k]
        s.material, s.post_tensioned, s.fpc1, s.fpc2 = "weak", True, f * 1000.0, f * 1000.0
    return m


def swapped(m):
    m.shell_sections["A"], m.shell_sections["Z"] = m.shell_sections["Z"], m.shell_sections["A"]
    for k in ("A", "Z"):
        m.shell_sections[k].name = k
    for a in m.areas.values():
        a.section = {"A": "Z", "Z": "A"}.get(a.section, a.section)
    return m


@pytest.mark.skipif(not (DATA / "v-names-AZ.ssj.json").exists(), reason="the model of fix60")
@pytest.mark.parametrize("fa,fz", [(1.0, 3.0), (3.0, 1.0), (1.0, 1.0), (0.5, 3.0)])
def test_e12_01_two_pt_slabs_alike_but_for_fpc_do_not_follow_their_names(fa, fz):
    m = pt(Model.from_json(str(DATA / "v-names-AZ.ssj.json")), fa, fz)
    a = t11(m)
    b = t11(swapped(m))
    assert (a.status, a.prestressed) == (b.status, b.prestressed) and a.vc == pytest.approx(b.vc, rel=1e-12)
    least = min(fa, fz)
    fa_named = m.shell_sections[b.slab].fpc1 / 1000.0
    assert fa_named == pytest.approx(least)  # (the slab named: the one of least prestress)
    if least < 0.9:
        assert not a.prestressed and any("nonprestressed" in t for t in a.notes)
    else:  # (22.6.5.5 with the smallest fpc of each direction)
        from structstudio.design.slab_column_drift import two_way_vc
        assert a.prestressed
        if a.vc_clause == "22.6.5.5":
            assert a.vc == pytest.approx(two_way_vc("ACI 318-19", a.fc, a.d * 1e3, a.bo * 1e3, a.beta, a.alpha_s, 1.0, least)[0],
                                         rel=1e-9)


@pytest.mark.skipif(not (DATA / "v-names-AZ.ssj.json").exists(), reason="the model of fix60")
@pytest.mark.parametrize("fpc,pre", [(0.899, False), (0.9, True), (0.901, True)])
def test_ds08_fpc_at_its_limit_is_the_same_in_any_units(fpc, pre):
    got = []
    for units in ("kN m", "kip ft", "N mm", "kgf cm"):
        m = pt(Model.from_json(str(DATA / "v-names-AZ.ssj.json")), fpc, fpc)
        for a in m.areas.values():
            a.section = "A"
        m.load_cases["EQ"].cd = 3.6
        m = Model.from_json(m.convert_units(units).to_json())
        c = t11(m)
        if fpc == .899:
            assert any("0.899 MPa < 0.9 MPa" in t for t in c.notes), c.notes
        got.append((c.status, bool(c.prestressed), round(c.vc, 6)))
    assert len(set(got)) == 1 and got[0][1] is pre, got
