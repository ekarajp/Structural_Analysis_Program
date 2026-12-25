"""Load combinations, checked as one table (11 Dec 2026).

Every result table of the program (``Results.TABLES``) x every kind of combination
(LinearAdd, Envelope, Absolute, SRSS, Range) x item sets with positive and negative
factors, a response spectrum, a time history and combinations inside combinations -
each against the cases combined by hand here (an own, separate statement of the
rules), and - linear sums of static cases - against ONE static case that carries the
summed loads (superposition: nothing of the combination code in that answer).

A new result table is listed in ``Results.TABLES`` and is then checked here with the
rest; a new result function that takes a case is named in ``COVERED`` / ``EXEMPT`` below
(test_every_result_function_is_accounted_for fails until it is).
"""
import csv
import inspect

import numpy as np
import pytest
from unittest.mock import patch

from structstudio import analyze
from structstudio.model import FIXED, FrameSection, Model, ModelError, ShellSection
from structstudio.model.springs import AreaSpringProperty, LineSpringProperty, PointSpringProperty
from structstudio.results import Results

KINDS = ("LinearAdd", "Envelope", "Absolute", "SRSS", "Range")
# name -> [(case or combination, factor)]; the items in "<kind>_<set>" form are combinations
SETS = {
    "pos": [("DL", 1.2), ("LL", 1.6)],
    "neg": [("DL", 0.9), ("WX", -1.0)],
    "rs": [("DL", 1.0), ("RSX", 1.0)],
    "rsneg": [("LL", 0.5), ("RSX", -0.7)],
    "th": [("DL", 1.0), ("TH", -1.5)],
    "nest": [("LinearAdd_pos", 1.0), ("WX", 0.5)],
    "nestenv": [("Envelope_neg", -1.0), ("LL", 1.0)],
    "nestmix": [("SRSS_rs", 1.0), ("Absolute_pos", -0.5), ("Range_neg", 2.0)],
    # one item: an Envelope of it has max = min in EVERY row and is still shown with both
    # (the columns follow the case, not its numbers - a row-by-row choice loses them)
    "one": [("DL", 1.0)],
}
STATIC_SUMS = {"LinearAdd_pos": "S_pos", "LinearAdd_neg": "S_neg", "LinearAdd_nest": "S_nest"}
TWO_VALUED_CASES = {"RSX", "RSS", "TH"}
CASES = ("DL", "LL", "WX", "S_pos", "S_neg", "S_nest", "RSX", "RSS", "TH")


def building() -> Model:
    """Two stories, one bay each way, slabs (shells) on a rigid diaphragm, one stiff
    corner column (torsion); dead, live and wind patterns with joint, frame and area
    loads; a response spectrum in two directions and a time history.  (24 Dec 2026) Springs on
    a joint, a beam and a floor (the tables Spring forces / Spring totals)."""
    m = Model("combos", "kN m")
    m.add_material("C30", E=27e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("B", "C30", 0.5, 0.3))
    m.add_frame_section(FrameSection.rectangular("C", "C30", 0.4, 0.4))
    m.add_frame_section(FrameSection.rectangular("CW", "C30", 0.9, 0.4))
    m.add_shell_section(ShellSection("S", "C30", thickness=0.15))
    m.set_stories([("L1", 3.0), ("L2", 3.0)])
    m.add_diaphragm("D1")
    xy = ((0, 0), (5, 0), (5, 4), (0, 4))
    lower = [m.add_point(x, y, 0, restraints=FIXED).name for x, y in xy]
    for z, story in ((3.0, "L1"), (6.0, "L2")):
        top = [m.add_point(x, y, z).name for x, y in xy]
        for k, (b, t) in enumerate(zip(lower, top)):
            m.add_frame(b, t, "CW" if k == 0 else "C")
        for k in range(4):
            m.add_frame(top[k], top[(k + 1) % 4], "B")
        m.add_area(top, "S", diaphragm="D1", name=f"F{story}")
        lower = top
    m.point_spring_properties["PS"] = PointSpringProperty("PS", (900.0, 700.0, 4000.0), (50.0, 60.0, 70.0))
    m.line_spring_properties["LS"] = LineSpringProperty("LS", (80.0, 600.0, 90.0), 10.0)
    m.area_spring_properties["AS"] = AreaSpringProperty("AS", (30.0, 40.0, 500.0))
    next(p for p in m.points.values() if p.z == 6).spring_property = "PS"
    next(f for f in m.frames.values() if f.section == "B").spring_property = "LS"
    m.areas["FL1"].spring_property = "AS"
    m.add_load_pattern("DL", "Dead", 1.0)
    m.add_load_pattern("LL", "Live", 0.0)
    m.add_load_pattern("WX", "Wind", 0.0)
    for a in m.areas:
        m.add_area_load(a, "LL", 3.0)
    beams = [f.name for f in m.frames.values() if f.section == "B"]
    m.add_frame_distributed_load(beams[0], "LL", 8.0)
    m.add_frame_point_load(beams[1], "DL", 20.0, rel=0.3)
    for p in m.points.values():
        if p.z == 6 and p.x == 0:
            m.add_point_load(p.name, "WX", force=(40.0, 15.0, 0.0))
        if p.z == 3 and p.x == 0:
            m.add_point_load(p.name, "WX", force=(25.0, 0.0, 0.0), moment=(0, 0, 10.0))
    for c in ("DL", "LL", "WX"):
        m.add_linear_static_case(c)
    m.add_linear_static_case("S_pos", {"DL": 1.2, "LL": 1.6})
    m.add_linear_static_case("S_neg", {"DL": 0.9, "WX": -1.0})
    m.add_linear_static_case("S_nest", {"DL": 1.2, "LL": 1.6, "WX": 0.5})
    m.add_modal_case("Modal", max_modes=6)
    m.add_spectrum_function("SF", [0, 0.2, 1, 3], [0.4, 1.0, 0.5, 0.1])
    m.add_response_spectrum_case("RSX", "Modal", [("U1", "SF", 9.81), ("U2", "SF", 2.9)])
    m.add_response_spectrum_case("RSS", "Modal", [("U1", "SF", 9.81)], modal_combination="SRSS")
    t = 0.01 * np.arange(41)
    m.add_time_history_function("Sine", t, np.sin(2 * np.pi * t / 0.2), kind="multiplier")
    m.add_time_history_case("TH", [("Load", "WX", "Sine", 1.0)], method="DirectIntegration", nonlinear=False,
                            dt=0.01, n_steps=40, damping="None", damping_ratio=0.0,
                            geometric_nonlinearity="None", monitor_points=list(m.points))
    # the combinations: the sets that others hold first
    order = ["pos", "neg", "rs", "rsneg", "th", "nest", "nestenv", "nestmix", "one"]
    for s in order:
        for kind in KINDS:
            m.add_combination(f"{kind}_{s}", SETS[s], type=kind)
    return m


@pytest.fixture(scope="module")
def built():
    m = building()
    return m, analyze(m)


COMBOS = [f"{kind}_{s}" for s in SETS for kind in KINDS]


# ------------------------------------------------------------------ the rules, by hand
def by_hand(kind: str, parts):
    """(max, min) of a combination of ``parts`` = [(factor, max, min)] - the rules as
    the manual states them, written apart from the program's own."""
    hi, lo = [], []
    for f, mx, mn in parts:
        a, b = f * np.asarray(mx, float), f * np.asarray(mn, float)
        hi.append(np.maximum(a, b))  # (a negative factor turns the extremes over)
        lo.append(np.minimum(a, b))
    hi, lo = np.array(hi), np.array(lo)
    if kind == "LinearAdd":
        return hi.sum(axis=0), lo.sum(axis=0)
    if kind == "Envelope":
        return hi.max(axis=0), lo.min(axis=0)
    peak = np.maximum(np.abs(hi), np.abs(lo))
    if kind == "Absolute":
        return peak.sum(axis=0), -peak.sum(axis=0)
    if kind == "SRSS":
        return np.sqrt((peak ** 2).sum(axis=0)), -np.sqrt((peak ** 2).sum(axis=0))
    assert kind == "Range"
    return np.clip(hi, 0.0, None).sum(axis=0), np.clip(lo, None, 0.0).sum(axis=0)


def expect_two(name: str) -> bool:
    """A maximum and a minimum - by what the case is (stated here from the definitions)."""
    if name in TWO_VALUED_CASES:
        return True
    if "_" in name and name.split("_", 1)[0] in KINDS:
        kind, s = name.split("_", 1)
        return kind != "LinearAdd" or any(expect_two(n) for n, _f in SETS[s])
    return False


def uses(name: str, case: str) -> bool:
    if name == case:
        return True
    if "_" in name and name.split("_", 1)[0] in KINDS:
        return any(uses(n, case) for n, _f in SETS[name.split("_", 1)[1]])
    return False


# ------------------------------------------------------------------ a table as arrays
def rows_of(res, kind, name, frame=None):
    t = res.table(kind, name, frame=frame)
    return t if isinstance(t, list) else [t.row(r) for r in range(len(t))]


def as_arrays(res, kind, name, frame=None):
    """(keys, max (rows x values), min) of a table of ``Results.TABLES`` for a case."""
    spec = Results.TABLES[kind]
    rows = rows_of(res, kind, name, frame)
    vals = spec["values"]
    if spec.get("steps"):
        by = {r["Step"]: r for r in rows}
        hi = by.get("Max", by.get("Value"))
        lo = by.get("Min", by.get("Value"))
        return [("base",)], np.array([[hi[v] for v in vals]]), np.array([[lo[v] for v in vals]])
    keys = [tuple(r.get(k) for k in spec["keys"]) for r in rows]
    mx = np.array([[r[v] for v in vals] for r in rows], float).reshape(len(rows), len(vals))
    mn = np.array([[r.get(v + "Min", r[v]) for v in vals] for r in rows], float).reshape(len(rows), len(vals))
    return keys, mx, mn


def reference(res, kind, name, frame=None, memo=None):
    """The table of ``name`` from the tables of the CASES only, combined by hand."""
    memo = {} if memo is None else memo
    if name not in memo:
        if "_" in name and name.split("_", 1)[0] in KINDS:
            ckind, s = name.split("_", 1)
            parts, keys = [], None
            for item, f in SETS[s]:
                keys, mx, mn = reference(res, kind, item, frame, memo)
                parts.append((f, mx, mn))
            memo[name] = (keys,) + by_hand(ckind, parts)
        else:
            memo[name] = as_arrays(res, kind, name, frame)
    return memo[name]


def close(a, b, rel=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = max(float(np.max(np.abs(b))) if b.size else 0.0, 1e-30)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= rel * scale + 1e-12 * scale))


LINEAR_TABLES = [k for k, spec in Results.TABLES.items() if spec["values"]]
# a time history keeps no story shears: said, never a wrong table.  (Shell forces were here too
# until 2026-12-13: a history now keeps the shells' extremes of every step - R02 - and they are
# combined, and checked by hand below, like every other table.)
NOT_FROM_HISTORY = ("Story shears",)


def frames_of(m):
    return list(m.frames)


def table_cases(m, kind):
    """(table, frame) pairs: Frame forces once per frame."""
    if Results.TABLES[kind].get("needs") == "frame":
        return [(kind, f) for f in frames_of(m)]
    return [(kind, None)]


# ------------------------------------------------------------------ 1. the matrix
@pytest.mark.parametrize("kind", LINEAR_TABLES)
def test_every_table_of_every_combination_is_the_cases_combined_by_hand(built, kind):
    m, res = built
    checked = 0
    for table, frame in table_cases(m, kind):
        memo = {}
        for name in COMBOS:
            if kind in NOT_FROM_HISTORY and uses(name, "TH"):
                with pytest.raises(ModelError) as exc:  # (said: not formed from a time history)
                    res.table(kind, name)
                assert exc.value.code == "NOT_AVAILABLE"
                continue
            keys, mx, mn = as_arrays(res, table, name, frame)
            rkeys, rmx, rmn = reference(res, table, name, frame, memo)
            assert keys == rkeys, (table, frame, name)
            assert close(mx, rmx), (table, frame, name, "max", float(np.max(np.abs(mx - rmx))))
            assert close(mn, rmn), (table, frame, name, "min", float(np.max(np.abs(mn - rmn))))
            assert np.all(mn <= mx + 1e-9 * max(float(np.max(np.abs(mx))), 1e-30)), (table, frame, name)
            checked += 1
    assert checked >= len(COMBOS) - 5 * 4  # (every combination of the table but those with the time history)


@pytest.mark.parametrize("combo,case", sorted(STATIC_SUMS.items()))
def test_a_linear_sum_of_static_cases_is_the_case_with_the_summed_loads(built, combo, case):
    """Superposition: 1.2 D + 1.6 L as a combination = one static case with those loads -
    every table, the story drifts too (a negative factor and a combination inside one)."""
    m, res = built
    for kind, spec in Results.TABLES.items():
        if spec.get("modal"):
            continue
        for table, frame in table_cases(m, kind):
            a, b = rows_of(res, table, combo, frame), rows_of(res, table, case, frame)
            assert len(a) == len(b) and len(a) > 0, (table, frame)
            cols = spec["values"] + spec.get("magnitude", ())
            A = np.array([[r[c] for c in cols] for r in a], float)
            B = np.array([[r[c] for c in cols] for r in b], float)
            assert close(A, B, rel=1e-7), (table, frame, float(np.max(np.abs(A - B))))
            assert [list(r) for r in a] == [list(r) for r in b]  # the same columns: no ...Min
            for ra, rb in zip(a, b):
                for k in spec["keys"]:
                    if k not in ("Case",):
                        assert ra.get(k) == rb.get(k)


# ------------------------------------------------------------------ 2. the form of the tables
@pytest.mark.parametrize("kind", [k for k, s in Results.TABLES.items() if not s.get("modal")])
def test_the_columns_of_a_table_are_those_of_its_case(built, kind):
    """Min columns (or the Max / Min rows) for a two-valued case and only for it - by what
    the case is, the same in every row and in every table."""
    m, res = built
    spec = Results.TABLES[kind]
    for name in list(CASES) + COMBOS:
        two = expect_two(name)
        assert res.two_valued(name) is two, name
        for table, frame in table_cases(m, kind)[:3]:
            if kind in NOT_FROM_HISTORY and uses(name, "TH"):
                continue
            rows = rows_of(res, table, name, frame)
            assert rows, (table, name)
            assert all(list(r) == list(rows[0]) for r in rows), (table, name)  # every row the same columns
            if spec.get("steps"):
                assert [r["Step"] for r in rows] == (["Max", "Min"] if two else ["Value"]), name
                continue
            for v in spec["values"]:
                assert (v + "Min" in rows[0]) is two, (table, name, v)
            if not spec["values"]:
                assert not any(c.endswith("Min") for c in rows[0])


def test_a_one_valued_case_has_max_equal_min_exactly(built):
    m, res = built
    for name in list(CASES) + COMBOS:
        if expect_two(name):
            continue
        d = res.displacement_envelope(name)
        assert np.array_equal(d.max, d.min)
        assert all(np.array_equal(e.max, e.min) for e in res.reaction_envelope(name).values())
        b = res.base_reaction_envelope(name)
        assert np.array_equal(b.max, b.min)
        _ids, s = res._shell_stack(name)
        assert np.array_equal(s.max, s.min)
        for f in frames_of(m)[:4]:
            assert res.frame_forces(f, name).forces_min is None
            assert res.frame_forces_at(f, name, [0.0, 1.0]).forces_min is None


def test_forces_at_a_place_are_those_of_the_stations(built):
    """frame_forces_at (design checks, verification) and frame_forces (tables, diagrams):
    one answer at the same places, for every combination."""
    m, res = built
    for f in frames_of(m)[::3]:
        x = res.frame_forces(f, "DL").station
        # the stations inside the elements (a joint between two elements has two: a force may step there)
        own = [k for k in range(len(x)) if not any(abs(x[k] - x[j]) < 1e-6 for j in range(len(x)) if j != k)]
        assert len(own) >= 1
        for name in list(CASES) + COMBOS:
            st = res.frame_forces(f, name)
            at = res.frame_forces_at(f, name, st.station[own])
            two = expect_two(name)
            assert (st.forces_min is not None) is two and (at.forces_min is not None) is two
            assert close(at.forces, st.forces[own], rel=1e-7), (f, name)
            if two:
                assert close(at.forces_min, st.forces_min[own], rel=1e-7), (f, name)
        # a place inside the column (its rigid zone, the end offset) reads the face - not zero
        face = res.frame_forces(f, "DL")
        inside = res.frame_forces_at(f, "DL", [0.0, 0.5 * face.station[0]])
        assert close(inside.forces, np.vstack([face.forces[0], face.forces[0]]), rel=1e-9)
        assert float(np.max(np.abs(face.forces[0]))) > 1.0


# ------------------------------------------------------------------ 3. shown and exported
@pytest.mark.parametrize("kind", list(Results.TABLES))
def test_shown_and_exported_tables_carry_every_column(built, kind, tmp_path):
    """What the Results panel shows (display units) and writes (.csv, .xlsx): the columns
    and the numbers of the table, the minimum of a two-valued case included."""
    from structstudio.app.panels import UnitsTable, _all_columns, export_rows, table_in_display_units
    from openpyxl import load_workbook
    m, res = built
    spec = Results.TABLES[kind]
    names = ["Modal"] if spec.get("modal") else ["S_pos", "LinearAdd_nest", "Envelope_neg", "SRSS_rs", "Range_nestmix"]
    frame = frames_of(m)[5] if spec.get("needs") == "frame" else None
    for name in names:
        base = res.table(kind, name, frame=frame)
        if isinstance(base, list):
            shown = table_in_display_units(m, kind, base)
            cols = _all_columns(shown)
            rows = shown
            plain = base
        else:
            t = UnitsTable.of(m, kind, base)
            cols, rows = t.columns(), list(t.iter_rows())
            plain = [base.row(r) for r in range(len(base))]
        assert len(cols) == len(plain[0]) and len(rows) == len(plain)
        for v in spec["values"]:
            has_min = any(c.split(" [")[0] == v + "Min" for c in cols)
            assert has_min is (expect_two(name) and not spec.get("steps")), (kind, name, v)
        for ext in ("csv", "xlsx"):
            path = str(tmp_path / f"{kind}_{name}.{ext}".replace(" ", "_"))
            export_rows(iter(rows), path, cols=cols) if not isinstance(base, list) else export_rows(rows, path)
            if ext == "csv":
                with open(path, encoding="utf-8", newline="") as fh:
                    got = list(csv.reader(fh))
            else:
                got = [list(r) for r in load_workbook(path, read_only=True).active.values]
            assert got[0] == cols and len(got) == len(rows) + 1, (kind, name, ext)
            for k in (0, len(rows) // 2, len(rows) - 1):  # first, middle and last rows, every cell
                for c, cell in zip(cols, got[k + 1]):
                    want = rows[k][c]
                    if isinstance(want, float):
                        assert float(cell) == pytest.approx(want, rel=1e-12, abs=1e-300), (kind, name, ext, c)
                    else:
                        assert str(cell if cell is not None else "") == str(want if want is not None else "")


def test_the_results_panel_shows_the_rows_of_the_results(built):
    """The Results panel, table by table: the rows and columns of ``Results.table`` in the
    display units; a table a case does not have is one row saying why."""
    import os
    from PySide6 import QtWidgets
    from structstudio.app.document import Document
    from structstudio.app.panels import ResultsPanel, table_in_display_units
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m, res = built
    doc = Document(m)
    doc.results = res
    p = ResultsPanel(doc)
    p.show()
    p._on_change("results")
    p.set_frame(frames_of(m)[4])
    for shown in ResultsPanel.TABLES:
        kind = shown.split(" (")[0]
        spec = Results.TABLES[kind]
        for name in (["Modal"] if spec.get("modal") else ["DL", "Envelope_one", "Range_nestmix", "LinearAdd_th"]):
            p.table_box.setCurrentText(shown)
            p.case_box.setCurrentText(name)
            p.refresh()
            app.processEvents()
            mr = p.model_rows
            if kind in NOT_FROM_HISTORY and uses(name, "TH"):
                assert mr.rowCount() == 1 and mr.cols == ["error"] and "not available" in mr.index(0, 0).data()
                continue
            base = res.table(kind, name, frame=p.selected_frame)
            assert mr.rowCount() == len(base) > 0, (kind, name)
            want = table_in_display_units(m, kind, base if isinstance(base, list) else [base.row(0)])
            assert mr.cols == list(want[0]), (kind, name)
            two = expect_two(name) and not spec.get("steps")
            assert all((any(c.split(" [")[0] == v + "Min" for c in mr.cols)) is two for v in spec["values"])
            for c in range(mr.columnCount()):  # every cell of the first row is drawn
                assert mr.index(0, c).data() not in ((None,) if mr.cols[c] == "Note" else (None, ""))
    p.close()


def test_the_results_panel_lists_the_tables_of_the_results_and_every_value_has_its_unit():
    from structstudio.app.panels import _COLUMN_ITEMS, ResultsPanel
    shown = [t.split(" (")[0] for t in ResultsPanel.TABLES]
    assert sorted(shown) == sorted(Results.TABLES)
    no_unit = {"Rx", "Ry", "Rz", "R1", "R2", "R3"}  # (radians)
    for kind, spec in Results.TABLES.items():
        for v in spec["values"]:
            assert v in _COLUMN_ITEMS.get(kind, {}) or v in no_unit, (kind, v)


def test_the_export_of_all_results_has_the_same_rows(built):
    m, res = built
    d = res.to_dict(cases=["DL", "RSX"], combinations=True, shells=True)
    for name in ("LinearAdd_pos", "Envelope_neg", "Absolute_rs"):
        entry = d["combinations"][name]
        assert entry["joint_displacements"] == res.joint_displacements(name)
        assert entry["joint_reactions"] == res.joint_reactions(name)
        assert entry["frame_forces"] == [row for f in m.frames for row in res.frame_forces(f, name).table()]
        assert entry["shell_forces"] == rows_of(res, "Shell forces", name)
        b = res.base_reaction_envelope(name)
        assert entry["base_reaction"] == {"max": [float(v) for v in b.max], "min": [float(v) for v in b.min]}
        assert "not_available" not in entry


# ------------------------------------------------------------------ 4. who uses the results
def test_one_line_summaries_and_pictures_show_the_larger_of_max_and_min(built):
    """An envelope of gravity cases: its maximum deflection is the SMALLER sag - the summary,
    the deformed shape, the reactions and the contours show the larger value."""
    from structstudio.app import scene
    from structstudio.app.object_props import results_summary
    m, res = built
    name = "Envelope_pos"  # max / min of 1.2 D and 1.6 L
    env = res.displacement_envelope(name)
    k = int(np.argmin(env.min[:, 2]))
    assert env.min[k, 2] < 1.1 * env.max[k, 2] < 0  # (both sag; the minimum the larger sag)
    gov = env.governing()
    assert gov[k, 2] == env.min[k, 2] and np.all(np.abs(gov) == np.maximum(np.abs(env.max), np.abs(env.min)))
    rows = dict(results_summary(m, res, name))
    from structstudio.display_units import DisplayUnits
    dq = DisplayUnits.of(m)
    fac, unit = scene.display_length(m)
    assert rows["Largest vertical deflection"].startswith(dq.text(env.min[k, 2] * fac, "displacement") + f" {unit}")
    assert "Base reaction FX / FY / FZ, max" in rows and "Base reaction FX / FY / FZ, min" in rows
    assert "Base reaction FX / FY / FZ" in dict(results_summary(m, res, "LinearAdd_pos"))  # one value: one row
    # (12 Dec: an Envelope is shown joint by joint by the item that moves it most - one
    # event's vector, tests/unit/test_fix60_20261212.py R01 - here the larger sag at k)
    shown = scene._shown_displacements(res, name)
    assert shown[k, 2] == env.min[k, 2] and scene.displacement_is_bound(res, name) is False
    assert scene.displacement_is_bound(res, "LinearAdd_rs") is True  # (a spectrum: an upper bound, named so)
    assert np.array_equal(scene._shown_displacements(res, "LinearAdd_rs"), res.displacement_envelope("LinearAdd_rs").governing())
    # a support whose minimum is the larger reaction: that one is drawn and labelled
    rs = res.joint_reactions("LinearAdd_rsneg")  # 0.5 L - 0.7 RSX
    r = max(rs, key=lambda q: abs(q["FXMin"]))
    assert scene.reaction_shown({"FX": 1.0, "FXMin": -3.0}, "FX") == -3.0
    assert scene.reaction_shown({"FX": 2.0}, "FX") == 2.0
    assert abs(scene.reaction_shown(r, "FX")) == max(abs(r["FX"]), abs(r["FXMin"]))
    # shell contours: the larger of the maximum and the minimum, element node by element node
    ids, senv = res._shell_stack(name)
    vals, _nodes = res.shell_node_values(name, "M11", average=False)
    have = [se.id for se in res.am.shells if se.id in set(ids.tolist())]
    pos = np.searchsorted(ids, np.array(have))
    j = res.SHELL_COMPONENTS.index("M11")
    assert np.array_equal(vals, np.where(np.abs(senv.min[pos, :, j]) > np.abs(senv.max[pos, :, j]),
                                         senv.min[pos, :, j], senv.max[pos, :, j]))
    one, _ = res.shell_node_values("S_pos", "M11", average=False)
    assert np.array_equal(one, res._shell_stack("S_pos")[1].max[pos, :, j])  # (a single case: as it was)


def test_pictures_of_combinations_are_drawn(built):
    """Diagrams, contours, the deformed shape and the reactions of every kind of case: drawn
    (a seismic combination has its shell contour; one with a time history says why not)."""
    from structstudio.app import scene
    m, res = built
    for name in ("S_pos", "LinearAdd_pos", "Envelope_neg", "LinearAdd_rs", "Range_nestmix", "RSX"):
        diagrams, _ = scene.build_diagram_actors(m, res, name, "M3")
        contour, (lo, hi) = scene.build_contour_actors(m, res, name, "M11")
        shape, scale = scene.build_deformed_mesh_actors(m, res, name)
        arrows = scene.build_reaction_actors(m, res, name)
        assert diagrams and contour and shape and arrows and scale > 0, name
        assert max(abs(lo), abs(hi)) > 0.0
    # (2026-12-13, R02: a combination with a time history has its contour too - the shells'
    # extremes of every step are kept; before, "not available")
    contour, (lo, hi) = scene.build_contour_actors(m, res, "LinearAdd_th", "M11")
    assert contour and max(abs(lo), abs(hi)) > 0.0
    assert scene.build_diagram_actors(m, res, "LinearAdd_th", "M3")[0]  # (its frame forces are there)


def test_colours_by_force_use_both_extremes(built):
    from structstudio.app.result_view import frame_values
    m, res = built
    for name in ("Envelope_neg", "LinearAdd_rs", "Range_nestmix", "S_neg"):
        out = frame_values(m, res, name, "M3")
        for f, (x, v) in out.items():
            st = res.frame_forces(f, name)
            lo = st.forces if st.forces_min is None else st.forces_min
            assert np.allclose(v, np.maximum(np.abs(st.forces[:, 5]), np.abs(lo[:, 5])), rtol=1e-12, atol=0)


def test_a_point_of_a_diaphragm_moves_as_the_joint_there(built):
    """The in-plane displacement of a point of a rigid diaphragm is formed in each mode /
    case and then combined: at a joint of the diaphragm it IS that joint's displacement
    (a spectrum with torsion: Ux_max - Rz_max dy of the master is not)."""
    m, res = built
    corner = next(p for p in m.points.values() if p.z == 6 and p.x == 5 and p.y == 4)
    nid = res._node_of_point(corner.name)
    for name in ("DL", "WX", "RSX", "LinearAdd_rs", "Envelope_neg", "SRSS_rs"):
        got = res.point_displacement_at((corner.x, corner.y, corner.z), "D1", "L2", name)
        want = res.displacement_envelope(name).max[nid, :2]
        assert close(got, want, rel=1e-6), (name, got, want)
    # the spectrum has torsion here: the old way (from the master's separate extremes) differs
    d = res.diaphragm_displacement("D1", "L2", "RSX")
    c = res.diaphragm_center("D1", "L2")
    old = np.array([d[0] - d[2] * (corner.y - c[1]), d[1] + d[2] * (corner.x - c[0])])
    assert not close(old, res.displacement_envelope("RSX").max[nid, :2], rel=1e-3)


def test_shell_forces_of_a_spectrum_are_its_modes_combined(built):
    """A response spectrum has shell forces (walls and slabs in the seismic combinations):
    the resultants of each mode, combined - here SRSS of the modes, by hand."""
    m, res = built
    r = res.cases["RSS"]
    asm = res.engine.asm
    shells = sorted(asm.shells, key=lambda se: se.el.id)
    modes = r.modal_displacements[0]  # (the one direction: modes x nodes x 6, signed)
    per_mode = []
    for n in range(modes.shape[0]):
        sr = asm.shell_resultants(modes[n].reshape(-1), shells)
        pos = sr.position([se.el.id for se in shells])
        per_mode.append(np.concatenate([sr.Fn[pos], sr.Mn[pos], sr.Vn[pos]], axis=2))
    hand = np.sqrt(np.sum(np.array(per_mode) ** 2, axis=0)) * res._shell_factor()
    ids, env = res._shell_stack("RSS")
    assert list(ids) == [se.el.id for se in shells] and len(ids) == len(res.am.shells) > 0
    assert close(env.max, hand, rel=1e-12) and np.array_equal(env.min, -env.max)
    assert float(hand.max()) > 1.0  # (kN/m, kN-m/m: real forces)
    # the table and the contour of the case and of a combination with it
    t = res.table("Shell forces", "RSS")
    assert len(t) == 4 * len(shells) and "M11Min" in t.columns()
    k = int(np.argmax(env.max[:, :, 3]))
    e, node = divmod(k, 4)
    row = next(t.row(i) for i in range(len(t)) if t.eid[i] == ids[e] and t.kk[i] == node)
    assert row["M11"] == env.max[e, node, 3] and row["M11Min"] == -env.max[e, node, 3]
    vals, _ = res.shell_node_values("RSS", "M11", average=False)
    assert vals.shape == (len(shells), 4) and float(np.abs(vals).max()) == float(env.max[:, :, 3].max())
    d = res._shell_stack("DL")[1]
    c = res._shell_stack("LinearAdd_rs")[1]  # 1.0 DL + 1.0 RSX
    x = res._shell_stack("RSX")[1]
    assert close(c.max, d.max + x.max) and close(c.min, d.max - x.max)
    # in other units (N, mm): the same forces - N/mm = kN/m, and moment per length N = kN x 1000
    import copy
    r2 = res.in_units(copy.deepcopy(m).convert_units("N mm"))
    e2 = r2._shell_stack("LinearAdd_rs")[1]
    assert close(e2.max[:, :, :3], c.max[:, :, :3]) and close(e2.min[:, :, 3:6], 1000.0 * c.min[:, :, 3:6])


@pytest.mark.parametrize("model_type", ["ShellThick", "ShellThin", "Membrane", "Plate"])
def test_resultants_of_many_displacement_sets_are_those_of_each(model_type):
    """The modes of a spectrum go through the shells together (the element matrices once):
    the same numbers as each set on its own - every shell formulation, a skewed mesh."""
    from structstudio.engine.elements import shell_batch
    m = Model("s", "kN m")
    m.add_material("C30", E=27e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("C", "C30", 0.4, 0.4))
    m.add_shell_section(ShellSection("S", "C30", thickness=0.2, model_type=model_type))
    m.set_stories([("L1", 3.0)])
    xy = ((0, 0), (5, 0.6), (5.5, 4), (0.3, 4.4))  # (not a rectangle)
    top = []
    for x, y in xy:
        b = m.add_point(x, y, 0, restraints=FIXED).name
        t = m.add_point(x, y, 3).name
        m.add_frame(b, t, "C")
        top.append(t)
    m.add_area(top, "S", name="F")
    m.add_load_pattern("DL", "Dead", 1.0)
    m.add_load_pattern("WX", "Wind", 0.0)
    m.add_point_load(top[0], "WX", force=(30.0, 10.0, 0.0), moment=(2.0, 0.0, 5.0))
    m.add_linear_static_case("DL")
    m.add_linear_static_case("WX")
    res = analyze(m)
    asm = res.engine.asm
    shells = sorted(asm.shells, key=lambda se: se.el.id)
    assert len(shells) > 20
    U = np.array([res.cases[c].displacements.reshape(-1) for c in ("DL", "WX")])
    U = np.vstack([U, U[0] - 2.5 * U[1]])
    many = shell_batch.nodal_resultants_many(shells, U)
    assert many.shape == (3, len(shells), 4, 8)
    for k in range(3):
        one = Results._stacked(asm.shell_resultants(U[k], shells), shells)
        assert close(many[k], one, rel=1e-12), (model_type, k)
    assert float(np.abs(many).max()) > 0.1


def test_a_table_a_case_does_not_have_is_said(built):
    """Shell forces of a modal case (it keeps none), of areas without shells: a reason or no
    rows - never a failure of the table, and the export of everything still written.  A time
    history keeps the shells' extremes of every step since 2026-12-13 (R02): its table and
    those of its combinations are there - and "not available" with the reason when the
    history is too large to keep them (the budget) and steps were left out."""
    from structstudio.engine.results import ShellEnvelope
    m, res = built
    with pytest.raises(ModelError) as exc:
        res.table("Shell forces", "Modal")
    assert exc.value.code == "NOT_AVAILABLE" and "keeps" in str(exc.value)
    for name in ("TH", "LinearAdd_th"):
        assert len(res.table("Shell forces", name)) > 0
    assert res.shell_forces("DL", areas=[]) == [] and res.shell_forces("DL", areas=["no such area"]) == []
    d = res.to_dict(shells=True)
    assert d["cases"]["TH"]["shell_forces"] and d["cases"]["DL"]["shell_forces"]
    assert d["combinations"]["Envelope_th"]["shell_forces"] and d["combinations"]["Envelope_th"]["frame_forces"]
    with patch.object(ShellEnvelope, "BUDGET", 0):  # (too large to keep: as before - said, with the rest written)
        old = analyze(m)
    for name in ("TH", "LinearAdd_th"):
        with pytest.raises(ModelError) as exc:
            old.table("Shell forces", name)
        assert exc.value.code == "NOT_AVAILABLE"
    d = old.to_dict(shells=True)
    assert "shell_forces" in d["cases"]["TH"]["not_available"]
    assert "shell_forces" in d["combinations"]["Envelope_th"]["not_available"]
    assert d["combinations"]["Envelope_th"]["frame_forces"]


# ------------------------------------------------------------------ 5. what cannot be combined
def test_a_combination_that_holds_itself_is_said_not_run_into(built):
    import copy
    from structstudio.app.panels import scale_choices
    from structstudio.model.loads import ComboItem, combination_cycles, combination_holds
    m, res = built
    m2 = copy.deepcopy(m)
    m2.load_combinations["LinearAdd_pos"].items.append(ComboItem("LinearAdd_nest", 1.0, True))  # pos > nest > pos
    assert combination_cycles(m2.load_combinations) == [["LinearAdd_pos", "LinearAdd_nest"]]
    errs = [e for e in m2.validate() if e.code == "COMBO_CYCLE"]
    assert len(errs) == 1 and "'LinearAdd_pos' > 'LinearAdd_nest' > 'LinearAdd_pos'" in errs[0].message
    r2 = res.in_units(m2)
    for ask in (lambda: r2.displacement_envelope("LinearAdd_nest"), lambda: r2.joint_reactions("LinearAdd_pos"),
                lambda: r2.frame_forces(frames_of(m)[0], "LinearAdd_nest"), lambda: r2.shell_forces_table("LinearAdd_pos"),
                lambda: r2.base_reaction_envelope("LinearAdd_nest"), lambda: r2.story_shears("LinearAdd_pos"),
                lambda: r2.story_drifts("LinearAdd_nest"), lambda: r2.two_valued("LinearAdd_pos")):
        with pytest.raises(ModelError) as exc:
            ask()
        assert exc.value.code == "COMBO_CYCLE"
    assert r2.joint_displacements("Envelope_neg")  # (the others are still answered)
    # the form does not offer a combination that already holds this one
    names, combos = scale_choices(m, m.load_combinations["LinearAdd_pos"], "items")
    assert "LinearAdd_pos" not in combos and "LinearAdd_nest" not in combos and "Envelope_neg" in combos
    assert combination_holds(m.load_combinations, "Range_nestmix", "LinearAdd_pos") is False
    assert combination_holds(m.load_combinations, "Range_nestmix", "Absolute_pos") is True


def test_the_kind_of_a_combination_is_read_in_one_place():
    from structstudio.model.loads import combo_kind
    for text, kind in (("LinearAdd", "linearadd"), ("Linear Add", "linearadd"), ("ADD", "linearadd"),
                       ("Envelope", "envelope"), ("ENVE", "envelope"), ("Absolute", "absolute"),
                       ("Absolute Add", "absolute"), ("ABS", "absolute"), ("SRSS", "srss"), ("Range", "range"),
                       ("Range Add", "range"), ("", None), ("Sum", None)):
        assert combo_kind(text) == kind, text
    m = Model("k", "kN m")
    m.add_load_pattern("D", "Dead")
    m.add_linear_static_case("D")
    m.add_combination("X", {"D": 1.0}, type="Sum")
    assert [e.code for e in m.validate() if "Combination" in e.message] == ["INVALID_COMBO"]


def test_results_of_a_written_type_follow_its_kind(built):
    """A type as an imported file writes it ("Absolute Add", "Range Add", "Linear Add")
    gives the results of its kind - in the tables and in Show Loads."""
    import copy
    from structstudio.app.load_display import combo_pattern_factors
    from structstudio.app.result_view import stress_ratio_is_bound
    m, res = built
    m2 = copy.deepcopy(m)
    r2 = res.in_units(m2)
    for written, own in (("Absolute Add", "Absolute"), ("Range Add", "Range"), ("Linear Add", "LinearAdd"),
                         ("ENVE", "Envelope")):
        m2.load_combinations[f"{own}_neg"].type = written
        a, b = r2.displacement_envelope(f"{own}_neg"), res.displacement_envelope(f"{own}_neg")
        assert np.array_equal(a.max, b.max) and np.array_equal(a.min, b.min)
        assert r2.two_valued(f"{own}_neg") is (own != "LinearAdd")
    assert combo_pattern_factors(m2, "LinearAdd_neg") == {"DL": 0.9, "WX": -1.0}
    assert stress_ratio_is_bound(m2, r2, "LinearAdd_neg") is False
    assert stress_ratio_is_bound(m2, r2, "Absolute_neg") is True


def test_an_imported_text_model_keeps_the_kind_of_its_combinations(tmp_path):
    """ETABS text (.e2k): the type as written there ("Absolute Add", "Range Add") becomes the
    program's own name of that kind - its results are formed (they were refused as unknown)."""
    from pathlib import Path
    from structstudio.io.e2k import read_e2k
    src = (Path(__file__).parents[1] / "verification" / "data" / "Example01.e2k").read_text(encoding="latin-1")
    assert 'COMBO "COMB2"  TYPE "Linear Add"' in src
    types = {"Absolute Add": "Absolute", "Range Add": "Range", "Envelope": "Envelope", "SRSS": "SRSS",
             "Linear Add": "LinearAdd"}
    for written, own in types.items():
        path = tmp_path / f"{own}.e2k"
        path.write_text(src.replace('COMBO "COMB2"  TYPE "Linear Add"', f'COMBO "COMB2"  TYPE "{written}"'),
                        encoding="latin-1")
        m = read_e2k(str(path))
        assert m.load_combinations["COMB2"].type == own and m.load_combinations["COMB1"].type == "LinearAdd"
        assert not [e for e in m.validate() if e.code in ("INVALID_COMBO", "COMBO_CYCLE")]
    res = analyze(m)
    assert res.joint_displacements("COMB2") and res.two_valued("COMB2") is False


@pytest.mark.parametrize("name", CASES + tuple(COMBOS))
def test_the_trace_of_a_picture_s_value_is_of_that_value(built, name):
    """displacement_trace (2026-12-12): for every case and every kind of combination, the
    value it traces is the one the picture shows at that joint (shown_displacements), with the
    same "bound"; an Envelope is traced to the one item that gives the joint that value -
    that item's own value times its factor, worked out here from the item alone."""
    m, res = built
    shown, bound = res.shown_displacements(name)
    size = np.linalg.norm(np.asarray(shown, float)[:, :3], axis=1)
    t = res.displacement_trace(name)
    nid = t["node"]
    assert nid == int(np.argmax(size)) and t["value"] == pytest.approx(float(size[nid]), rel=1e-12)
    assert np.allclose(t["components"], np.asarray(shown, float)[nid, :3], rtol=0, atol=1e-15) and t["bound"] is bool(bound)
    p = next(iter(m.points))
    at = res.displacement_trace(name, point=p)
    assert at["point"] == p and at["value"] == pytest.approx(float(size[res.am.point_to_node[p]]), rel=1e-12)
    combo = m.load_combinations.get(name)
    if combo is not None and name.startswith("Envelope_"):
        items = dict(SETS[name.split("_", 1)[1]])
        assert t["chain"][0] == name and len(t["chain"]) >= 2 and t["chain"][1] in items
        item = t["chain"][1]
        own, _b = res.shown_displacements(item)
        assert t["value"] == pytest.approx(abs(items[item]) * float(np.linalg.norm(np.asarray(own, float)[nid, :3])),
                                           rel=1e-12)
        others = [abs(f) * float(np.linalg.norm(np.asarray(res.shown_displacements(i)[0], float)[nid, :3]))
                  for i, f in items.items()]
        assert t["value"] == pytest.approx(max(others), rel=1e-12)  # (no item moves the joint more)
    else:
        assert t["chain"] == [name]


@pytest.mark.parametrize("name", CASES + tuple(COMBOS))
def test_the_trace_of_a_diagram_or_contour_is_of_the_value_drawn(built, name):
    """frame_trace / shell_trace (2026-12-13): for every case and every kind of combination
    the value traced is the largest of what is drawn - the frame forces of the frames
    (frame_forces, both extremes) and the contour's own values (shell_node_values) - with its
    sign; an Envelope is traced to the item that gives the place that value, worked out here
    from the items alone."""
    m, res = built
    best = 0.0
    for f in frames_of(m):
        ff = res.frame_forces(f, name)
        cols = [ff.forces[:, 5]] + ([ff.forces_min[:, 5]] if ff.forces_min is not None else [])
        best = max(best, max(float(np.max(np.abs(c))) for c in cols))
    t = res.frame_trace(name, "M3")
    assert abs(t["value"]) == pytest.approx(best, rel=1e-12) and t["frame"] in m.frames
    ff = res.frame_forces(t["frame"], name)
    k = int(np.argmin(np.abs(ff.station - t["station"])))
    here = [ff.forces[k, 5]] + ([ff.forces_min[k, 5]] if ff.forces_min is not None else [])
    assert any(v == pytest.approx(t["value"], rel=1e-12, abs=1e-12) for v in here)  # (with its sign, at its place)
    assert t["two"] is bool(res.two_valued(name))
    combo = m.load_combinations.get(name)
    envelope = combo is not None and name.startswith("Envelope_")
    if envelope:
        items = dict(SETS[name.split("_", 1)[1]])
        assert t["chain"][0] == name and t["chain"][1] in items

        def at(item):
            f2 = res.frame_forces(t["frame"], item)
            c = [f2.forces[k, 5]] + ([f2.forces_min[k, 5]] if f2.forces_min is not None else [])
            return max(abs(float(v)) for v in c) * abs(items[item])
        assert abs(t["value"]) == pytest.approx(max(at(i) for i in items), rel=1e-9)  # (no item gives more)
        assert at(t["chain"][1]) == pytest.approx(abs(t["value"]), rel=1e-9)
    else:
        assert t["chain"] == [name]
    if name == "Modal":
        return
    vals, _nodes = res.shell_node_values(name, "M11")
    s = res.shell_trace(name, "M11")
    assert abs(s["value"]) == pytest.approx(float(np.max(np.abs(vals))), rel=1e-12) and s["area"] in m.areas
    assert s["value"] in vals  # (the contour's own value there, with its sign)
    if envelope:
        assert s["chain"][0] == name and s["chain"][1] in items
    else:
        assert s["chain"] == [name]


# ------------------------------------------------------------------ 6. nothing left out
# the result functions that take a case: where each is checked above (or why it is not a
# combination result).  A new one must be named here.
COVERED = {
    "table", "two_valued", "joint_displacements", "joint_reactions", "base_reaction_rows", "story_shears",
    "story_drifts", "shell_forces", "shell_forces_table", "frame_forces", "frame_forces_at",
    "displacement_envelope", "reaction_envelope", "base_reaction_envelope", "shell_node_values",
    "point_displacement_at", "diaphragm_displacement", "shown_displacements", "displacement_trace",
    "frame_trace", "shell_trace", "spring_forces", "spring_totals",
}
EXEMPT = {
    "joint_displacement": "the maximum of displacement_envelope at a point",
    "joint_reaction": "the maximum of reaction_envelope at a point",
    "base_reactions": "the maximum of base_reaction_envelope",
    "frame_end_forces": "the first and last stations of frame_forces",
    "shell_element_envelope": "the stack of shell_forces_table as a dict",
    "diaphragm_cm_displacement": "point_displacement_at at the centre of mass",
    "pushover_curve": "a nonlinear case's own history", "pushover_axes": "a nonlinear case's own directions", "hinge_results": "a nonlinear case's own history",
    "hinge_loop": "a time history's own record (23 Dec 2026)",
    "hinge_fibers": "a case's own last state, fiber by fiber (23 Dec 2026)",
    "reached": "how far a nonlinear case's own run came (24 Dec 2026)",
    "completion": "the same with why it ended and the force or displacement of each (25 Dec 2026)",
    "spring_summary": "the sum, counts and extremes of the rows of spring_totals and spring_forces (24 Dec 2026)",
    "spring_rows_total": "the sum of rows of the same two (25 Dec 2026: test_springs_filtered_totals_20261225, a combination too)",
    "wall_hinge_results": "a nonlinear case's own history (22 Dec 2026, wall hinges)",
    "frame_end_forces_at": "a nonlinear case's own history (a step's end forces)",
    "time_history": "a time history's own record", "base_reaction_history": "a time history's own record",
    "time_history_envelope": "a time history's own record",
    "time_history_frame_envelope": "a time history's own record", "story_drift_history": "a time history's own record",
    "shown_displacement_events": "the items' fields shown_displacements chooses between (test_qa1853_outputs)",
    "spring_state": "the movements and forces spring_forces / spring_totals are made of (24 Dec 2026)",
    "modal": "a modal case", "modal_periods": "a modal case", "modal_participating_mass_ratios": "a modal case",
    "mode_shape": "a modal case", "participation_factors": "a modal case",
}


def test_every_result_function_is_accounted_for(built):
    m, res = built
    takes_case = {n for n, f in inspect.getmembers(Results, inspect.isfunction)
                  if not n.startswith("_") and "case" in inspect.signature(f).parameters}
    assert takes_case == COVERED | set(EXEMPT), sorted(takes_case ^ (COVERED | set(EXEMPT)))
    # the short forms are what they are said to be
    p = next(iter(m.points))
    f = frames_of(m)[0]
    for name in ("Envelope_neg", "S_pos"):
        assert np.array_equal(res.joint_displacement(p, name), res.displacement_envelope(name).max[res._node_of_point(p)])
        assert np.array_equal(res.base_reactions(name), res.base_reaction_envelope(name).max[:3])
        st = res.frame_forces(f, name)
        assert np.array_equal(res.frame_end_forces(f, name), np.vstack([st.forces[0], st.forces[-1]]))
