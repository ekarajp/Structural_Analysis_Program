"""22 Dec 2026: Auto hinges of RC beams and columns by ASCE/SEI 41-06 (Tables 6-7, 6-8) and ASCE/SEI 41-13
(Tables 10-7, 10-8, 10-11), each edition its own tables.  The expected values are read from the tables
(ASCE06-Concrete.pdf PDF p. 17-18; ASCE41-13_Ch10_Concrete.pdf PDF p. 14-17) and interpolated by hand."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from structstudio.design import hinges_asce41 as A  # noqa: E402


def test_41_06_beam_corner_rows_and_secondary():
    v, _ = A.beam_params("ASCE 41-06", 0.0, True, 3.0, primary=True)
    assert v == (0.025, 0.05, 0.2, 0.010, 0.02, 0.025)
    v, _ = A.beam_params("ASCE 41-06", 0.0, True, 3.0, primary=False)
    assert v == (0.025, 0.05, 0.2, 0.010, 0.02, 0.05)  # secondary LS 0.02, CP 0.05
    v, _ = A.beam_params("ASCE 41-06", 0.5, False, 6.0)
    assert v == (0.005, 0.01, 0.2, 0.0015, 0.005, 0.005)


def test_41_06_and_41_13_beams_differ_where_the_tables_differ():
    a, _ = A.beam_params("ASCE 41-06", 0.0, True, 3.0)
    b, _ = A.beam_params("ASCE 41-13", 0.0, True, 3.0)
    assert a[:4] == b[:4] and (a[4], a[5]) == (0.02, 0.025) and (b[4], b[5]) == (0.025, 0.05)


def test_beam_interpolation_by_hand():
    # 41-13, C, (rho-rho')/rho_bal 0.25, V index 4.5 (psi): halfway in both
    v, row = A.beam_params("ASCE 41-13", 0.25, True, 4.5)
    r00, r06 = (0.025, 0.05, 0.2, 0.010, 0.025, 0.05), (0.02, 0.04, 0.2, 0.005, 0.02, 0.04)
    r50, r56 = (0.02, 0.03, 0.2, 0.005, 0.02, 0.03), (0.015, 0.02, 0.2, 0.005, 0.015, 0.02)
    exp = tuple(0.25 * (p + q + r + s) for p, q, r, s in zip(r00, r06, r50, r56))
    assert v == pytest.approx(exp)
    assert "Table 10-7 i" in row


def test_shear_controlled_beams():
    v, row = A.beam_params("ASCE 41-13", 0.0, True, 3.0, shear_controlled=True, s_over_d=0.6)
    assert v == (0.0030, 0.01, 0.2, 0.0015, 0.005, 0.01) and "> d/2" in row
    v, _ = A.beam_params("ASCE 41-06", 0.0, True, 3.0, primary=False, shear_controlled=True, s_over_d=0.4)
    assert v == (0.0030, 0.02, 0.2, 0.0015, 0.01, 0.02)


def test_41_06_columns():
    v, row, forced = A.column_params_06(0.25, True, 4.5)
    rows = [(0.02, 0.03, 0.2, 0.005, 0.015, 0.02), (0.016, 0.024, 0.2, 0.005, 0.012, 0.016),
            (0.015, 0.025, 0.2, 0.003, 0.012, 0.015), (0.012, 0.02, 0.2, 0.003, 0.01, 0.012)]
    exp = tuple(0.25 * sum(c) for c in zip(*rows))  # P 0.25 halfway 0.1-0.4, V 4.5 halfway 3-6
    assert v == pytest.approx(exp) and not forced
    v, row, forced = A.column_params_06(0.2, True, 3.0, shear_controlled=True)
    assert forced and v == (0.0,) * 6 and "force-controlled" in row
    v, row, forced = A.column_params_06(0.2, True, 3.0, p_over_po=0.75, hoops_full=True)
    assert v == (0.015, 0.025, 0.02, 0.0, 0.005, 0.01)
    v, row, forced = A.column_params_06(0.2, True, 3.0, p_over_po=0.75, hoops_full=False)
    assert v == (0.0,) * 6
    _v, _r, forced = A.column_params_06(0.2, True, 3.0, has_hoops=False)
    assert forced


def test_41_13_condition_from_table_10_11():
    assert A.condition_13(0.5, "135", 0.003, 0.4)[0] == "i"
    assert A.condition_13(0.5, "135", 0.0015, 0.4)[0] == "ii"  # note a: rho < 0.002
    assert A.condition_13(0.5, "135", 0.003, 0.6)[0] == "ii"  # note a: s/d > 0.5
    assert A.condition_13(0.5, "90", 0.003, 0.4)[0] == "ii"
    assert A.condition_13(0.8, "135", 0.003, 0.4)[0] == "ii"
    assert A.condition_13(0.8, "other", 0.003, 0.4)[0] == "iii"
    assert A.condition_13(1.2, "90", 0.003, 0.4)[0] == "iii"
    assert A.condition_13(1.0, "90", 0.003, 0.4)[0] == "ii"  # 1.0 >= Vp/Vo > 0.6


def test_41_13_columns_by_hand():
    # condition i, P 0.35 (halfway 0.1-0.6), rho 0.004 (halfway 0.002-0.006)
    v, _ = A.column_params_13(0.35, 0.004, 3.0, "i")
    rows = [(0.035, 0.060, 0.2, 0.005, 0.045, 0.060), (0.010, 0.010, 0.0, 0.003, 0.009, 0.010),
            (0.027, 0.034, 0.2, 0.005, 0.027, 0.034), (0.005, 0.005, 0.0, 0.002, 0.004, 0.005)]
    assert v == pytest.approx(tuple(0.25 * sum(c) for c in zip(*rows)))
    # condition ii at a corner and with three variables halfway
    v, _ = A.column_params_13(0.1, 0.0005, 6.0, "ii")
    assert v == (0.006, 0.006, 0.2, 0.004, 0.005, 0.006)
    v, _ = A.column_params_13(0.35, 0.00325, 4.5, "ii")
    ii = [(0.032, 0.060, 0.2, 0.005, 0.045, 0.060), (0.025, 0.060, 0.2, 0.005, 0.045, 0.060),
          (0.010, 0.010, 0.0, 0.003, 0.009, 0.010), (0.008, 0.008, 0.0, 0.003, 0.007, 0.008),
          (0.012, 0.012, 0.2, 0.005, 0.010, 0.012), (0.006, 0.006, 0.2, 0.004, 0.005, 0.006),
          (0.004, 0.004, 0.0, 0.002, 0.003, 0.004), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    assert v == pytest.approx(tuple(sum(c) / 8 for c in zip(*ii)))
    v, _ = A.column_params_13(0.1, 0.006, 3.0, "iii")
    assert v == (0.0, 0.060, 0.0, 0.0, 0.045, 0.060)
    # note c
    v, row = A.column_params_13(0.75, 0.006, 3.0, "i", hoops_135=False)
    assert v == (0.0,) * 6 and "note c" in row


def test_vo_and_units():
    # Eq. 10-3 bracket in SI: 400 x 400, d 0.32 m, 2 legs RB9 at 0.15, fy 300 MPa, f'c 30 MPa, M/Vd 3, Nu 500 kN
    av = 2 * math.pi * 0.0045 ** 2
    sq = math.sqrt(30)
    exp = av * 300e6 * 0.32 / 0.15 + 0.5 * sq / 3 * math.sqrt(1 + 500e3 / (0.5 * sq * 0.16 * 1e6)) * 0.8 * 0.16 * 1e6
    assert A.vo_eq(av, 300e6, 0.32, 0.15, 30e6, 3.0, 500e3, 0.16) == pytest.approx(exp)
    # V/(bw d sqrt f'c) of 3 (psi) is 0.249 in MPa units: the tables' "(0.25)"
    assert A.psi_index(3 / A.PSI_INDEX) == pytest.approx(3.0)
    assert 3 / A.PSI_INDEX == pytest.approx(0.249, abs=1e-3)


@pytest.mark.parametrize("std", ["ASCE 41-06", "ASCE 41-13"])
def test_auto_hinges_of_a_frame(std):
    from test_fema440_performance_20261221 import _frame2
    from structstudio.design import hinges_dpt1303 as HD
    m = _frame2()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    rep = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(standard=std, fc_factor=1.5, fy_factor=1.25), grav)
    assert not rep.skipped
    assert {h.source for h in rep.hinges} == {std}
    assert all(h.info["standard"] == std for h in rep.hinges)
    tab = ("Table 6-7", "Table 6-8") if std.endswith("06") else ("Table 10-7", "Table 10-8")
    assert all(tab[0] in h.row for h in rep.hinges if h.frame.startswith(("B", "E")))
    assert all(tab[1] in h.row for h in rep.hinges if h.frame.startswith(("C", "D")))
    HD.apply(m, rep, HD.AutoOptions(standard=std))
    hp = m.hinge_properties[rep.hinges[0].name]
    assert hp.source_info["standard"] == std and f"Auto ({std})" in hp.generated
