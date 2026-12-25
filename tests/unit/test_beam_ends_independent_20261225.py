"""(25 Dec 2026, Codex's section C) The two ends of a concrete beam with unlike bars, by a calculation that shares nothing with the
program's: strain compatibility written here (ACI 318-19 22.2: 0.003, rectangular block, beta1; bars elastic - plastic, the concrete
they displace taken off; expected strengths 1.5 f'c and 1.25 fy, ASCE 41-17 Table 10-1), and the rows of ASCE 41-17 Table 10-7,
condition i, nonconforming, read from the page (p. 150) and interpolated by hand (note a)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_beam_hinge_shear_20261225 import _model, _on  # noqa: E402

B, H, FC, FY, ES = 300.0, 600.0, 42.0, 500.0, 200e3
TOP, BOT = 251.0, -253.0  # (bars' levels from the middle: cover 30, stirrup 9, half a bar)
D20, D16 = 314.159265, 201.061930
NC = {(0.0, 3): (0.02, 0.03, 0.005, 0.02, 0.03), (0.0, 6): (0.01, 0.015, 0.0015, 0.01, 0.015),
      (0.5, 3): (0.01, 0.015, 0.005, 0.01, 0.015), (0.5, 6): (0.005, 0.01, 0.0015, 0.005, 0.01)}


def _mn(bars, sagging):
    beta = max(0.85 - 0.05 * (FC - 28.0) / 7.0, 0.65)
    at = [((H / 2 - y) if sagging else (H / 2 + y), a) for y, a in bars]

    def sums(c):
        a = min(beta * c, H)
        n = 0.85 * FC * a * B
        m = n * (H / 2 - a / 2)
        for d, area in at:
            s = max(-FY, min(FY, 0.003 * (c - d) / c * ES)) - (0.85 * FC if d < a else 0.0)
            n, m = n + s * area, m + s * area * (H / 2 - d)
        return n, m
    lo, hi = 1.0, H
    for _k in range(100):
        c = (lo + hi) / 2
        lo, hi = (lo, c) if sums(c)[0] > 0 else (c, hi)
    return sums(c)[1] / 1e3  # N m


@pytest.mark.parametrize("end,n", (("I", 3), ("J", 4)))
def test_the_strengths_of_each_end(end, n):
    m = _model(0.0, top_start=(3, "DB20"), top_end=(4, "DB20"), bottom_end=(2, "DB16"))
    d = _on(m, end)
    bars = [(TOP, n * D20), (BOT, 2 * D16)]
    assert d["pos"]["My"] == pytest.approx(_mn(bars, True), rel=2e-5)
    assert d["neg"]["My"] == pytest.approx(_mn(bars, False), rel=2e-5)


@pytest.mark.parametrize("rho", (-0.1115, 0.0, 0.1115, 0.5))
@pytest.mark.parametrize("V", (1.0, 300.0, 500.0, 900.0))
def test_the_rows_of_nonconforming_beams(rho, V):
    d = _on(_model(0.0), "I", stirrups="no", beam_condition="i", V=V, rho=rho)
    dist = 0.553  # (m, to the bottom bars' centre)
    x = V * 1e3 / (0.3 * dist) / 6894.757 / (FC * 1e6 / 6894.757) ** 0.5
    s, t = min(max((x - 3) / 3, 0), 1), min(max(rho / 0.5, 0), 1)
    want = [(1 - t) * ((1 - s) * a + s * b) + t * ((1 - s) * c + s * e) for a, b, c, e in zip(NC[0.0, 3], NC[0.0, 6], NC[0.5, 3], NC[0.5, 6])]
    got = [d["pos"]["points"][1][0], d["pos"]["points"][3][0], *d["pos"]["acceptance"]]
    assert got == pytest.approx(want, rel=1e-3)
