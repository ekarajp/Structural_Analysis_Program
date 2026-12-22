"""22 Dec 2026 (Codex P1-02, P1-03): the ACI surface of interacting hinges against a strain compatibility of its own
(polygon clipping, no program code), and M2-M3 hinges at an axial force against the cut of the same surface."""
import dataclasses
import math

import numpy as np
import pytest

from structstudio.design.interaction import column_section
from structstudio.engine.nonlinear import pmm_hinge as PH
from structstudio.engine.nonlinear.builder import NonlinearBuilder
from structstudio.engine.solvers import Engine
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model.base import ModelError
from structstudio.model.nonlinear import HingeProperty
from test_fiber_hinge_length_20261222 import _column

FC, FY, ES = 28e6, 400e6, 200e9


def _clip(poly, n, d):
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        a, c = float(p @ n) - d, float(q @ n) - d
        if a >= 0:
            out.append(p)
        if a * c < 0:
            out.append(p + (q - p) * a / (a - c))
    return out


def _point(poly, bars, th, c):
    """(P compression +, moment vector) of the neutral axis at depth c: Whitney's block, eps_cu 0.003, bars elastic to fy,
    the concrete they take away left out."""
    n = np.array([math.cos(th), math.sin(th)])
    top = max(float(p @ n) for p in poly)
    a = 0.85 * c  # (beta1 of 28 MPa)
    A = cx = cy = 0.0
    blk = _clip(poly, n, top - a)
    for i in range(len(blk)):
        (x0, y0), (x1, y1) = blk[i], blk[(i + 1) % len(blk)]
        w = x0 * y1 - x1 * y0
        A, cx, cy = A + w / 2, cx + (x0 + x1) * w / 6, cy + (y0 + y1) * w / 6
    P, M = 0.85 * FC * abs(A), 0.85 * FC * np.array([cx, cy]) * (1 if A > 0 else -1)
    for x, y, As in bars:
        d = top - (x * n[0] + y * n[1])
        s = max(-FY, min(FY, ES * 0.003 * (c - d) / c)) - (0.85 * FC if d <= a else 0.0)
        P, M = P + As * s, M + As * s * np.array([x, y])
    return P, M


def _at(poly, bars, P):
    """[(M3, M2)] of the section at the axial force P, all round."""
    out = []
    for th in np.linspace(0.004, 0.004 + 2 * math.pi, 181):
        lo, hi = 1e-4, 50.0
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if _point(poly, bars, th, mid)[0] > P else (mid, hi)
        out.append(_point(poly, bars, th, 0.5 * (lo + hi))[1])
    return np.array(out)


def _radius(ring, a):
    """The ring's distance from the origin in the direction ``a`` (M3 cos, M2 sin)."""
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    best = 0.0
    for p, q in zip(ring, ring[1:]):
        x, y = float(p @ v), float(q @ v)
        if x * y <= 0 and x != y:
            r = float((p + (q - p) * x / (x - y)) @ u)
            best = max(best, r)
    return best


def _section(b, h, uneven=False):
    m = _column(b=b, h=h)
    cs = column_section(m, "F")
    if uneven:  # (bars on one side only twice as many)
        cs.bars = [(y, z, a * (2.0 if y > 0.05 else 1.0)) for y, z, a in cs.bars]
    poly = [np.array(p, float) for p in cs.outline]
    area = sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(poly, poly[1:] + poly[:1]))
    return m, cs, poly if area > 0 else poly[::-1]


def _surface(cs):
    pts, ref = PH._aci_surface(cs)
    return PH.Surface(pts, ref, PH.COMP, "ACI")


def _m_at(S, P, a):
    """The surface's moment at P (compression +) in the direction ``a`` (M3 cos, M2 sin)."""
    d = np.array([0.0, math.sin(a), math.cos(a)]) / S.ref
    n, o = S.A @ d, S.b - S.A @ np.array([-P / S.ref[0], 0.0, 0.0])
    ok = n > 1e-15
    return float((o[ok] / n[ok]).min())


@pytest.mark.parametrize("b,h,uneven", [(0.4, 0.4, False), (0.3, 0.6, False), (0.4, 0.4, True)])
def test_the_surface_is_the_sections_strength(b, h, uneven):
    _m, cs, poly = _section(b, h, uneven)
    S = _surface(cs)
    Ast = sum(x[2] for x in cs.bars)
    Po, Pt = 0.85 * FC * (b * h - Ast) + FY * Ast, FY * Ast
    even = 1.0 if not uneven else 0.0  # (uneven bars at fy have a moment: Po, Pt are not on the P axis)
    assert not even or -float((S.b[S.A[:, 0] < 0] / S.A[S.A[:, 0] < 0][:, 0]).max()) * S.ref[0] == pytest.approx(Po, rel=1e-6)
    assert not even or float((S.b[S.A[:, 0] > 0] / S.A[S.A[:, 0] > 0][:, 0]).min()) * S.ref[0] == pytest.approx(Pt, rel=1e-6)
    for share in (-0.6, -0.3, 0.0, 0.1, 0.3, 0.45, 0.6, 0.8):
        P = share * (Po if share > 0 else Pt)
        ring = _at(poly, cs.bars, P)
        for deg in (0, 15, 30, 45, 60, 75, 90, 135, 180, 225, 270, 315):
            want, got = _radius(ring, math.radians(deg)), _m_at(S, P, math.radians(deg))
            # (inside the section's strength by at most 1.6 %; over it only where the strength itself is not convex)
            assert -0.016 * want <= got - want <= 0.012 * want, (share, deg, got, want)
    assert len(S.b) < 3000


def test_known_points_of_the_square_column():
    """As fy = 1005.310 kN, 0.85 f'c (Ag - As) + As fy = 4753.494 kN; the largest M about an axis."""
    _m, cs, poly = _section(0.4, 0.4)
    pts, ref = PH._aci_surface(cs)
    P = np.array(pts)[:, 0]
    assert P.max() == pytest.approx(1005.310e3, rel=1e-6) and -P.min() == pytest.approx(4753.494e3, rel=1e-6)
    want = max(float(_point(poly, cs.bars, 0.0, c)[1][0]) for c in np.linspace(0.1, 0.4, 601))
    assert ref[2] == pytest.approx(want, rel=1e-3) and ref[1] == pytest.approx(want, rel=1e-3)


# ------------------------------------------------------------------ M2-M3 at an axial force (tension +)
def _mm(P, **k):
    m, cs, poly = _section(0.4, 0.4)
    p = HingeProperty("H", "M2-M3", [(0.0, 1.0), (0.02, 1.05), (0.02, 0.2), (0.04, 0.2)], force_sf=0.0, deformation_sf=1.0,
                      hysteresis="Isotropic", pm_surface="ACI 318 phi 1", par={"P_fixed": P / 1e3}, **k)
    m.hinge_properties["H"] = p
    am = build_analysis_model(m)
    b = NonlinearBuilder(m, am, Engine(m, am).asm)
    return b, p, m, cs, poly


@pytest.mark.parametrize("share", [0.0, -0.1, -0.3, -0.6, -0.97, 0.1, 0.3, 0.6])
def test_m2_m3_is_the_cut_of_the_surface(share):
    P = share * (4753.494e3 if share < 0 else 1005.310e3)
    b, p, m, cs, poly = _mm(P)
    h = b.coupled_hinge(p, b.asm.frames[0], "I", m.frames["F"])
    G, lim = h._G(1.0)
    ring = _at(poly, cs.bars, -P)
    S = _surface(cs)
    for deg in (0, 30, 45, 60, 90, 200, 315):
        a = math.radians(deg)
        d = np.array([math.sin(a), math.cos(a)])  # (M2, M3)
        n = G @ d
        got = float((lim[n > 0] / n[n > 0]).min())
        assert got == pytest.approx(_m_at(S, -P, a), rel=1e-9)
        assert got == pytest.approx(_radius(ring, a), rel=0.016, abs=0.015 * h.ref[0])  # (near Po: a bar more or less in the block)


@pytest.mark.parametrize("P", [1100e3, 1344e3, -4800e3])
def test_an_axial_force_beyond_the_section_is_refused(P):
    """1344 kN of tension on bars that take 1005: not a surface - said, never turned round."""
    b, p, m, _cs, _poly = _mm(P)
    with pytest.raises(ModelError, match="beyond"):
        b.coupled_hinge(p, b.asm.frames[0], "I", m.frames["F"])


def test_dataclass_kept():  # (the property is not changed by building it)
    b, p, m, _cs, _poly = _mm(-500e3)
    q = dataclasses.replace(p)
    b.coupled_hinge(p, b.asm.frames[0], "I", m.frames["F"])
    assert p == q
