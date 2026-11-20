"""
Tests for the zonotope CAIR (half-space form of the jointly realisable set, 2026-11-20)
=====================================================================================

``controller.joint_cair.zonotope_facets`` returns (N, lo, hi) with
dq in Z = {S x : dn <= x <= up}  <=>  lo <= N dq <= hi.  Checked against LP
membership for 2, 3 and 4 interfaces, with parallel columns, units without
headroom and flat sets.

Author: Manuel Schwenke / Claude Code (2026-11-20)
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from controller.joint_cair import interval_box, zonotope_facets
from core.message import CapabilityMessage


def _in_lp(S, dn, up, dq) -> bool:
    r = linprog(np.zeros(S.shape[1]), A_eq=S, b_eq=dq, bounds=list(zip(np.minimum(dn, 0), np.maximum(up, 0))),
                method="highs")
    return r.status == 0


def _in_h(N, lo, hi, dq, tol=1e-7) -> bool:
    return bool(np.all(N @ dq <= hi + tol) and np.all(N @ dq >= lo - tol))


def _case(n_if, n_der, seed, parallel=False, zero=False):
    rng = np.random.default_rng(seed)
    S = -rng.uniform(0.02, 0.9, size=(n_if, n_der))
    if parallel:
        S[:, 1] = S[:, 0]                       # two units at one bus
    dn = -rng.uniform(5, 60, n_der)
    up = rng.uniform(5, 60, n_der)
    if zero:
        dn[2] = up[2] = 0.0                     # a unit without capability
    return S, dn, up


@pytest.mark.parametrize("n_if,n_der,parallel,zero", [
    (2, 6, False, False), (3, 10, False, False), (3, 10, True, True), (4, 7, True, False)])
def test_facets_match_lp_membership(n_if, n_der, parallel, zero):
    S, dn, up = _case(n_if, n_der, 7 + n_if, parallel, zero)
    N, lo, hi = zonotope_facets(S, dn, up)
    imin, imax = interval_box(S, dn, up)
    rng = np.random.default_rng(1)
    pts = rng.uniform(imin, imax, size=(400, n_if))
    # include points on the realisable boundary (images of headroom vertices)
    for _ in range(40):
        x = np.where(rng.random(n_der) < 0.5, dn, up)
        pts = np.vstack([pts, S @ x])
    agree = [_in_lp(S, dn, up, p) == _in_h(N, lo, hi, p) for p in pts]
    assert all(agree), f"{sum(not a for a in agree)} disagreements"
    assert np.allclose(np.linalg.norm(N, axis=1), 1.0)
    assert np.all(lo <= 1e-9) and np.all(hi >= -1e-9)          # the present flows lie in Z


def test_flat_set_gets_equality_rows():
    """All units behind one direction: Z is a segment, the complement normals pin it."""
    g = np.array([-0.6, -0.3, -0.1])
    S = np.outer(g, [1.0, 0.5, 2.0])
    dn, up = -np.full(3, 10.0), np.full(3, 10.0)
    N, lo, hi = zonotope_facets(S, dn, up)
    flat = np.abs(N @ g) < 1e-9
    assert flat.sum() == 2 and np.allclose(lo[flat], 0.0) and np.allclose(hi[flat], 0.0)
    assert _in_h(N, lo, hi, 5.0 * g) and not _in_h(N, lo, hi, 5.0 * g + np.array([0.0, 1.0, 0.0]))


def test_no_headroom_pins_the_point():
    S, dn, up = _case(3, 4, 3)
    N, lo, hi = zonotope_facets(S, np.zeros(4), np.zeros(4))
    assert np.allclose(lo, 0.0) and np.allclose(hi, 0.0) and np.linalg.matrix_rank(N) == 3


def test_one_interface_needs_no_facets():
    N, lo, hi = zonotope_facets(np.array([[-0.5, -0.2]]), -np.ones(2), np.ones(2))
    assert N.shape == (0, 1)


def test_message_defaults_carry_no_facets():
    m = CapabilityMessage("a", "b", 0, np.array([1, 2]), np.zeros(2), np.zeros(2))
    assert m.facet_normals is None and m.facet_lo_mvar is None and m.facet_hi_mvar is None
