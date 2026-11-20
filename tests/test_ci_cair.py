"""
Tests for the common + individual (C+I) CAIR (2026-11-20)
=========================================================

``controller.joint_cair.common_individual_set`` declares dq = c g + d (one
common level c along g, one individual change d_i per interface).  Checked:
every corner is realisable (LP), the facets describe exactly the C+I set,
the box around it lies inside the interval form, and the degenerate cases.

Author: Manuel Schwenke / Claude Code (2026-11-20)
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from controller.joint_cair import common_individual_set, interval_box


def _realisable(S, dn, up, dq, tol=1e-6) -> bool:
    r = linprog(np.zeros(S.shape[1]), A_eq=S, b_eq=dq, bounds=list(zip(dn, up)), method="highs")
    if r.status == 0:
        return True
    # tolerance: allow a residual of tol Mvar (the conic solve is accurate to ~1e-6 relative)
    n = S.shape[0]
    A = np.hstack([S, np.eye(n), -np.eye(n)])
    c = np.r_[np.zeros(S.shape[1]), np.ones(2 * n)]
    r = linprog(c, A_eq=A, b_eq=dq, bounds=list(zip(dn, up)) + [(0, None)] * (2 * n), method="highs")
    return r.status == 0 and r.fun <= tol * max(1.0, float(np.abs(dq).sum()))


def _in_ci(info, p) -> bool:
    """p = c g + d with c, d in their ranges (LP over c and d)."""
    g = info["g"]; n = len(g)
    A = np.hstack([g.reshape(-1, 1), np.eye(n)])
    b = [(info["c_lo"], info["c_hi"])] + list(zip(info["d_lo"], info["d_hi"]))
    r = linprog(np.zeros(n + 1), A_eq=A, b_eq=p, bounds=b, method="highs")
    return r.status == 0


def _case(n_if, n_der, seed):
    rng = np.random.default_rng(seed)
    S = -rng.uniform(0.02, 0.9, size=(n_if, n_der))
    dn, up = -rng.uniform(5, 60, n_der), rng.uniform(5, 60, n_der)
    return S, dn, up


@pytest.mark.parametrize("n_if,n_der,seed", [(2, 6, 1), (3, 10, 2), (3, 7, 5)])
def test_corners_are_realisable(n_if, n_der, seed):
    S, dn, up = _case(n_if, n_der, seed)
    qmin, qmax, fac, info = common_individual_set(S, dn, up)
    assert qmin is not None, info
    g = info["g"]
    for bits in itertools.product((0, 1), repeat=n_if + 1):
        d = np.where(np.array(bits[:n_if]) == 1, info["d_hi"], info["d_lo"])
        c = info["c_hi"] if bits[-1] else info["c_lo"]
        assert _realisable(S, dn, up, c * g + d), bits
    assert info["c_hi"] - info["c_lo"] > 1.0                    # the common part is used


@pytest.mark.parametrize("n_if,n_der,seed", [(2, 6, 1), (3, 10, 2)])
def test_facets_equal_the_ci_set_and_box_inside_interval(n_if, n_der, seed):
    S, dn, up = _case(n_if, n_der, seed)
    qmin, qmax, (N, lo, hi), info = common_individual_set(S, dn, up)
    imin, imax = interval_box(S, dn, up)
    assert np.all(qmin >= imin - 1e-6) and np.all(qmax <= imax + 1e-6)
    rng = np.random.default_rng(4)
    pts = rng.uniform(qmin, qmax, size=(400, n_if))
    agree = [_in_ci(info, p) == bool(np.all(N @ p <= hi + 1e-6) and np.all(N @ p >= lo - 1e-6)) for p in pts]
    assert all(agree), f"{sum(not a for a in agree)} disagreements"


def test_no_headroom_is_trivial():
    S, dn, up = _case(3, 4, 3)
    qmin, qmax, fac, info = common_individual_set(S, np.zeros(4), np.zeros(4))
    assert info["status"] == "trivial" and np.allclose(qmin, 0) and np.allclose(qmax, 0)
