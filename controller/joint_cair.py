"""Jointly realisable capability box of an STS (joint CAIR), 2026-11-20.

The interval form of CAIR (``DSOController.generate_capability_message``)
bounds every interface separately: row i of the open-loop sensitivity
S = dQ_iface/dQ_DER is mapped onto the DER headroom box.  Each bound is
attained, but at a vertex of the headroom box that also moves the other
interfaces of the same STS, so a vector of setpoints inside every interval can
be unreachable (thesis eq:cascade:cair:joint, ch:case3:nominal:interface).

The joint box returned here is the largest box (maximum volume, i.e. maximum
sum of the logarithms of its half-widths) around the present flows whose 2^n
corners are each realisable by a DER change inside the headroom box:

    max   sum_i log(hi_i + eps) + log(lo_i + eps)
    s.t.  S x_c = corner_c(hi, lo),  dn <= x_c <= up,  for every corner c,
          hi, lo >= 0.

The set {S x : dn <= x <= up} is convex, so every point of the box is then
realisable as well (to first order, same model as the interval form).  The
programme uses the same information as the interval form (S, DER bounds,
present DER outputs) and no voltage or current rows.
"""
from __future__ import annotations

import itertools
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray

#: Offset in the logarithms [Mvar]: keeps the objective finite when a
#: half-width has to be zero.
EPS_MVAR = 0.1
#: Scale of the programme [Mvar] (numerical conditioning only).
SCALE_MVAR = 100.0


def joint_capability_box(
    S: NDArray[np.float64],
    dn: NDArray[np.float64],
    up: NDArray[np.float64],
    eps: float = EPS_MVAR,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], Dict[str, object]]:
    """Joint box of the interface flows.

    Parameters
    ----------
    S : (n_if, n_der) open-loop sensitivity dQ_iface/dQ_DER.
    dn, up : (n_der,) DER headroom below and above the present output [Mvar]
        (clipped here so that dn <= 0 <= up).
    eps : offset in the logarithms [Mvar].

    Returns
    -------
    q_min, q_max : (n_if,) deltas of the box around the present flows
        (q_min <= 0 <= q_max), the same form as the interval CAIR.
    info : solver status and objective.
    """
    import cvxpy as cp

    S = np.asarray(S, dtype=np.float64)
    n_if = S.shape[0]
    dn = np.minimum(np.asarray(dn, dtype=np.float64), 0.0)
    up = np.maximum(np.asarray(up, dtype=np.float64), 0.0)
    # Units without headroom carry no variable (a zero-width range makes the
    # interior-point solve inaccurate); the problem is scaled to SCALE Mvar.
    keep = (up - dn) > 1e-6
    S, dn, up = S[:, keep] , dn[keep] / SCALE_MVAR, up[keep] / SCALE_MVAR
    eps = eps / SCALE_MVAR
    n_der = S.shape[1]
    if n_if == 0 or n_der == 0:
        z = np.zeros(n_if)
        return z, z.copy(), dict(status="trivial", objective=None)

    hi = cp.Variable(n_if, nonneg=True)
    lo = cp.Variable(n_if, nonneg=True)
    cons = []
    for bits in itertools.product((0, 1), repeat=n_if):
        x = cp.Variable(n_der)
        corner = cp.hstack([hi[i] if bits[i] else -lo[i] for i in range(n_if)])
        cons += [S @ x == corner, x >= dn, x <= up]
    obj = cp.Maximize(cp.sum(cp.log(hi + eps)) + cp.sum(cp.log(lo + eps)))
    prob = cp.Problem(obj, cons)
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception as exc:  # noqa: BLE001 -- reported, the caller falls back
            return None, None, dict(status=f"error: {type(exc).__name__}: {exc}", objective=None)
    warn = "; ".join(str(w.message)[:120] for w in caught)
    if prob.status not in ("optimal", "optimal_inaccurate") or hi.value is None:
        return None, None, dict(status=str(prob.status), objective=None, warnings=warn)
    q_max = SCALE_MVAR * np.maximum(np.asarray(hi.value, dtype=np.float64), 0.0)
    q_min = -SCALE_MVAR * np.maximum(np.asarray(lo.value, dtype=np.float64), 0.0)
    return q_min, q_max, dict(status=str(prob.status), objective=float(prob.value), warnings=warn)


def interval_box(
    S: NDArray[np.float64],
    dn: NDArray[np.float64],
    up: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The interval form (per interface, independent), for comparison."""
    S = np.asarray(S, dtype=np.float64)
    Sp, Sm = np.maximum(S, 0.0), np.minimum(S, 0.0)
    return Sp @ dn + Sm @ up, Sp @ up + Sm @ dn
