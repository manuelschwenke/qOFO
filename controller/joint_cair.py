"""Jointly realisable capability box of an STS (joint CAIR), 2026-11-20.

The interval form of CAIR (``DSOController.generate_capability_message``)
bounds every interface separately: row i of the open-loop sensitivity
S = dQ_iface/dQ_DER is mapped onto the DER headroom box.  Each bound is
attained, but at a vertex of the headroom box that also moves the other
interfaces of the same STS, so a vector of setpoints inside every interval can
be unreachable (thesis eq:cascade:cair:joint, ch:case3:nominal:interface).

The joint box returned here is the largest box (maximum sum of the logarithms
of its half-widths, i.e. of the distances from the present flows to its faces)
around the present flows whose 2^n corners are each realisable by a DER change
inside the headroom box:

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


def _voltage_rows(vrows, keep):
    """Linearised voltage rows of the corner steps (2026-11-21, optional).

    ``vrows = (Hv, dv_dn, dv_up)``: ``Hv`` (n_v, n_der) open-loop dV/dQ_DER in
    pu/Mvar, ``dv_dn <= 0 <= dv_up`` the margins from the measured voltages to
    the STS band [pu].  Every corner step x (in SCALE_MVAR units) must keep
    ``dv_dn <= Hv x <= dv_up``.  The rows are linear in x, so the corner
    argument (box/C+I set inside the realisable set) still holds, now for the
    realisable set cut by the voltage band.  The margins are clipped so that
    x = 0 stays feasible (a bus already outside the band may not be pushed
    further out, but the programme stays feasible).  Returns
    (Hv_scaled, dv_dn, dv_up) restricted to the kept units, or None.
    """
    if vrows is None:
        return None
    Hv, dv_dn, dv_up = vrows
    Hv = np.asarray(Hv, dtype=np.float64)
    if Hv.size == 0:
        return None
    return (Hv[:, keep] * SCALE_MVAR,
            np.minimum(np.asarray(dv_dn, dtype=np.float64), 0.0),
            np.maximum(np.asarray(dv_up, dtype=np.float64), 0.0))


def _v_active(xs, V, tol=1e-6):
    """Number of voltage rows that are tight at the solution (over all corners)."""
    if V is None:
        return 0
    Hv, lo, hi = V
    n = 0
    for x in xs:
        if x.value is None:
            continue
        y = Hv @ np.asarray(x.value)
        n += int(np.sum(y <= lo + tol) + np.sum(y >= hi - tol))
    return n


def joint_capability_box(
    S: NDArray[np.float64],
    dn: NDArray[np.float64],
    up: NDArray[np.float64],
    eps: float = EPS_MVAR,
    vrows=None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], Dict[str, object]]:
    """Joint box of the interface flows.

    Parameters
    ----------
    S : (n_if, n_der) open-loop sensitivity dQ_iface/dQ_DER.
    dn, up : (n_der,) DER headroom below and above the present output [Mvar]
        (clipped here so that dn <= 0 <= up).
    eps : offset in the logarithms [Mvar].
    vrows : optional (Hv, dv_dn, dv_up), linearised voltage rows added to
        every corner (see ``_voltage_rows``).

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
    V = _voltage_rows(vrows, keep)
    n_der = S.shape[1]
    if n_if == 0 or n_der == 0:
        z = np.zeros(n_if)
        return z, z.copy(), dict(status="trivial", objective=None)

    hi = cp.Variable(n_if, nonneg=True)
    lo = cp.Variable(n_if, nonneg=True)
    cons = []
    xs = []
    for bits in itertools.product((0, 1), repeat=n_if):
        x = cp.Variable(n_der)
        xs.append(x)
        corner = cp.hstack([hi[i] if bits[i] else -lo[i] for i in range(n_if)])
        cons += [S @ x == corner, x >= dn, x <= up]
        if V is not None:
            cons += [V[0] @ x >= V[1], V[0] @ x <= V[2]]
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
    return q_min, q_max, dict(status=str(prob.status), objective=float(prob.value), warnings=warn,
                              v_active=_v_active(xs, V))


def zonotope_facets(
    S: NDArray[np.float64],
    dn: NDArray[np.float64],
    up: NDArray[np.float64],
    tol: float = 1e-9,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Half-space form of the realisable set Z = {S x : dn <= x <= up} (zonotope CAIR, 2026-11-20).

    Every facet of a zonotope in R^n is spanned by n-1 of its generators, so
    each facet normal is the null vector of n-1 columns of S.  Its two offsets
    follow in closed form (no optimisation):

        lo_k = sum_i min(n_k.s_i dn_i, n_k.s_i up_i),
        hi_k = sum_i max(n_k.s_i dn_i, n_k.s_i up_i),

    and  dq in Z  <=>  lo <= N dq <= hi.  If the columns span fewer than n
    dimensions (Z is flat), the normals of the orthogonal complement are added
    with lo = hi = 0.  Units without headroom are left out.  Returns
    (N, lo, hi); N is (n_facets, n_if) with unit rows, empty for one interface
    (the interval is then exact).
    """
    S = np.asarray(S, dtype=np.float64)
    n_if = S.shape[0]
    dn = np.minimum(np.asarray(dn, dtype=np.float64), 0.0)
    up = np.maximum(np.asarray(up, dtype=np.float64), 0.0)
    keep = ((up - dn) > 1e-6) & (np.linalg.norm(S, axis=0) > tol)
    G, dn, up = S[:, keep], dn[keep], up[keep]
    empty = (np.zeros((0, n_if)), np.zeros(0), np.zeros(0))
    if n_if <= 1:
        return empty
    normals = []
    if G.shape[1] > 0:
        u, s, _ = np.linalg.svd(G, full_matrices=True)
        rank = int(np.sum(s > tol * max(1.0, float(s[0]))))
        normals.extend(u[:, rank:].T)                          # complement of the column span (flat set)
        if rank == n_if:
            for comb in itertools.combinations(range(G.shape[1]), n_if - 1):
                _, sc, vtc = np.linalg.svd(G[:, comb].T, full_matrices=True)
                if np.sum(sc > tol * max(1.0, float(sc[0]))) == n_if - 1:
                    normals.append(vtc[-1])
    else:
        normals.extend(np.eye(n_if))                           # no headroom at all: Z is the point dq = 0
    if not normals:
        return empty
    N = np.array(normals, dtype=np.float64)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    lead = np.argmax(np.abs(N) > 1e-9, axis=1)                  # sign convention: first non-zero entry > 0
    N *= np.sign(N[np.arange(len(N)), lead])[:, None]
    N = np.unique(np.round(N, 10), axis=0)
    P = N @ G
    lo = np.minimum(P * dn, P * up).sum(axis=1)
    hi = np.maximum(P * dn, P * up).sum(axis=1)
    return N, lo, hi


def common_individual_set(
    S: NDArray[np.float64],
    dn: NDArray[np.float64],
    up: NDArray[np.float64],
    eps: float = EPS_MVAR,
    vrows=None,
):
    """Common + individual (C+I) capability of an STS (2026-11-20).

    ``vrows`` (optional, 2026-11-21): (Hv, dv_dn, dv_up), linearised voltage
    rows added to every corner (see ``_voltage_rows``).

    The declared set is  dq = c g + d  with one common level c in
    [c_lo, c_hi] along the common direction g and one individual change d_i
    in [d_lo_i, d_hi_i] per interface.  It is the largest such set (maximum
    sum of the logarithms of all half-widths, the common ones counting like
    the individual ones) whose 2^(n+1) corners are each realisable by a DER
    change inside the headroom box:

        max   sum_i log(hi_i + eps) + log(lo_i + eps) + log(ch + eps) + log(cl + eps)
        s.t.  S x_k = corner_k(hi, lo, ch, cl),  dn <= x_k <= up,  for every corner k.

    The realisable set is convex, so every point of the C+I set is realisable
    (first order, same model as the interval form).  The common direction
    moves every unit by the same share of its range: g = S (up - dn),
    scaled so that |sum_i g_i| = 1 (c is then the summed flow change in
    Mvar when g has one sign).  Without a common direction (g = 0) the
    programme is the joint box.

    Returns
    -------
    q_min, q_max : (n_if,) the box around the C+I set (input bounds of the TS).
    facets : (N, lo, hi) half-space form of the C+I set, lo <= N dq <= hi
        (``zonotope_facets`` of the generators [I, g]).
    info : status, objective, g, c_lo, c_hi, d_lo, d_hi.
    All None (and info["status"]) if the solve fails.
    """
    import cvxpy as cp

    S = np.asarray(S, dtype=np.float64)
    n_if = S.shape[0]
    dn = np.minimum(np.asarray(dn, dtype=np.float64), 0.0)
    up = np.maximum(np.asarray(up, dtype=np.float64), 0.0)
    keep = (up - dn) > 1e-6
    S, dn_s, up_s = S[:, keep], dn[keep] / SCALE_MVAR, up[keep] / SCALE_MVAR
    eps_s = eps / SCALE_MVAR
    V = _voltage_rows(vrows, keep)
    n_der = S.shape[1]
    if n_if == 0 or n_der == 0:
        z = np.zeros(n_if)
        return z, z.copy(), zonotope_facets(np.zeros((n_if, 0)), np.zeros(0), np.zeros(0)), dict(status="trivial")
    g = S @ (up_s - dn_s)
    gsum = abs(float(np.sum(g)))
    if gsum < 1e-9 or np.linalg.norm(g) < 1e-9:
        g = np.zeros(n_if)
    else:
        g = g / gsum

    hi = cp.Variable(n_if, nonneg=True)
    lo = cp.Variable(n_if, nonneg=True)
    ch = cp.Variable(nonneg=True)
    cl = cp.Variable(nonneg=True)
    cons = []
    xs = []
    for bits in itertools.product((0, 1), repeat=n_if + 1):
        x = cp.Variable(n_der)
        xs.append(x)
        d_corner = cp.hstack([hi[i] if bits[i] else -lo[i] for i in range(n_if)])
        c_corner = ch if bits[-1] else -cl
        cons += [S @ x == d_corner + c_corner * g, x >= dn_s, x <= up_s]
        if V is not None:
            cons += [V[0] @ x >= V[1], V[0] @ x <= V[2]]
    obj = cp.sum(cp.log(hi + eps_s)) + cp.sum(cp.log(lo + eps_s))
    if np.any(g != 0.0):
        obj = obj + cp.log(ch + eps_s) + cp.log(cl + eps_s)
    else:
        cons += [ch == 0, cl == 0]
    prob = cp.Problem(cp.Maximize(obj), cons)
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception as exc:  # noqa: BLE001 -- reported, the caller falls back
            return None, None, None, dict(status=f"error: {type(exc).__name__}: {exc}")
    warn = "; ".join(str(w.message)[:120] for w in caught)
    if prob.status not in ("optimal", "optimal_inaccurate") or hi.value is None:
        return None, None, None, dict(status=str(prob.status), warnings=warn)
    d_hi = SCALE_MVAR * np.maximum(np.asarray(hi.value, dtype=np.float64), 0.0)
    d_lo = -SCALE_MVAR * np.maximum(np.asarray(lo.value, dtype=np.float64), 0.0)
    c_hi = SCALE_MVAR * max(float(ch.value), 0.0)
    c_lo = -SCALE_MVAR * max(float(cl.value), 0.0)
    q_min = d_lo + np.minimum(c_lo * g, c_hi * g)
    q_max = d_hi + np.maximum(c_lo * g, c_hi * g)
    facets = zonotope_facets(np.hstack([np.eye(n_if), g.reshape(-1, 1)]),
                             np.r_[d_lo, c_lo], np.r_[d_hi, c_hi])
    info = dict(status=str(prob.status), objective=float(prob.value), warnings=warn,
                g=g, c_lo=c_lo, c_hi=c_hi, d_lo=d_lo, d_hi=d_hi,
                v_active=float(_v_active(xs, V)))
    return q_min, q_max, facets, info


def interval_box(
    S: NDArray[np.float64],
    dn: NDArray[np.float64],
    up: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The interval form (per interface, independent), for comparison."""
    S = np.asarray(S, dtype=np.float64)
    Sp, Sm = np.maximum(S, 0.0), np.minimum(S, 0.0)
    return Sp @ dn + Sm @ up, Sp @ up + Sm @ dn
