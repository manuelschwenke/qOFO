#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_12_case3_sts_support/metrics_sts.py
==================================================

Metrics and outcome classes of one fixed-boundary request test
(:func:`experiments.ch_12_case3_sts_support.sts_boundary.run_request`),
thesis ``ch:case_sts:capability`` / ``:cost``.

* ``e_q_*``  -- eq:case_sts:tracking, the largest interface deviation from the
  held request, after one parent period and at the end of the horizon;
* ``dq_del`` -- eq:case_sts:delivered, the realised change of the full
  interface vector (never only its sum);
* ``f_v``    -- eq:setup:metrics:vcost over the terminal observation window:
  time-RMS of the spatial RMS deviation of the monitored buses from their
  centring reference (as ``metrics_case2.sts_metrics``); its increment against
  the zero request of the same OP is taken by the campaign driver
  (eq:case_sts:incremental_cost);
* ``v_margin_min`` -- smallest signed distance of any monitored bus to the STS
  voltage band over ALL evaluation instants (admissibility is checked at every
  instant, not only at the endpoint);
* line and winding loading against 100 % (winding loading is not a controller
  constraint; an overloaded tracked request is "tracked_inadmissible").

Outcome classes (kept distinct, never merged):
``non_convergent`` (a plant PF failed), ``solver_failure`` (an STS MIQP did
not return an optimal status), ``not_settled`` (terminal window not quiet),
``tracked_admissible``, ``tracked_inadmissible``, ``shortfall_admissible``,
``shortfall_inadmissible``.

Tolerances are provisional (Chapter11.tex K3-CAP todo: tracking 1 Mvar per
interface to start with; its sensitivity is assessed separately).  They are
arguments, so a campaign declares them once in its manifest.

Author: Manuel Schwenke / Claude Code (2026-11-09)
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

TOL_TRACK_MVAR = 1.0
T_PARENT_S = 180.0
TERMINAL_S = 300.0
SETTLE_TOL_MVAR = 0.5
LOADING_LIMIT_PCT = 100.0


def _since(rows: List[Dict[str, Any]]) -> np.ndarray:
    t0 = rows[0]["time_s"]
    return np.array([r["time_s"] - t0 for r in rows])


def _eq(row: Dict[str, Any], q_set: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(row["q_iface"]) - q_set)))


def request_metrics(result: Dict[str, Any], *, tol_mvar: float = TOL_TRACK_MVAR,
                    t_parent_s: float = T_PARENT_S, terminal_s: float = TERMINAL_S,
                    settle_tol_mvar: float = SETTLE_TOL_MVAR,
                    loading_limit_pct: float = LOADING_LIMIT_PCT) -> Dict[str, Any]:
    rows = result["rows"]
    q_set = np.asarray(result["q_set"], dtype=float)
    q_base = np.asarray(result["q_base"], dtype=float)
    t = _since(rows)
    horizon = float(t[-1])
    i_par = int(np.searchsorted(t, t_parent_s - 1e-6))
    term = t >= horizon - terminal_s - 1e-6
    v_set = np.asarray(result["v_set"], dtype=float)
    v_lo, v_hi = result["v_band"]
    vm = np.array([r["vm_mon"] for r in rows])                 # (n_t, n_bus)
    margin = np.minimum(vm - v_lo, v_hi - vm)
    dev2 = np.mean(np.square(vm[term] - v_set), axis=1)
    q = np.array([r["q_iface"] for r in rows])
    taps = np.array([r["taps"] for r in rows])
    tap_ops = int(np.sum(np.abs(np.diff(taps, axis=0))))
    quiet = (np.all(np.abs(np.diff(q[term], axis=0)) < settle_tol_mvar)
             and not np.any(np.diff(taps[term], axis=0))) if term.sum() > 1 else False
    line = max((max(r["line_loading"]) for r in rows if r["line_loading"]), default=0.0)
    wind = max(max(r["trafo3w_loading"]) for r in rows)
    statuses = [r["status"] for r in rows[1:] if r["status"] is not None]
    solver_ok = all("optimal" in s.lower() for s in statuses)
    admissible = bool(np.min(margin) >= 0.0 and line <= loading_limit_pct
                      and wind <= loading_limit_pct)
    e_end = _eq(rows[-1], q_set)

    if result.get("pf_fail"):
        outcome = "non_convergent"
    elif not solver_ok:
        outcome = "solver_failure"
    elif not quiet:
        outcome = "not_settled"
    elif e_end <= tol_mvar:
        outcome = "tracked_admissible" if admissible else "tracked_inadmissible"
    else:
        outcome = "shortfall_admissible" if admissible else "shortfall_inadmissible"

    cap0 = result["caps"][0] if result["caps"] else None
    return dict(
        outcome=outcome,
        horizon_s=horizon,
        e_q_parent=_eq(rows[i_par], q_set) if i_par < len(rows) else float("nan"),
        e_q_end=e_end,
        dq_req=(q_set - q_base).tolist(),
        dq_del=(q[-1] - q_base).tolist(),
        f_v=float(np.sqrt(np.mean(dev2))),
        v_margin_min=float(np.min(margin)),
        line_loading_max=float(line),
        winding_loading_max=float(wind),
        tap_ops=tap_ops,
        p_loss_mw_terminal=float(np.mean([r["p_loss_mw"] for r, m in zip(rows, term) if m])),
        slack_max=max((r["z_slack_max"] or 0.0 for r in rows[1:]), default=0.0),
        settled=bool(quiet),
        admissible=admissible,
        cair0_min=None if cap0 is None else cap0["q_min"],
        cair0_max=None if cap0 is None else cap0["q_max"],
        wall_s=float(result.get("wall_s", float("nan"))),
    )
