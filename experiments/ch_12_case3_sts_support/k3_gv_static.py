"""K3-GV: stationary point of the STS controller's weighted objective (handover section 7).

For each settled (variant, c) of a Stage G run and each of its requests with
the taps held, solve the controller's OWN weighted problem in its OWN linear
model at the settled state:

    min_du  g_q ||q0 + H_q du - q_set||^2 + g_v ||v0 + H_v du - v_set||^2
            + sum_i g_z,i z_i^2                       (soft output limits, as in the step)
    s.t.    y_lo - z <= y0 + H du <= y_up + z,  z >= 0  (V band and line rows; interface rows +-1e6)
            u_lo <= u0 + du <= u_up                    (DER block: the step's own bounds)
            du_taps = 0                                (taps held)

Everything is read from the settled controller (a deep copy), exactly as one
step would read it:
  * the measurement is the noise-free ``measure_zone_dso`` of the settled plant
    (the experimenter's prediction, not a controller sample);
  * ``apply_qw_reset`` sets u0 (DER block) to the measured Q, as before every
    step in ``sts_boundary.run_request``;
  * ``H = _expand_H_to_der_level(_build_sensitivity_matrix())``, rows
    ``[Q_interface | V_bus | I_line]``;
  * ``_compute_input_bounds`` (with ``_last_measurement`` set as in ``step``)
    gives the DER bounds in q_set space through the cached T';
  * ``_get_output_limits`` and ``params.g_z`` give the soft output limits;
  * ``config.g_q``, ``config.g_v`` (= c g_v0), ``config.v_setpoints_pu``.
Terms that do NOT move the stationary point and are left out: the movement
weights g_w (and kappa, the g_w adaptation), the OLTC attenuation
gamma_oltc_q (taps fixed).  ``params.g_u`` is checked to be zero (it would
add ``g_u ||u0 + du||^2``).  At c = 0 the objective has no curvature in the
null space of H_q; a tiny ridge (``EPS`` x g_q) picks the smallest move there.

Validation (mandatory): at the zero request (q_set = q0) the solution must be
du ~ 0, max |du| < 0.5 Mvar for every settled (variant, c).  If not, a term is
missing (or the settle had not converged); then ``gv_pred.dat`` is skipped.

Output per request: e_pred (infinity norm and at the requested transformer),
predicted spatial RMS of V_mon - v_set (``fv_pred``), the active DER bounds.

  python -X utf8 -m experiments.ch_12_case3_sts_support.k3_gv_static --run <Stage G run dir>
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from experiments.ch_12_case3_sts_support import k3_gv as g

VALID_MAX_DU_MVAR = 0.5
EPS = 1e-9
BOUND_TOL = 1e-4


def _state(snap: Dict[str, Any]) -> Dict[str, Any]:
    """Settled plant + a copy of the controller, read as one step would read them."""
    from core.measurement import measure_zone_dso
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    cfg = snap["config"]
    net = sb.isolate(snap)
    plant = sb.make_plant(net, cfg)
    plant.advance()
    ctrl = copy.deepcopy(snap["controller"])
    meas = measure_zone_dso(plant.read_y(), ctrl.config, int(snap["step"]) + 1)
    ctrl.apply_qw_reset(meas)
    ctrl._last_measurement = meas
    if ctrl._H_cache is None:
        ctrl._build_sensitivity_matrix()
    H = np.asarray(ctrl._expand_H_to_der_level(ctrl._build_sensitivity_matrix()), float)
    y0 = np.asarray(ctrl._extract_outputs(meas), float)
    u0 = np.asarray(ctrl._u_current, float).copy()
    u_lo, u_hi = ctrl._compute_input_bounds(ctrl._extract_trafo_reactive_power(meas),
                                            ctrl._extract_der_active_power(meas))
    y_lo, y_hi = ctrl._get_output_limits()
    c = ctrl.config
    n_t, n_v = len(c.interface_trafo_indices), len(c.voltage_bus_indices)
    mapping = c.der_mapping
    n_der = mapping.n_der if mapping is not None else len(c.der_indices)
    n_oltc = len(c.oltc_trafo_indices)
    gz = np.broadcast_to(np.asarray(ctrl.params.g_z, float), (len(y0),)).copy()
    gu = np.asarray(ctrl.params.g_u, float)
    if np.any(gu != 0.0):
        raise NotImplementedError("g_u != 0: the usage term would move the stationary point")
    if H.shape != (len(y0), len(u0)):
        raise RuntimeError(f"H {H.shape} vs y {len(y0)}, u {len(u0)}")
    trafos = [int(t) for t in snap["hv"].coupling_trafo_indices]
    q_plant = np.array([float(net.res_trafo3w.at[t, "q_hv_mvar"]) for t in trafos])
    return dict(H=H, y0=y0, u0=u0, u_lo=np.asarray(u_lo, float), u_hi=np.asarray(u_hi, float),
                y_lo=np.asarray(y_lo, float), y_hi=np.asarray(y_hi, float), g_z=gz, n_t=n_t, n_v=n_v,
                n_der=n_der, n_oltc=n_oltc, g_q=float(c.g_q), g_v=float(c.g_v),
                v_set=np.asarray(c.v_setpoints_pu, float), q_plant=q_plant)


def solve(st: Dict[str, Any], q_set: np.ndarray) -> Dict[str, Any]:
    import cvxpy as cp
    H, y0, n_t, n_v, n_der = st["H"], st["y0"], st["n_t"], st["n_v"], st["n_der"]
    n_u, n_y = H.shape[1], H.shape[0]
    du = cp.Variable(n_u)
    z = cp.Variable(n_y, nonneg=True)
    y = y0 + H @ du
    q, v = y[:n_t], y[n_t:n_t + n_v]
    soft = [i for i in range(n_y) if st["g_z"][i] > 0 and (st["y_lo"][i] > -1e5 or st["y_hi"][i] < 1e5)]
    hard = [i for i in range(n_y) if st["g_z"][i] <= 0 and (st["y_lo"][i] > -1e5 or st["y_hi"][i] < 1e5)]
    obj = st["g_q"] * cp.sum_squares(q - q_set) + EPS * st["g_q"] * cp.sum_squares(du[:n_der])
    if st["g_v"] > 0:
        obj = obj + st["g_v"] * cp.sum_squares(v - st["v_set"])
    if soft:
        obj = obj + cp.sum(cp.multiply(st["g_z"][soft], cp.square(z[soft])))
    cons = [st["u0"][:n_der] + du[:n_der] >= st["u_lo"][:n_der],
            st["u0"][:n_der] + du[:n_der] <= st["u_hi"][:n_der],
            du[n_der:] == 0]
    if soft:
        cons += [y[soft] >= st["y_lo"][soft] - z[soft], y[soft] <= st["y_hi"][soft] + z[soft]]
    if hard:
        cons += [y[hard] >= st["y_lo"][hard], y[hard] <= st["y_hi"][hard]]
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"static problem: {prob.status}")
    d = np.asarray(du.value, float)
    yp = y0 + H @ d
    qp, vp = yp[:n_t], yp[n_t:n_t + n_v]
    u = st["u0"][:n_der] + d[:n_der]
    at_lo = np.flatnonzero(u <= st["u_lo"][:n_der] + BOUND_TOL).tolist()
    at_hi = np.flatnonzero(u >= st["u_hi"][:n_der] - BOUND_TOL).tolist()
    return dict(status=prob.status, du=d[:n_der].tolist(), max_du=float(np.max(np.abs(d[:n_der]))),
                q_pred=qp.tolist(), e_vec=(qp - q_set).tolist(), e_inf=float(np.max(np.abs(qp - q_set))),
                fv_pred=float(np.sqrt(np.mean((vp - st["v_set"]) ** 2))),
                v_margin_pred=float(np.min(np.minimum(vp - st["y_lo"][n_t:n_t + n_v],
                                                      st["y_hi"][n_t:n_t + n_v] - vp))),
                z_max=float(np.max(z.value)) if z.value is not None else 0.0,
                der_at_min=at_lo, der_at_max=at_hi)


def one_step(snap: Dict[str, Any], q_set: np.ndarray, du_static: np.ndarray) -> Dict[str, Any]:
    """The controller's own next step at the settled state (noise-free measurement,
    taps held), against the static move: a step along ``du_static`` means the
    settle had not converged there (slow mode), a step across it means a term is
    missing in the static problem.  ``tau_est_min``: |du_static| / |sigma| steps,
    the time constant if the loop contracted linearly along that direction."""
    from core.measurement import measure_zone_dso
    from core.message import SetpointMessage
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    cfg = snap["config"]
    net = sb.isolate(snap)
    plant = sb.make_plant(net, cfg)
    plant.advance()
    ctrl = copy.deepcopy(snap["controller"])
    b = ctrl.actuator_bounds
    cur = np.array([int(net.trafo3w.at[t, "tap_pos"]) for t in b.oltc_indices], dtype=np.int64)
    b.oltc_tap_min, b.oltc_tap_max = cur.copy(), cur.copy()
    trafos = [int(t) for t in snap["hv"].coupling_trafo_indices]
    step = int(snap["step"]) + 1
    ctrl.receive_setpoint(SetpointMessage(source_controller_id="k3_gv_static", target_controller_id=snap["sts_id"],
                                          iteration=step - 1,
                                          interface_transformer_indices=np.array(trafos, dtype=np.int64),
                                          q_setpoints_mvar=np.asarray(q_set, float)))
    meas = measure_zone_dso(plant.read_y(), ctrl.config, step)
    ctrl.apply_qw_reset(meas)
    ctrl._last_measurement = meas
    n_der = len(du_static)
    c = ctrl.config
    n_t, n_v = len(c.interface_trafo_indices), len(c.voltage_bus_indices)
    # (a) terms: the static objective's gradient at du = 0 against the controller's own
    grad_ctrl = np.asarray(ctrl._compute_objective_gradient(meas), float)[:n_der]
    H = np.asarray(ctrl._expand_H_to_der_level(ctrl._build_sensitivity_matrix()), float)
    y0 = np.asarray(ctrl._extract_outputs(meas), float)
    hq, hv = H[:n_t, :n_der], H[n_t:n_t + n_v, :n_der]
    grad_static = (2.0 * float(c.g_q) * hq.T @ (y0[:n_t] - np.asarray(q_set, float))
                   + 2.0 * float(c.g_v) * hv.T @ (y0[n_t:n_t + n_v] - np.asarray(c.v_setpoints_pu, float)))
    g_rel = float(np.linalg.norm(grad_static - grad_ctrl) / max(np.linalg.norm(grad_ctrl), 1e-12))
    # (b) modes of the linear OFO iteration e+ = (I - Gw^-1 N) e, N = g_q Hq'Hq + g_v Hv'Hv
    gw, _ = ctrl._get_per_variable_weights()
    gw = np.asarray(gw if gw is not None else ctrl.params.g_w, float)[:n_der]
    nmat = float(c.g_q) * hq.T @ hq + float(c.g_v) * hv.T @ hv
    s = 1.0 / np.sqrt(gw)
    lam, y = np.linalg.eigh(s[:, None] * nmat * s[None, :])
    lam = np.clip(lam, 0.0, None)
    dt = float(cfg.dt_s)
    with np.errstate(divide="ignore"):
        tau_min = np.where(lam > 1e-12, -dt / np.log(np.abs(1.0 - np.minimum(lam, 1.999))) / 60.0, np.inf)
    a = y.T @ (np.sqrt(gw) * du_static)            # coefficients in the Gw-weighted eigenbasis
    w2 = a ** 2 / max(float(np.sum(a ** 2)), 1e-30)
    slow = tau_min > 30.0
    finite = np.isfinite(tau_min)
    return dict(grad_rel_diff=g_rel, grad_norm=float(np.linalg.norm(grad_ctrl)),
                share_tau_gt_30min=float(np.sum(w2[slow])), share_null=float(np.sum(w2[~finite])),
                tau_weighted_min=(float(np.exp(np.sum(w2[finite] * np.log(tau_min[finite])) / np.sum(w2[finite])))
                                  if np.any(finite & (w2 > 0)) else float("inf")),
                tau_modes_min=[float(x) for x in tau_min], mode_share=[float(x) for x in w2])


def run_static(run: Path, cap_run: Path) -> Dict[str, Any]:
    from experiments.ch_12_case3_sts_support import k3_swp2_real as kr
    tasks = [t for t in g.grid_tasks(cap_run) if t["taps"] == "held"]
    settles = sorted({(t["variant"], t["c"]) for t in tasks})
    valid, rows = [], []
    for v, c in settles:
        p = run / "settled" / f"{g.settle_key(v, c)}.pkl"
        if not p.exists():
            valid.append(dict(variant=v, c=c, ok=None, why="no settled snapshot"))
            continue
        snap = kr._load(str(p))
        st = _state(snap)
        q0 = st["y0"][:st["n_t"]]
        z0 = solve(st, q0)
        ok = z0["max_du"] < VALID_MAX_DU_MVAR
        diag = one_step(snap, q0, np.asarray(z0["du"], float))
        valid.append(dict(variant=v, c=c, ok=bool(ok), max_du=z0["max_du"], e_inf=z0["e_inf"], step=diag,
                          fv_pred=z0["fv_pred"], fv_now=float(np.sqrt(np.mean(
                              (st["y0"][st["n_t"]:st["n_t"] + st["n_v"]] - st["v_set"]) ** 2))),
                          q_meas_minus_plant=float(np.max(np.abs(q0 - st["q_plant"]))),
                          g_v=st["g_v"], der_at_min=z0["der_at_min"], der_at_max=z0["der_at_max"]))
        for t in (x for x in tasks if x["variant"] == v and x["c"] == c):
            q_set = q0 + np.asarray(t["dq"], float)
            s = solve(st, q_set)
            j = t["j"]
            e_j = (abs(float(np.sum(s["e_vec"]))) if t["kind"] == "E1" else abs(s["e_vec"][j]))
            rows.append(dict(key=t["key"], variant=v, c=c, direction=t["direction"], kind=t["kind"],
                             fraction=t["fraction"],
                             requested=(sum(t["dq"]) if t["kind"] == "E1" else t["dq"][j]),
                             e_pred=s["e_inf"], e_pred_j=e_j, fv_pred=s["fv_pred"],
                             v_margin_pred=s["v_margin_pred"], z_max=s["z_max"],
                             n_der_at_bound=len(s["der_at_min"]) + len(s["der_at_max"]),
                             status=s["status"]))
    return dict(validation=valid, passed=all(x.get("ok") for x in valid), rows=rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="Stage G run folder")
    ap.add_argument("--cap-run", type=Path, default=g.CAP_RUN)
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    cap = a.cap_run if a.cap_run.is_absolute() else root / a.cap_run
    res = run_static(a.run, cap)
    (a.run / "static.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if res["rows"]:
        with open(a.run / "static.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(res["rows"][0]))
            w.writeheader()
            w.writerows(res["rows"])
    print(f"validation {'PASSED' if res['passed'] else 'FAILED'} (max |du| < {VALID_MAX_DU_MVAR} Mvar at the zero request)")
    for x in res["validation"]:
        print("  ", json.dumps(x, default=float))
    print(f"{len(res['rows'])} requests predicted; wrote static.json, static.csv")


if __name__ == "__main__":
    main()
