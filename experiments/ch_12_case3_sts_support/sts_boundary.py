#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_12_case3_sts_support/sts_boundary.py
===================================================

Fixed-boundary request tests of ONE sub-transmission system (thesis
``ch:case_sts:boundary``, campaigns K3-CAP / K3-COST / K3-SWP; plan
``docs/architecture/2026-11-09_ch11_case_sts_experiment_plan.md``).

Three steps, all on the runner's own objects -- nothing of the STS control
path is re-implemented here:

1. **Capture** (:func:`capture_op`).  The interconnected benchmark runs under
   the given configuration (normally Case-2 ``O3``) up to the anchor time.
   ``pre_loop_hook`` keeps a reference to the runner's ``net`` and its
   ``dso_controllers``; ``STEP_HOOK`` deep-copies both at the anchor step and
   ends the run (:class:`experiments.runners.multi_tso_dso.EarlyStop`).  The
   copied controller keeps everything it had in the coupled run: its cached
   local model (``local_sensitivities_dso``), weights, integer cooldowns,
   adapted g_w classes and last set-point.

2. **Isolation** (:func:`isolate`).  The selected STS is cut out of the
   captured ``net`` (``pp.select_subnet``) together with the 345 kV primary
   terminal of each coupling transformer, which becomes an ideal source
   (ext_grid) at the captured |V| and angle -- relative angles between the
   coupling buses are kept.  Element indices are unchanged, so
   ``measure_zone_dso``, ``writes_from_dso`` and the controller's index lists
   work as in the runner.  The parent-owned tertiary banks stay at their
   captured step; their Q is voltage dependent and recorded.

3. **Request** (:func:`run_request`).  The request is
   ``Q_set = Q_base + eta * r`` (eq:case_sts:request), with ``Q_base`` the
   interface flow of the isolated reference power flow (plant truth: the
   experimenter's quantity, not a controller input).  It is delivered once as
   a :class:`core.message.SetpointMessage` and held, whatever later capability
   messages say.  Every ``dt_s`` the loop runs exactly the runner's STS step:
   measurement -> sensor noise -> capability message -> ``apply_qw_reset`` ->
   ``step`` -> ``writes_from_dso`` -> power flow.

The ideal sources belong to the TEST PLANT.  The controller never sees them:
it reads only its noisy measurement packet and uses its own cached model.

Status 2026-11-09: development harness (step H0 of the plan).  Results of the
smoke test are not of record; production producers wrap these functions with
``experiments/thesis_runs.py::start_thesis_run``.

Author: Manuel Schwenke / Claude Code (2026-11-09)
"""
from __future__ import annotations

import os

# Headless + one BLAS thread per worker; must precede numpy imports.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUTF8", "1")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import dataclasses
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandapower as pp

from configs.config import MultiTSOConfig
from core.measurement import measure_zone_dso
from core.measurement_noise import MeasurementNoiseModel
from core.message import SetpointMessage
from core.plant import PandapowerStaticPlant, writes_from_dso
from experiments.runners import multi_tso_dso as _mt

#: Name prefix of the ideal sources added by :func:`isolate`.
SOURCE_NAME = "K3_src"


class _Captured(_mt.EarlyStop):
    """Ends the coupled run at the anchor step, carrying the snapshot."""

    def __init__(self, snapshot: Dict[str, Any]):
        super().__init__("K3 operating point captured")
        self.snapshot = snapshot


# =============================================================================
#  1. Capture
# =============================================================================

#: Unit-commitment window of a capture run unless the config sets one: the
#: 12-h design windows (W1--W6).  Without it the commitment would be computed
#: over the short capture run itself and could differ from the design windows'
#: (the D1/D2 failure of 2026-11-05, fixed by ``unit_commitment_window_s``).
COMMIT_WINDOW_S = 12 * 3600.0


def capture_op(cfg: MultiTSOConfig, sts_id: str, anchor_s: float,
               commit_window_s: float = COMMIT_WINDOW_S) -> Dict[str, Any]:
    """Run the coupled benchmark to ``anchor_s`` and return the snapshot.

    The snapshot holds deep copies of the runner's ``net`` (with the results
    of the anchor step's end-of-step power flow) and of the controller of
    ``sts_id``, plus the STS metadata and the configuration.
    """
    anchor_step = int(round(float(anchor_s) / float(cfg.dt_s)))
    if anchor_step < 1:
        raise ValueError("anchor_s must cover at least one step")
    cfg = dataclasses.replace(
        cfg, n_total_s=float(anchor_step + 1) * float(cfg.dt_s),
        unit_commitment_window_s=(cfg.unit_commitment_window_s
                                  if cfg.unit_commitment_window_s is not None
                                  else float(commit_window_s)))
    state: Dict[str, Any] = {}

    def _pre(st: Dict[str, Any]) -> bool:
        if sts_id not in st["dso_controllers"]:
            raise KeyError(f"{sts_id} has no STS controller in this configuration "
                           f"(dso_mode={cfg.dso_mode!r}, dso_ids_to_run={cfg.dso_ids_to_run})")
        state.update(net=st["net"], meta=st["meta"], dso=st["dso_controllers"])
        return False

    def _hook(step: int, log: list) -> None:
        if step < anchor_step:
            return
        hv = next(h for h in state["meta"].hv_networks if h.net_id == sts_id)
        rec = log[-1]
        raise _Captured(dict(
            sts_id=sts_id,
            step=int(step),
            time_s=float(step) * float(cfg.dt_s),
            net=copy.deepcopy(state["net"]),
            controller=copy.deepcopy(state["dso"][sts_id]),
            hv=copy.deepcopy(hv),
            config=cfg,
            q_set_coupled_mvar=getattr(rec, "dso_q_set_mvar", {}).get(sts_id),
        ))

    old_hook = _mt.STEP_HOOK
    _mt.STEP_HOOK = _hook
    try:
        _mt.run_multi_tso_dso(cfg, pre_loop_hook=_pre)
    except _Captured as cap:
        return cap.snapshot
    finally:
        _mt.STEP_HOOK = old_hook
    raise RuntimeError(f"run ended before the anchor step {anchor_step}")


def save_op(snapshot: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(snapshot, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load_op(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        return pickle.load(fh)


# =============================================================================
#  2. Isolation
# =============================================================================

def sts_buses(net: pp.pandapowerNet, hv) -> Dict[str, List[int]]:
    """Bus sets of the STS: its HV buses, the coupler MV/LV buses, auxiliary
    load-separation buses, and the 345 kV primary terminals."""
    trafos = [int(t) for t in hv.coupling_trafo_indices]
    prim = [int(net.trafo3w.at[t, "hv_bus"]) for t in trafos]
    inner = set(int(b) for b in hv.bus_indices)
    inner |= {int(net.trafo3w.at[t, "mv_bus"]) for t in trafos}
    inner |= {int(net.trafo3w.at[t, "lv_bus"]) for t in trafos}
    inner |= set(int(b) for b in getattr(hv, "internal_aux_bus_indices", ()))
    # Anything else hanging off these buses through a trafo (e.g. a park's
    # own step-up transformer) belongs to the STS as well.
    for tab in ("trafo",):
        for _, row in net[tab].iterrows():
            hb, lb = int(row["hv_bus"]), int(row["lv_bus"])
            if hb in inner or lb in inner:
                inner |= {hb, lb}
    return dict(primary=prim, inner=sorted(inner))


def _controller_element_kept(net: pp.pandapowerNet, obj) -> bool:
    """Whether a plant-side controller acts on an element of the isolated net.
    Known types: the IBG Q(V) loop (``sgen_idx``) and the TS slack machine's
    Q limit (``gen_idx``).  Anything else is refused rather than guessed."""
    if getattr(obj, "sgen_idx", None) is not None:
        return int(obj.sgen_idx) in net.sgen.index
    if getattr(obj, "gen_idx", None) is not None:
        return int(obj.gen_idx) in net.gen.index
    raise ValueError(f"isolate: no rule for plant controller {type(obj).__name__}")


def isolate(snapshot: Dict[str, Any]) -> pp.pandapowerNet:
    """Copy of the captured ``net`` with the STS behind ideal sources.

    ``pp.select_subnet`` keeps the element indices and every column (profile
    bases, ``vm_pu_ref``, ``op_diagram``); plant-side controllers are kept for
    the elements that survive.  (Taking the rest of the network out of service
    instead does not converge: the dead transmission islands stay in the
    power-flow matrix under the runner's PF options.)

    A snapshot marked ``isolated`` (a K3-SWP variant OP, ``sts_variants.py``)
    already holds the isolated net with its sources; a copy is returned.
    """
    if snapshot.get("isolated"):
        return copy.deepcopy(snapshot["net"])
    src = snapshot["net"]
    buses = sts_buses(src, snapshot["hv"])
    keep = sorted(set(buses["inner"]) | set(buses["primary"]))
    net = pp.select_subnet(src, keep, include_results=True, keep_everything_else=True)
    if len(net.controller):
        rows = [i for i, o in net.controller["object"].items()
                if _controller_element_kept(net, o)]
        net.controller = net.controller.loc[rows]
    for b in buses["primary"]:
        pp.create_ext_grid(
            net, bus=int(b),
            vm_pu=float(src.res_bus.at[b, "vm_pu"]),
            va_degree=float(src.res_bus.at[b, "va_degree"]),
            name=f"{SOURCE_NAME}_{int(b)}",
        )
    return net


def make_plant(net: pp.pandapowerNet, cfg: MultiTSOConfig, *,
               distributed_slack: bool = False) -> PandapowerStaticPlant:
    """The runner's quasi-static plant on the isolated net.  Distributed
    slack is off: every primary terminal is its own ideal source.
    ``distributed_slack=True`` (K3-ROB embedded plant: the full benchmark net
    with the TS machines) uses the runner's setting instead."""
    return PandapowerStaticPlant(net, distributed_slack=bool(distributed_slack),
                                 enforce_q_lims=cfg.enforce_q_lims_plant)


def _iface(net: pp.pandapowerNet, trafos: Sequence[int]) -> Dict[str, np.ndarray]:
    r = net.res_trafo3w
    return dict(p=np.array([float(r.at[t, "p_hv_mw"]) for t in trafos]),
                q=np.array([float(r.at[t, "q_hv_mvar"]) for t in trafos]))


def reproduction_check(snapshot: Dict[str, Any], net_iso: pp.pandapowerNet) -> Dict[str, float]:
    """Deviation of the isolated reference PF from the coupled snapshot
    (interface P/Q, STS bus voltages).  Run before any request."""
    src = snapshot["net"]
    trafos = [int(t) for t in snapshot["hv"].coupling_trafo_indices]
    a, b = _iface(src, trafos), _iface(net_iso, trafos)
    inner = sts_buses(src, snapshot["hv"])["inner"]
    dv = (net_iso.res_bus.loc[inner, "vm_pu"] - src.res_bus.loc[inner, "vm_pu"]).abs()
    return dict(dp_mw=float(np.max(np.abs(a["p"] - b["p"]))),
                dq_mvar=float(np.max(np.abs(a["q"] - b["q"]))),
                dv_pu=float(dv.max()))


def cair_ingredients(ctrl, meas, cap) -> Dict[str, List]:
    """What the CAIR of ``cap`` is computed from, read from the controller.

    Mirrors :meth:`DSOController.generate_capability_message` (call it first;
    it builds the cache read here): the open-loop sensitivity
    ``S = dQ_iface/dQ_IBG`` per IBG, the measured IBG Q and the controller's
    Q bounds at the measured P.  Controller model and measurement only -- no
    plant quantity.  The declared intervals are recomputed from these and must
    equal the ones in ``cap``; the joint edge of K3-CAP
    (:func:`k3_cap.joint_edge`) is an LP over the same quantities.
    """
    c = ctrl.config
    n_if = len(c.interface_trafo_indices)
    mapping = c.der_mapping
    n_der = mapping.n_der if mapping is not None else len(c.der_indices)
    if (ctrl._H_iface_der_open_bus is not None
            and ctrl._H_iface_der_unique_buses is not None
            and ctrl._H_iface_der_to_unique is not None):
        h = ctrl._H_iface_der_open_bus
        S = h @ mapping.E if mapping is not None else h[:, ctrl._H_iface_der_to_unique]
    else:
        S = ctrl._expand_H_to_der_level(ctrl._H_cache)[:n_if, :n_der]
    S = np.asarray(S, dtype=float)
    q0 = np.asarray(meas.der_q_mvar, dtype=float)
    qmin, qmax = ctrl.actuator_bounds.compute_der_q_bounds(ctrl._extract_der_active_power(meas))
    lo, hi = np.asarray(qmin, float) - q0, np.asarray(qmax, float) - q0
    dmin = np.where(S >= 0, S * lo, S * hi).sum(axis=1)
    dmax = np.where(S >= 0, S * hi, S * lo).sum(axis=1)
    for got, ref in ((dmin, cap.q_min_mvar), (dmax, cap.q_max_mvar)):
        if not np.allclose(got, np.asarray(ref, float), atol=1e-6):
            raise RuntimeError(f"cair_ingredients: recomputed {got} != declared {ref}")
    return dict(S=S.tolist(), q0=q0.tolist(), qmin=np.asarray(qmin, float).tolist(),
                qmax=np.asarray(qmax, float).tolist(),
                der_indices=[int(d) for d in c.der_indices])


# =============================================================================
#  3. Request
# =============================================================================

def _row(net, ctrl, trafos, inner, step, time_s, q_set, out) -> Dict[str, Any]:
    cfg = ctrl.config
    shunt_q = (net.res_shunt["q_mvar"].astype(float).to_dict()
               if len(net.shunt) and len(net.res_shunt) else {})
    lv = {int(net.trafo3w.at[t, "lv_bus"]) for t in trafos}
    return dict(
        step=int(step), time_s=float(time_s),
        q_iface=_iface(net, trafos)["q"].tolist(),
        p_iface=_iface(net, trafos)["p"].tolist(),
        q_set=np.asarray(q_set, dtype=float).tolist(),
        vm=net.res_bus.loc[inner, "vm_pu"].astype(float).tolist(),
        # the monitored buses of the STS objective (eq:setup:metrics:vcost)
        vm_mon=net.res_bus.loc[list(cfg.voltage_bus_indices), "vm_pu"].astype(float).tolist(),
        p_loss_mw=float(net.res_line.loc[[l for l in cfg.current_line_indices], "pl_mw"].sum()
                        + net.res_trafo3w.loc[list(trafos), "pl_mw"].sum()),
        taps=[int(net.trafo3w.at[t, "tap_pos"]) for t in trafos],
        der_q=[float(net.res_sgen.at[s, "q_mvar"]) for s in cfg.der_indices],
        der_p=[float(net.res_sgen.at[s, "p_mw"]) for s in cfg.der_indices],
        line_loading=[float(net.res_line.at[l, "loading_percent"])
                      for l in cfg.current_line_indices],
        trafo3w_loading=[float(net.res_trafo3w.at[t, "loading_percent"]) for t in trafos],
        bank_q={int(i): float(q) for i, q in shunt_q.items()
                if int(net.shunt.at[i, "bus"]) in lv},
        status=None if out is None else str(out.solver_status),
        objective=None if out is None or out.objective_value is None
        else float(out.objective_value),
        z_slack_max=None if out is None or out.z_slack is None or not np.size(out.z_slack)
        else float(np.max(np.abs(np.asarray(out.z_slack, dtype=float)))),
    )


def run_request(snapshot: Dict[str, Any], dq_mvar: Sequence[float], *,
                horizon_s: float = 1800.0, noise_seed: Optional[int] = None,
                freeze_taps: bool = False, boundary_shift_pu: Sequence[float] = (),
                gamma_oltc_q: Optional[float] = None,
                keep_state: bool = False,
                q_set_base_mvar: Optional[Sequence[float]] = None,
                verbose: bool = False) -> Dict[str, Any]:
    """One independent request test from the captured state.

    ``dq_mvar`` is ``eta * r`` (one entry per coupling transformer, load
    convention at the HV port: positive = import into the STS).
    ``boundary_shift_pu`` (optional, one entry per primary) shifts the source
    magnitudes before the reference PF, keeping the angles (K3-COST).
    ``freeze_taps`` holds the coupler taps at the captured position; the
    controller's tap range is pinned to it, so the controller knows.
    ``gamma_oltc_q`` (optional) overrides the STS controller's tap weight in
    the interface-Q tracking term (chi_OLTC in the thesis; 0 as tuned in
    ch:timescales).  The controller reads it at every step, so replacing the
    config of this request's controller copy is enough (K3 counterfactual,
    author 2026-11-11: "you can test for = 1").
    ``keep_state`` (K3-SWP settle step) adds ``state = {net, controller}``, the
    plant and controller objects at the end of the horizon, to the result.
    ``q_set_base_mvar`` (K3-ROB) replaces the measured start flows as the base
    of the setpoint, ``q_set = q_set_base_mvar + dq``: after an event the TS
    reference stays at the pre-event flows.  ``None`` (default) keeps the
    measured start flows, the behaviour of every earlier campaign.
    A snapshot with ``distributed_slack=True`` (K3-ROB embedded plant) runs
    its plant with distributed slack (:func:`make_plant`).
    """
    t0 = time.perf_counter()
    cfg: MultiTSOConfig = snapshot["config"]
    net = isolate(snapshot)
    if len(boundary_shift_pu):
        src = net.ext_grid[net.ext_grid["name"].astype(str).str.startswith(SOURCE_NAME)]
        if len(boundary_shift_pu) != len(src):
            raise ValueError("one boundary shift per primary terminal")
        for (i, _), dv in zip(src.iterrows(), boundary_shift_pu):
            net.ext_grid.at[i, "vm_pu"] = float(net.ext_grid.at[i, "vm_pu"]) + float(dv)
    ctrl = copy.deepcopy(snapshot["controller"])
    if gamma_oltc_q is not None:
        ctrl.config = dataclasses.replace(ctrl.config, gamma_oltc_q=float(gamma_oltc_q))
    if freeze_taps:
        # Taps unavailable, and the controller knows it: its tap range is
        # pinned to the captured position (an actuator-availability variant,
        # not a hidden plant fault).  The plant write is dropped as well.
        b = ctrl.actuator_bounds
        cur = np.array([int(net.trafo3w.at[t, "tap_pos"]) for t in b.oltc_indices],
                       dtype=np.int64)
        b.oltc_tap_min = cur.copy()
        b.oltc_tap_max = cur.copy()
    plant = make_plant(net, cfg, distributed_slack=bool(snapshot.get("distributed_slack", False)))
    plant.advance()
    trafos = [int(t) for t in snapshot["hv"].coupling_trafo_indices]
    inner = sts_buses(net, snapshot["hv"])["inner"]
    q_base = _iface(net, trafos)["q"]
    dq = np.asarray(dq_mvar, dtype=float)
    if dq.shape != q_base.shape:
        raise ValueError(f"dq_mvar needs {len(q_base)} entries")
    if q_set_base_mvar is None:
        q_set = q_base + dq
    else:
        q_sb = np.asarray(q_set_base_mvar, dtype=float)
        if q_sb.shape != q_base.shape:
            raise ValueError(f"q_set_base_mvar needs {len(q_base)} entries")
        q_set = q_sb + dq

    noise_cfg = cfg.measurement_noise
    if noise_seed is not None:
        noise_cfg = dataclasses.replace(noise_cfg, seed=int(noise_seed))
    noise = MeasurementNoiseModel(noise_cfg)

    step0 = int(snapshot["step"])
    ctrl.receive_setpoint(SetpointMessage(
        source_controller_id="k3_request", target_controller_id=snapshot["sts_id"],
        iteration=step0,
        interface_transformer_indices=np.array(trafos, dtype=np.int64),
        q_setpoints_mvar=q_set,
    ))
    rows = [_row(net, ctrl, trafos, inner, step0, snapshot["time_s"], q_set, None)]
    caps: List[Dict[str, Any]] = []
    tso_every = max(1, int(round(cfg.tso_period_s / cfg.dt_s)))
    n_steps = int(round(float(horizon_s) / float(cfg.dt_s)))
    pf_fail = None
    for k in range(1, n_steps + 1):
        step = step0 + k
        t_s = snapshot["time_s"] + k * float(cfg.dt_s)
        meas = noise.apply(measure_zone_dso(plant.read_y(), ctrl.config, step), net,
                           sample_id=("control", step))
        if k == 1 or (k - 1) % tso_every == 0:
            cap = ctrl.generate_capability_message(
                target_controller_id=f"tso_zone_{snapshot['hv'].zone}", measurement=meas)
            caps.append(dict(step=step, q_min=np.asarray(cap.q_min_mvar, float).tolist(),
                             q_max=np.asarray(cap.q_max_mvar, float).tolist()))
        if hasattr(ctrl, "apply_qw_reset"):
            ctrl.apply_qw_reset(meas)
        out = ctrl.step(meas, sim_time_s=t_s)
        writes = writes_from_dso(ctrl.config, out.u_new)
        if freeze_taps:
            writes = dataclasses.replace(writes, tap_3w={})
        plant.apply_u(writes)
        try:
            plant.advance(cfg.dt_s)
        except Exception as exc:          # a non-convergent PF is an outcome
            pf_fail = f"{type(exc).__name__}: {exc}"
            break
        rows.append(_row(net, ctrl, trafos, inner, step, t_s, q_set, out))
        if verbose and k % 15 == 0:
            e = np.max(np.abs(np.asarray(rows[-1]["q_iface"]) - q_set))
            print(f"  [{snapshot['sts_id']}] t+{k * cfg.dt_s:5.0f} s  e_Q {e:7.2f} Mvar  "
                  f"taps {rows[-1]['taps']}")
    c = ctrl.config
    out = dict(sts_id=snapshot["sts_id"], step0=step0, dq_mvar=dq.tolist(),
               dt_s=float(cfg.dt_s), tso_period_s=float(cfg.tso_period_s),
               v_set=np.asarray(c.v_setpoints_pu, dtype=float).tolist(),
               v_band=(float(c.v_min_pu), float(c.v_max_pu)),
               q_base=q_base.tolist(), q_set=q_set.tolist(), rows=rows, caps=caps,
               freeze_taps=bool(freeze_taps), boundary_shift_pu=list(boundary_shift_pu),
               gamma_oltc_q=float(c.gamma_oltc_q),
               pf_fail=pf_fail, wall_s=time.perf_counter() - t0)
    if keep_state:
        out["state"] = dict(net=net, controller=ctrl, step=int(rows[-1]["step"]),
                            time_s=float(rows[-1]["time_s"]))
    return out


def e_q(result: Dict[str, Any], at_s: float) -> float:
    """eq:case_sts:tracking at ``at_s`` after the request (nan if not reached)."""
    t_req = result["rows"][0]["time_s"]
    for r in result["rows"]:
        if r["time_s"] - t_req >= at_s - 1e-6:
            return float(np.max(np.abs(np.asarray(r["q_iface"]) - np.asarray(result["q_set"]))))
    return float("nan")


# =============================================================================
#  Smoke test (H0): capture, reproduction, zero request, one common request
# =============================================================================

def _smoke_config(minutes: int) -> MultiTSOConfig:
    from experiments.ch_11_case2_multisystem import variants as _v
    return _v.resolved("O3", minutes)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sts", default="DSO_2")
    ap.add_argument("--anchor-min", type=float, default=30.0)
    ap.add_argument("--horizon-min", type=float, default=30.0)
    ap.add_argument("--eta", type=float, default=20.0, help="Mvar per interface")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reuse", action="store_true", help="load op.pkl if present")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    op_path = a.out / "op.pkl"
    t0 = time.perf_counter()
    if a.reuse and op_path.exists():
        snap = load_op(op_path)
    else:
        snap = capture_op(_smoke_config(int(a.anchor_min) + 1), a.sts, 60.0 * a.anchor_min)
        save_op(snap, op_path)
    print(f"[capture] {a.sts} at step {snap['step']} ({snap['time_s'] / 60:.1f} min), "
          f"{time.perf_counter() - t0:.0f} s")
    net_iso = isolate(snap)
    make_plant(net_iso, snap["config"]).advance()
    print("[reproduction]", reproduction_check(snap, net_iso))
    n = len(snap["hv"].coupling_trafo_indices)
    res = {}
    for name, dq in (("zero", np.zeros(n)), ("common_up", np.full(n, a.eta)),
                     ("common_dn", np.full(n, -a.eta))):
        from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
        r = run_request(snap, dq, horizon_s=60.0 * a.horizon_min, verbose=True)
        res[name] = r
        m = request_metrics(r)
        print(f"[{name}] {m['outcome']}  e_Q(180 s) {m['e_q_parent']:.2f}  e_Q(end) "
              f"{m['e_q_end']:.2f} Mvar  dQ_del {np.round(m['dq_del'], 1)}  f_V {1e3 * m['f_v']:.2f} mpu  "
              f"margin {1e3 * m['v_margin_min']:.1f} mpu  taps {m['tap_ops']}  "
              f"wind {m['winding_loading_max']:.0f} %  wall {r['wall_s']:.1f} s")
        print(f"         CAIR0 min {np.round(m['cair0_min'], 1)} max {np.round(m['cair0_max'], 1)}"
              f"  q_base {np.round(r['q_base'], 1)}")
    with open(a.out / "smoke.pkl", "wb") as fh:
        pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
