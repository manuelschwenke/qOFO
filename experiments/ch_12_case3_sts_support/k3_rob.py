"""K3-ROB: does the STS controller's parameterisation hold when the sensitivities H change?

Design: docs/architecture/2026-11-15_ch11_k3_rob_wgt_design.md (Z:\\Python_Projekte\\qOFO), sections 4 and 7.
STS DSO_2, weights of paramset v5 unchanged (loop-gain target 1.40 of the STS layer).

Two cases are kept apart:
* U (updated model): a known switching event; the controller is rebuilt at the post-event state with its
  weights unchanged (route A of ``sts_variants``), with (``Uk``) or without (``U``) the loop-gain cap 1.40.
* S (stale model): the controller keeps the model it was built with at the anchor.  In the idealised,
  unconstrained, continuous loop (eq:param:weights:recurrence) the inputs then iterate with
  ``M = G_w^-1 H0^T G H_true`` (IBG columns, interface-Q and voltage rows); ``rho_s = max |1 - lambda(M)|``
  over the non-zero eigenvalues decides contraction, equivalently ``psi_s = max |lambda|^2 / Re lambda < 2``
  with no ``Re lambda < 0``.  ``psi_s`` is the effective loop gain under mismatch (``lambda_max(B)`` for a
  matched model); ``rho_s`` itself sits near 1 in every case, because near-identical IBG columns give slow
  modes.  ``gamma_eff = max Re lambda(M) / lambda_max(B0)`` is comparable with a uniform model gain
  (tolerance 2 / 1.40 in that idealisation).

Events: every STS line out (``swp2_variants.ROB``), every coupler out (the SWP2 unit-rating variants,
U only in closed loop: a lost interface row cannot be tracked), coupler taps at four positions, the model of
one anchor against the plant at another, and the transmission system's strength: the STS embedded in the
full benchmark net (TS machines PV, distributed slack, TS controls held, the other IBGs at their captured Q),
as captured, with G3 out, and with each N-1 transmission line out.  The STS controller's own local model
always assumes a stiff boundary (``build_dso_local_net``, boundary "slack"), so the embedded events are S only.

  Layer A (analysis, no closed loop):
    python -m experiments.ch_12_case3_sts_support.k3_rob --layer A --ops <0004>/ops.json --jobs 6 --tag T
  Layer B (closed loop at W6, W2; tap and TS-line events selected from Layer A):
    python -m experiments.ch_12_case3_sts_support.k3_rob --layer B --ops <0004>/ops.json --layer-a <run> --jobs 30 --tag T
  Tables of a run:
    python -m experiments.ch_12_case3_sts_support.k3_rob --table <run dir>

Author: Manuel Schwenke / Claude Code (2026-11-15)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import csv
import dataclasses
import json
import pickle
import socket
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

TARGET = "ch:case_sts (planned section: controller parameters, H-robustness)"
FEEDS = ["fig:case_sts:robustness (planned)"]
WINDOWS_A = ("W1", "W2", "W3", "W4", "W5", "W6")
WINDOWS_B = ("W6", "W2")
#: thesis transformer out -> SWP2 variant that keeps the other two (unit rating)
COUPLER_OUT = {1: "T23_U", 2: "T13_U", 3: "T12_U"}
#: tap events: (label, position rule); "m4"/"p4" relative to the anchor tap, "min"/"max" the range ends
TAP_EVENTS = ("min", "m4", "p4", "max")
SETTLE_S = 1800.0
HOLD_S = 1800.0
HORIZON_S = 3600.0
#: common request after the hold: this total change, split equally between the couplers in service
REQ_TOTAL_MVAR = 30.0
N_TAP_B = 2
LAMBDA_ZERO_REL = 1e-6
CYCLE_WINDOW_S = 600.0
CYCLE_ALT = 0.8
CYCLE_AMP_MVAR = 0.5
DQ_PRIMARY_MVAR = 10.0
#: Newton iterations of the analysis power flows (the plant uses 50 as well)
PF_MAX_ITER = 50

_SNAP: Dict[str, Any] = {}


# =============================================================================
#  Helpers
# =============================================================================

def _snapshot(path: str):
    from experiments.ch_12_case3_sts_support.sts_boundary import load_op
    if path not in _SNAP:
        _SNAP[path] = load_op(Path(path))
    return _SNAP[path]


def _seed(snap, window: str) -> int:
    from experiments.ch_12_case3_sts_support.k3_swp2_real import _seed as s
    return s(snap, window)


def prepared_ref(snap: Dict[str, Any], zones: Dict[int, int], seed: int) -> Dict[str, Any]:
    """The reference as in K3-SWP2 Layer B: isolated at the anchor, controller rebuilt (cap 1.40)."""
    from experiments.ch_12_case3_sts_support import k3_swp2_real as kb
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    return kb.prepare(snap, v2.apply(snap, "ref", zones), noise_seed=seed)


def _advance(net, cfg, distributed: bool = False) -> None:
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    sb.make_plant(net, cfg, distributed_slack=distributed).advance()


def _flows(net, trafos: Sequence[int]) -> List[float]:
    return [float(net.res_trafo3w.at[int(t), "q_hv_mvar"]) for t in trafos]


def _vext(net, buses: Sequence[int]) -> Tuple[float, float]:
    v = net.res_bus.loc[list(buses), "vm_pu"].astype(float)
    return float(v.min()), float(v.max())


def ts_line_catalogue(net) -> List[int]:
    """Transmission lines whose outage keeps the 345 kV network connected (the rule of
    ``ch_11_case2_multisystem.mc.run_mc.enumerate_elements``, on the captured net)."""
    import networkx as nx
    import pandapower.topology as top
    tn_buses = {int(b) for b in net.bus.index
                if float(net.bus.at[b, "vn_kv"]) >= 200.0 and bool(net.bus.at[b, "in_service"])}
    tn_lines = sorted(int(li) for li in net.line.index
                      if bool(net.line.at[li, "in_service"])
                      and int(net.line.at[li, "from_bus"]) in tn_buses
                      and int(net.line.at[li, "to_bus"]) in tn_buses)
    g_tn = top.create_nxgraph(net, multi=True, include_trafo3ws=False).subgraph(tn_buses).copy()
    out = []
    for li in tn_lines:
        g = g_tn.copy()
        fb, tb = int(net.line.at[li, "from_bus"]), int(net.line.at[li, "to_bus"])
        for key in [k for k in g[fb][tb] if k == ("line", li)]:
            g.remove_edge(fb, tb, key)
        if nx.number_connected_components(g) == 1:
            out.append(li)
    return out


def _gen_index(net, prefix: str) -> int:
    hits = [int(g) for g in net.gen.index if str(net.gen.at[g, "name"]).startswith(prefix)]
    if len(hits) != 1:
        raise ValueError(f"machine {prefix!r} found {len(hits)} times")
    return hits[0]


def embedded_net(snap: Dict[str, Any], sts_net, hv):
    """The captured full benchmark net with the selected STS in the state of its isolated plant net
    ``sts_net``: the STS's IBG rows of ``net.sgen`` and its coupler taps copied, its plant-side IBG loops
    taken from ``sts_net``; every other plant-side IBG loop is dropped (those units hold their captured Q);
    the slack machine's Q limit stays.  TS machines are PV (AVR), TS taps and banks held."""
    net = copy.deepcopy(snap["net"])
    s = [int(x) for x in hv.sgen_indices]
    for col in net.sgen.columns:
        if col in sts_net.sgen.columns:
            net.sgen.loc[s, col] = sts_net.sgen.loc[s, col].values
    t = [int(x) for x in hv.coupling_trafo_indices]
    net.trafo3w.loc[t, "tap_pos"] = sts_net.trafo3w.loc[t, "tap_pos"].values
    keep = []
    for i, o in net.controller["object"].items():
        sg = getattr(o, "sgen_idx", None)
        if sg is None or int(sg) in s:
            keep.append(i)
    net.controller = net.controller.loc[keep].copy()
    own = {int(o.sgen_idx): o for o in sts_net.controller["object"]
           if getattr(o, "sgen_idx", None) is not None}
    for i, o in net.controller["object"].items():
        sg = getattr(o, "sgen_idx", None)
        if sg is not None:
            net.controller.at[i, "object"] = copy.deepcopy(own[int(sg)])
    return net


# =============================================================================
#  Sensitivity blocks and loop gains
# =============================================================================

def blocks(ctrl) -> Dict[str, Any]:
    """Objective rows (interface Q, then monitored voltages) and IBG columns of the controller's H, with
    the row weights G and the IBG movement weights G_w, as ``sts_variants.loop_gain`` uses them."""
    h, gv = ctrl.objective_curvature_inputs()
    gw, _ = ctrl._get_per_variable_weights()
    if gw is None:
        gw = np.broadcast_to(np.asarray(ctrl.params.g_w, float), (h.shape[1],))
    c = ctrl.config
    n = len(c.der_indices)
    rows = [f"q{int(t)}" for t in c.interface_trafo_indices] + [f"v{int(b)}" for b in c.voltage_bus_indices]
    if h.shape[0] != len(rows):
        raise RuntimeError(f"objective rows {h.shape[0]} != {len(rows)}")
    return dict(H=np.asarray(h[:, :n], float), gv=np.asarray(gv, float), gw=np.asarray(gw, float)[:n].copy(),
                rows=rows, der=[int(s) for s in c.der_indices])


def blocks_at(ctrl, net, hv, cfg, *, local: bool, distributed: bool = False) -> Dict[str, Any]:
    """:func:`blocks` of H evaluated at ``net`` by the controller's own code, on a copy.
    ``local``: the local model a rebuild at ``net`` gives (``build_dso_local_net``, stiff boundary);
    otherwise ``JacobianSensitivities`` on ``net`` itself (the embedded net: the TS included).
    Out-of-service lines leave the current constraint rows (not objective rows)."""
    import pandapower as pp
    from sensitivity.jacobian import JacobianSensitivities
    from sensitivity.network_reduction import build_dso_local_net
    c = copy.deepcopy(ctrl)
    lines = [int(li) for li in c.config.current_line_indices]
    keep = [li for li in lines if bool(net.line.at[li, "in_service"])]
    if keep != lines:
        mx = c.config.current_line_max_i_ka
        c.config = dataclasses.replace(
            c.config, current_line_indices=keep,
            current_line_max_i_ka=None if mx is None else [float(mx[lines.index(li)]) for li in keep])
    if local:
        sens = JacobianSensitivities(build_dso_local_net(net, hv).net)
    else:
        n = copy.deepcopy(net)
        pp.runpp(n, calculate_voltage_angles=True, distributed_slack=distributed,
                 enforce_q_lims=cfg.enforce_q_lims_plant, init="results",
                 max_iteration=PF_MAX_ITER)
        sens = JacobianSensitivities(n)
    c.sensitivities = sens
    c.invalidate_sensitivity_cache()
    return blocks(c)


def gain_matched(b: Dict[str, Any]) -> float:
    """lambda_max(B) of a model with itself: G_w^-1/2 H^T G H G_w^-1/2."""
    s = 1.0 / np.sqrt(b["gw"])
    m = (b["H"] * s).T @ ((b["H"] * s) * b["gv"][:, None])
    return float(np.max(np.linalg.eigvalsh(0.5 * (m + m.T))))


def align(b0: Dict[str, Any], bt: Dict[str, Any]) -> Tuple[np.ndarray, List[str]]:
    """H_true in the row order of the model; a row the plant no longer has (lost interface) is zero."""
    if list(bt["der"]) != list(b0["der"]):
        raise ValueError("IBG columns differ")
    idx = {k: i for i, k in enumerate(bt["rows"])}
    ht = np.zeros_like(b0["H"])
    missing = []
    for i, k in enumerate(b0["rows"]):
        if k in idx:
            ht[i] = bt["H"][idx[k]]
        else:
            missing.append(k)
    return ht, missing


def mismatch(b0: Dict[str, Any], ht: np.ndarray) -> Dict[str, Any]:
    """Stale model ``b0`` acting on a plant with sensitivities ``ht`` (rows aligned)."""
    m = ((b0["H"].T * b0["gv"]) @ ht) / b0["gw"][:, None]
    lam = np.linalg.eigvals(m)
    lam0 = gain_matched(b0)
    tol = LAMBDA_ZERO_REL * lam0
    nz = lam[np.abs(lam) > tol]
    rho = float(np.max(np.abs(1.0 - nz))) if nz.size else 0.0
    min_re = float(np.min(nz.real)) if nz.size else 0.0
    max_re = float(np.max(nz.real)) if nz.size else 0.0
    pos = nz[nz.real > tol]
    psi = float(np.max(np.abs(pos) ** 2 / pos.real)) if pos.size else 0.0
    if nz.size and min_re < -tol:
        cls = "no_descent"
    elif psi >= 2.0:
        cls = "oscillatory"
    else:
        cls = "contracts"
    dh = float(np.linalg.norm(ht - b0["H"]) / np.linalg.norm(b0["H"]))
    order = np.argsort(-np.abs(lam))
    return dict(psi_s=psi, rho_s=rho, class_s=cls, gamma_eff=max_re / lam0, lam_min_re=min_re, lam_max_re=max_re,
                lam_max_abs_im=float(np.max(np.abs(nz.imag))) if nz.size else 0.0,
                n_zero=int(lam.size - nz.size), lambda_model=lam0, dh_rel=dh,
                eig=[[float(lam[i].real), float(lam[i].imag)] for i in order])


def sigma_min_j(net, cfg, *, distributed: bool = False) -> Optional[float]:
    """Smallest singular value of the power-flow Jacobian at ``net`` (plant controls not run)."""
    import pandapower as pp
    n = copy.deepcopy(net)
    try:
        pp.runpp(n, calculate_voltage_angles=True, distributed_slack=distributed,
                 enforce_q_lims=cfg.enforce_q_lims_plant, init="results",
                 max_iteration=PF_MAX_ITER)
        j = n._ppc["internal"]["J"]
        j = j.toarray() if hasattr(j, "toarray") else np.asarray(j)
        return float(np.linalg.svd(j, compute_uv=False)[-1])
    except Exception:                       # diagnostic only
        return None


def primary_dvdq(net, cfg, prim: Sequence[int], *, distributed: bool) -> List[Optional[float]]:
    """Self-sensitivity |V| per injected Q at each coupler primary (pu per 100 Mvar), by a
    +DQ_PRIMARY_MVAR injection; zero behind an ideal source."""
    import pandapower as pp
    out: List[Optional[float]] = []
    try:
        n0 = copy.deepcopy(net)
        pp.runpp(n0, calculate_voltage_angles=True, distributed_slack=distributed,
                 enforce_q_lims=cfg.enforce_q_lims_plant, init="results",
                 max_iteration=PF_MAX_ITER)
        for b in prim:
            n = copy.deepcopy(n0)
            pp.create_sgen(n, bus=int(b), p_mw=0.0, q_mvar=DQ_PRIMARY_MVAR, name="k3_rob_probe")
            pp.runpp(n, calculate_voltage_angles=True, distributed_slack=distributed,
                     enforce_q_lims=cfg.enforce_q_lims_plant, init="results",
                 max_iteration=PF_MAX_ITER)
            dv = float(n.res_bus.at[int(b), "vm_pu"] - n0.res_bus.at[int(b), "vm_pu"])
            out.append(dv / DQ_PRIMARY_MVAR * 100.0)
    except Exception:
        out = [None] * len(prim)
    return out


def _cair(ctrl, net, step: int) -> Optional[Dict[str, List[float]]]:
    """CAIR the controller declares at ``net`` (noise-free measurement)."""
    from core.measurement import measure_zone_dso
    try:
        c = copy.deepcopy(ctrl)
        meas = measure_zone_dso(net, c.config, int(step))
        cap = c.generate_capability_message(target_controller_id="tso_zone_k3_rob", measurement=meas)
        return dict(trafos=[int(t) for t in c.config.interface_trafo_indices],
                    dmin=np.asarray(cap.q_min_mvar, float).tolist(), dmax=np.asarray(cap.q_max_mvar, float).tolist())
    except Exception as exc:                # recorded, not fatal
        return dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")


def _ser(b: Dict[str, Any]) -> Dict[str, Any]:
    return dict(H=b["H"].tolist(), gv=b["gv"].tolist(), gw=b["gw"].tolist(), rows=b["rows"], der=b["der"])


def _deser(d: Dict[str, Any]) -> Dict[str, Any]:
    return dict(H=np.asarray(d["H"], float), gv=np.asarray(d["gv"], float), gw=np.asarray(d["gw"], float),
                rows=list(d["rows"]), der=list(d["der"]))


# =============================================================================
#  Events
# =============================================================================

def tap_position(rule: str, anchor: int, tmin: int, tmax: int) -> int:
    return dict(min=tmin, m4=max(tmin, anchor - 4), p4=min(tmax, anchor + 4), max=tmax)[rule]


def hv_without_line(hv, line: int):
    return dataclasses.replace(hv, line_indices=tuple(x for x in hv.line_indices if int(x) != int(line)))


def event_list_a(ts_lines: Sequence[int]) -> List[Dict[str, Any]]:
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    ev: List[Dict[str, Any]] = [dict(event="none", kind="none")]
    ev.append(dict(event="none_direct", kind="method"))
    ev += [dict(event=f"L{li}", kind="line", line=li) for li, _, _ in v2.ROB_LINES]
    ev += [dict(event=f"T{k}out", kind="coupler", transformer=k, variant=v) for k, v in COUPLER_OUT.items()]
    ev += [dict(event=f"tap{k}_{r}", kind="tap", transformer=k, rule=r) for k in (1, 2, 3) for r in TAP_EVENTS]
    ev += [dict(event="ts_none", kind="ts"), dict(event="G3out", kind="ts", gen="G3_")]
    ev += [dict(event=f"tsl{li}", kind="ts", ts_line=int(li)) for li in ts_lines]
    return ev


def _post_event(ev: Dict[str, Any], snap, ref, zones, cfg):
    """(post-event net, hv of the post-event STS, distributed?, pre-event flows, edited full net or None)."""
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    net0, hv0 = ref["net"], ref["hv"]
    t0 = [int(t) for t in hv0.coupling_trafo_indices]
    k = ev["kind"]
    if k in ("none", "method"):
        return copy.deepcopy(net0), hv0, False, _flows(net0, t0), None
    if k == "line":
        net = copy.deepcopy(net0)
        net.line.at[int(ev["line"]), "in_service"] = False
        _advance(net, cfg)
        return net, hv_without_line(hv0, ev["line"]), False, _flows(net0, t0), None
    if k == "coupler":
        var = v2.apply(snap, ev["variant"], zones)
        hv = var["hv"]
        out = [t for t in t0 if t not in [int(x) for x in hv.coupling_trafo_indices]]
        net = copy.deepcopy(net0)
        net.trafo3w.loc[out, "in_service"] = False
        _advance(net, cfg)
        return net, hv, False, _flows(net0, [int(x) for x in hv.coupling_trafo_indices]), var["net"]
    if k == "tap":
        net = copy.deepcopy(net0)
        t = t0[int(ev["transformer"]) - 1]
        pos = tap_position(ev["rule"], int(net.trafo3w.at[t, "tap_pos"]), int(net.trafo3w.at[t, "tap_min"]),
                           int(net.trafo3w.at[t, "tap_max"]))
        net.trafo3w.at[t, "tap_pos"] = pos
        ev["tap_pos"] = pos
        _advance(net, cfg)
        return net, hv0, False, _flows(net0, t0), None
    if k == "ts":
        full = embedded_net(snap, net0, hv0)
        _advance(full, cfg, distributed=bool(cfg.distributed_slack))
        q_pre = _flows(full, t0)
        if "gen" in ev:
            full.gen.at[_gen_index(full, ev["gen"]), "in_service"] = False
        if "ts_line" in ev:
            full.line.at[int(ev["ts_line"]), "in_service"] = False
        if "gen" in ev or "ts_line" in ev:
            _advance(full, cfg, distributed=bool(cfg.distributed_slack))
        return full, hv0, bool(cfg.distributed_slack), q_pre, None
    raise ValueError(k)


def _layer_a_event(ev, snap, ref, zones, cfg, b0, seed, with_cair: bool) -> Dict[str, Any]:
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    ctrl0, hv0 = ref["controller"], ref["hv"]
    rec = dict(ev)
    t_start = time.perf_counter()
    try:
        net, hv, dist, q_pre, net_full_var = _post_event(rec, snap, ref, zones, cfg)
        mon = [int(b) for b in ctrl0.config.voltage_bus_indices]
        rec["v_min"], rec["v_max"] = _vext(net, mon)
        rec["q_pre"] = q_pre
        rec["q_post"] = _flows(net, [int(t) for t in hv.coupling_trafo_indices])
        k = rec["kind"]
        if k == "none":
            bt = b0
        elif k == "method":
            bt = blocks_at(ctrl0, net, hv, cfg, local=False)
        elif k in ("line", "coupler"):
            if with_cair:
                rec["cair_stale"] = _cair(ctrl0, net, int(ref["step"]) + 1)
            try:
                ctrl_u = sv.build_sts_controller(net, net_full_var if net_full_var is not None else snap["net"],
                                                 hv, cfg, ctrl0, noise_seed=seed)
                lg = sv.loop_gain(ctrl_u)
                rec.update(lambda_u=lg["lambda_ibg"], lambda_u_all=lg["lambda_all"],
                           kappa_u=max(1.0, lg["lambda_ibg"] / sv.lambda_cap()))
                bt = blocks(ctrl_u)
                rec["h_true_method"] = "rebuilt local model"
                if with_cair:
                    rec["cair_updated"] = _cair(ctrl_u, net, int(ref["step"]) + 1)
            except Exception as exc:  # noqa: BLE001 -- e.g. a split STS the local-model builder cannot represent
                if k != "line":
                    raise
                rec["u_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                bt = blocks_at(ctrl0, net, hv, cfg, local=False)
                rec["h_true_method"] = "plant Jacobian (local model failed)"
        elif k == "tap":
            bt = blocks_at(ctrl0, net, hv, cfg, local=True)
            rec["h_true_method"] = "local model at the post-event net"
        else:                                            # ts: the embedded net, TS included
            bt = blocks_at(ctrl0, net, hv, cfg, local=False, distributed=dist)
            rec["h_true_method"] = "full-net Jacobian (TS included)"
            prim = [int(net.trafo3w.at[int(t), "hv_bus"]) for t in hv.coupling_trafo_indices]
            rec["dvdq_primary"] = primary_dvdq(net, cfg, prim, distributed=dist)
        ht, missing = align(b0, bt)
        rec.update(mismatch(b0, ht), missing_rows=missing, lambda_true=gain_matched(bt))
        rec["sigma_min_j"] = sigma_min_j(net, cfg, distributed=dist)
        rec["status"] = "done"
    except Exception as exc:  # noqa: BLE001 -- an event that cannot be evaluated is an outcome
        rec.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    rec["wall_s"] = time.perf_counter() - t_start
    return rec


def layer_a_task(window: str, path: str, zones: Dict[int, int], ts_lines: Sequence[int], out: str,
                 events: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    import warnings
    warnings.filterwarnings("ignore")
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    t0 = time.perf_counter()
    snap = _snapshot(path)
    cfg = snap["config"]
    seed = _seed(snap, window)
    rec: Dict[str, Any] = dict(window=window, noise_seed=seed)
    try:
        ref = prepared_ref(snap, zones, seed)
        b0 = blocks(ref["controller"])
        lg = sv.loop_gain(ref["controller"])
        rec.update(ref_loop_gain=ref["loop_gain"], lambda_ref=lg["lambda_ibg"], lambda_ref_blocks=gain_matched(b0),
                   b0=_ser(b0), trafos=[int(t) for t in ref["hv"].coupling_trafo_indices],
                   taps_anchor=[int(ref["net"].trafo3w.at[int(t), "tap_pos"]) for t in ref["hv"].coupling_trafo_indices],
                   gens_in_service=[str(n) for n in snap["net"].gen.loc[snap["net"].gen.in_service, "name"]])
        evs = [e for e in event_list_a(ts_lines) if events is None or e["event"] in events]
        with_cair = window in WINDOWS_B
        rec["events"] = [_layer_a_event(e, snap, ref, zones, cfg, b0, seed, with_cair) for e in evs]
        rec["status"] = "done"
    except Exception as exc:  # noqa: BLE001
        rec.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    rec["wall_s"] = time.perf_counter() - t0
    (Path(out) / "layer_a").mkdir(parents=True, exist_ok=True)
    (Path(out) / "layer_a" / f"{window}.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    n_ok = sum(1 for e in rec.get("events", []) if e.get("status") == "done")
    return dict(window=window, status=rec["status"], n_events=len(rec.get("events", [])), n_ok=n_ok,
                wall_s=rec["wall_s"], error=rec.get("error"))


# =============================================================================
#  Layer B: closed loop
# =============================================================================

def classify(res: Dict[str, Any], *, tol_mvar: float = 1.0) -> Dict[str, Any]:
    """Outcome of one closed-loop segment: non_convergent / cycle (period-2 alternation of the interface
    flow over the last CYCLE_WINDOW_S) / not_settled / tracked / shortfall, plus the metrics_sts set."""
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    rows = res["rows"]
    q_set = np.asarray(res["q_set"], float)
    t = np.array([r["time_s"] for r in rows]) - rows[0]["time_s"]
    q = np.array([r["q_iface"] for r in rows], float)
    win = t >= t[-1] - CYCLE_WINDOW_S
    alt, amp = 0.0, 0.0
    if win.sum() >= 4:
        qw = q[win]
        j = int(np.argmax(np.ptp(qw, axis=0)))
        d = np.diff(qw[:, j])
        amp = float(np.ptp(qw[:, j]))
        sig = np.abs(d) > 0.1 * max(CYCLE_AMP_MVAR, 1e-9)
        pairs = [(a, b) for a, b, sa, sb_ in zip(d[:-1], d[1:], sig[:-1], sig[1:]) if sa and sb_]
        alt = float(np.mean([np.sign(a) != np.sign(b) for a, b in pairs])) if len(pairs) >= 5 else 0.0
    e_end = float(np.max(np.abs(q[-1] - q_set)))
    try:
        m = request_metrics(res)
    except Exception as exc:  # noqa: BLE001
        m = dict(outcome="metrics_failed", error=str(exc)[:200], settled=False)
    cycle = alt >= CYCLE_ALT and amp >= CYCLE_AMP_MVAR
    if res.get("pf_fail"):
        cls = "non_convergent"
    elif cycle:
        cls = "cycle"
    elif not m.get("settled"):
        cls = "not_settled"
    elif e_end <= tol_mvar:
        cls = "tracked"
    else:
        cls = "shortfall"
    taps = np.array([r["taps"] for r in rows])
    return dict(cls=cls, e_end=e_end, cycle_alt=alt, cycle_amp=amp,
                e_max=float(np.max(np.abs(q - q_set))),
                tap_ops_window=int(np.sum(np.abs(np.diff(taps[win], axis=0)))) if win.sum() > 1 else 0,
                outcome=m.get("outcome"), settled=m.get("settled"), f_v=m.get("f_v"),
                v_margin_min=m.get("v_margin_min"), tap_ops=m.get("tap_ops"),
                line_loading_max=m.get("line_loading_max"), winding_loading_max=m.get("winding_loading_max"),
                admissible=m.get("admissible"), wall_s=m.get("wall_s"))


def _traj(res: Dict[str, Any]) -> Dict[str, Any]:
    rows = res["rows"]
    return dict(t=[r["time_s"] - rows[0]["time_s"] for r in rows], q=[r["q_iface"] for r in rows],
                taps=[r["taps"] for r in rows], der_q=[r["der_q"] for r in rows],
                v_min=[float(min(r["vm_mon"])) for r in rows], v_max=[float(max(r["vm_mon"])) for r in rows],
                q_set=res["q_set"])


def case_list(windows: Sequence[str], taps: Sequence[str], ts_line: Optional[int]) -> List[Dict[str, Any]]:
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    cases: List[Dict[str, Any]] = []
    for w in windows:
        cases.append(dict(window=w, event="none", kind="none", mode="S"))
        for li, _, _ in v2.ROB_LINES:
            for m in ("S", "U", "Uk"):
                cases.append(dict(window=w, event=f"L{li}", kind="line", line=li, mode=m))
        for k, var in COUPLER_OUT.items():
            for m in ("U", "Uk"):
                cases.append(dict(window=w, event=f"T{k}out", kind="coupler", transformer=k, variant=var, mode=m))
        for e in taps:
            k, r = int(e[3]), e.split("_")[1]
            cases.append(dict(window=w, event=e, kind="tap", transformer=k, rule=r, mode="S"))
        cases.append(dict(window=w, event="ts_none", kind="ts", mode="S"))
        cases.append(dict(window=w, event="G3out", kind="ts", gen="G3_", mode="S"))
        if ts_line is not None:
            cases.append(dict(window=w, event=f"tsl{ts_line}", kind="ts", ts_line=int(ts_line), mode="S"))
    return cases


def _ckey(c: Dict[str, Any]) -> str:
    return f"{c['window']}__{c['event']}__{c['mode']}"


def settle_task(window: str, path: str, zones: Dict[int, int], out: str) -> Dict[str, Any]:
    """The reference settled at the anchor (30-min zero request), as the ref settle of K3-SWP2 Layer B."""
    import warnings
    warnings.filterwarnings("ignore")
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    t0 = time.perf_counter()
    snap = _snapshot(path)
    seed = _seed(snap, window)
    rec: Dict[str, Any] = dict(window=window, noise_seed=seed)
    try:
        ref = prepared_ref(snap, zones, seed)
        rec.update(ref["loop_gain"])
        settled, res = sv.settle(ref, noise_seed=seed, horizon_s=SETTLE_S)
        if settled is None:
            rec.update(status="settle_pf_fail", error=res["pf_fail"])
        else:
            p = Path(out) / "settled" / f"{window}.pkl"
            p.parent.mkdir(parents=True, exist_ok=True)
            sb.save_op(settled, p)
            rec.update(status="settled", settled_path=str(p), q_settled=res["rows"][-1]["q_iface"],
                       taps_settled=res["rows"][-1]["taps"])
    except Exception as exc:  # noqa: BLE001
        rec.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    rec["wall_s"] = time.perf_counter() - t0
    (Path(out) / "settle").mkdir(parents=True, exist_ok=True)
    (Path(out) / "settle" / f"{window}.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    return rec


def build_case(case: Dict[str, Any], base: Dict[str, Any], snap: Dict[str, Any], zones: Dict[int, int],
               seed: int) -> Tuple[Dict[str, Any], List[float], Dict[str, Any]]:
    """(case snapshot, setpoint base = pre-event flows, info) from the settled reference ``base``."""
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    cfg = base["config"]
    ev = dict(case)
    net, hv, dist, q_pre, net_full_var = _post_event(ev, snap, base, zones, cfg)
    info: Dict[str, Any] = dict(tap_pos=ev.get("tap_pos"))
    if case["mode"] == "S":
        ctrl = copy.deepcopy(base["controller"])
        hv_c = base["hv"]
    else:
        ctrl = sv.build_sts_controller(net, net_full_var if net_full_var is not None else snap["net"], hv, cfg,
                                       base["controller"], noise_seed=seed)
        gain = sv.cap_loop_gain(ctrl, float("inf") if case["mode"] == "U" else sv.lambda_cap())
        info["loop_gain"] = gain
        hv_c = hv
    if case["kind"] == "coupler" and case["mode"] == "S":
        raise ValueError("a lost interface is not run with the stale model (analysis only)")
    case_snap = dict(base, net=net, controller=ctrl, hv=hv_c, isolated=True, distributed_slack=dist,
                     k3_rob_case=_ckey(case))
    info.update(v_post=list(_vext(net, [int(b) for b in ctrl.config.voltage_bus_indices])),
                q_post=_flows(net, [int(t) for t in hv_c.coupling_trafo_indices]))
    return case_snap, q_pre, info


def case_task(case: Dict[str, Any], ops_path: str, zones: Dict[int, int], out: str) -> Dict[str, Any]:
    import warnings
    warnings.filterwarnings("ignore")
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    t0 = time.perf_counter()
    snap = _snapshot(ops_path)
    seed = _seed(snap, case["window"])
    rec: Dict[str, Any] = dict(case, noise_seed=seed)
    try:
        base = _snapshot(str(Path(out) / "settled" / f"{case['window']}.pkl"))
        cs, q_pre, info = build_case(case, base, snap, zones, seed)
        rec.update(info=info, q_pre=q_pre)
        n = len(cs["hv"].coupling_trafo_indices)
        hold = sb.run_request(cs, np.zeros(n), horizon_s=HOLD_S, noise_seed=seed, keep_state=True,
                              q_set_base_mvar=q_pre)
        st = hold.pop("state")
        rec["hold"] = dict(classify(hold), traj=_traj(hold), pf_fail=hold["pf_fail"])
        if not hold["pf_fail"]:
            held = dict(cs, net=st["net"], controller=st["controller"], step=st["step"], time_s=st["time_s"])
            for name, sign in (("req+", 1.0), ("req-", -1.0)):
                r = sb.run_request(held, np.full(n, sign * REQ_TOTAL_MVAR / n), horizon_s=HORIZON_S,
                                   noise_seed=seed, q_set_base_mvar=q_pre)
                rec[name] = dict(classify(r), traj=_traj(r), pf_fail=r["pf_fail"])
        rec["status"] = "done"
    except Exception as exc:  # noqa: BLE001 -- a case that cannot be built or run is an outcome
        rec.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    rec["wall_s"] = time.perf_counter() - t0
    (Path(out) / "cases").mkdir(parents=True, exist_ok=True)
    (Path(out) / "cases" / f"{_ckey(case)}.json").write_text(json.dumps(rec, default=float), encoding="utf-8")
    return dict(key=_ckey(case), status=rec["status"], wall_s=rec["wall_s"], error=rec.get("error"),
                cls="/".join(rec[s]["cls"] for s in ("hold", "req+", "req-") if s in rec))


# =============================================================================
#  Selection, tables
# =============================================================================

def select_from_layer_a(run: Path, windows: Sequence[str] = WINDOWS_B) -> Dict[str, Any]:
    """The N_TAP_B tap events and the TS line with the largest effective loop gain psi_s at the Layer B
    windows (a lost descent direction ranks first)."""
    best: Dict[str, float] = {}
    for w in windows:
        d = json.loads((run / "layer_a" / f"{w}.json").read_text("utf-8"))
        for e in d.get("events", []):
            if e.get("status") == "done" and e["kind"] in ("tap", "ts") and e["event"].startswith(("tap", "tsl")):
                score = float("inf") if e.get("class_s") == "no_descent" else float(e["psi_s"])
                best[e["event"]] = max(best.get(e["event"], -1.0), score)
    taps = sorted((k for k in best if k.startswith("tap")), key=lambda k: -best[k])[:N_TAP_B]
    tsl = sorted((k for k in best if k.startswith("tsl")), key=lambda k: -best[k])
    return dict(taps=taps, ts_line=int(tsl[0][3:]) if tsl else None,
                psi={k: best[k] for k in taps + tsl[:1]})


_A_COLS = ("window", "event", "kind", "status", "class_s", "psi_s", "rho_s", "gamma_eff", "lambda_model", "lambda_true",
           "lambda_u", "kappa_u", "lam_min_re", "lam_max_re", "lam_max_abs_im", "n_zero", "dh_rel", "missing_rows",
           "sigma_min_j", "dvdq_primary", "v_min", "v_max", "tap_pos", "q_pre", "q_post", "h_true_method",
           "u_error", "error", "wall_s")


def write_tables(out: Path) -> List[Path]:
    written = []
    rows, b0s = [], {}
    for f in sorted((out / "layer_a").glob("W*.json")) if (out / "layer_a").exists() else []:
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            continue
        b0s[d["window"]] = _deser(d["b0"])
        for e in d["events"]:
            r = {k: e.get(k) for k in _A_COLS}
            r["window"] = d["window"]
            for k in ("missing_rows", "dvdq_primary", "q_pre", "q_post"):
                if r[k] is not None:
                    r[k] = json.dumps(r[k])
            rows.append(r)
    for i in sorted(b0s):                    # model of anchor i, plant at anchor j
        for j in sorted(b0s):
            if i == j:
                continue
            ht, miss = align(b0s[i], b0s[j])
            mm = mismatch(b0s[i], ht)
            rows.append({**{k: None for k in _A_COLS}, **{k: mm.get(k) for k in _A_COLS if k in mm},
                         "window": i, "event": f"op_{i}->{j}", "kind": "op", "status": "done",
                         "lambda_true": gain_matched(b0s[j]), "missing_rows": json.dumps(miss)})
    if rows:
        f = out / "rob_A.csv"
        with open(f, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(_A_COLS))
            w.writeheader()
            w.writerows(rows)
        written.append(f)
    rows = []
    for f in sorted((out / "cases").glob("*.json")) if (out / "cases").exists() else []:
        d = json.loads(f.read_text("utf-8"))
        lg = (d.get("info") or {}).get("loop_gain") or {}
        for seg in ("hold", "req+", "req-"):
            s = d.get(seg)
            rows.append(dict(window=d["window"], event=d["event"], kind=d["kind"], mode=d["mode"], segment=seg,
                             status=d["status"], cls=None if s is None else s["cls"],
                             e_end=None if s is None else s["e_end"], e_max=None if s is None else s["e_max"],
                             cycle_alt=None if s is None else s["cycle_alt"],
                             cycle_amp=None if s is None else s["cycle_amp"],
                             tap_ops=None if s is None else s["tap_ops"],
                             tap_ops_window=None if s is None else s["tap_ops_window"],
                             f_v=None if s is None else s["f_v"],
                             v_margin_min=None if s is None else s["v_margin_min"],
                             admissible=None if s is None else s["admissible"],
                             kappa=lg.get("kappa"), lambda_unscaled=lg.get("lambda_ibg_unscaled"),
                             tap_pos=(d.get("info") or {}).get("tap_pos"), error=d.get("error"),
                             wall_s=d.get("wall_s")))
    if rows:
        f = out / "rob_B.csv"
        with open(f, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        written.append(f)
    for f in written:
        print(f"wrote {f}")
    return written


# =============================================================================
#  Driver
# =============================================================================

def _zones(out: Path, ops: Dict[str, Any]) -> Dict[int, int]:
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    f = out / "zones.json"
    if f.exists():
        return {int(k): int(v) for k, v in json.loads(f.read_text("utf-8")).items()}
    z = v2.zones(_snapshot(ops["W6"]["path"]))
    f.write_text(json.dumps(z, indent=1), encoding="utf-8")
    return z


def _pool(fn, jobs: int, arglist: List[tuple], label: str) -> List[Dict[str, Any]]:
    res = []
    if jobs <= 1:
        for a in arglist:
            r = fn(*a)
            res.append(r)
            print(f"  [{label}] {r}", flush=True)
        return res
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(fn, *a) for a in arglist]
        for k, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            res.append(r)
            print(f"  [{label} {k}/{len(futs)}] {r}", flush=True)
    return res


def simulate_a(out: Path, ops: Dict[str, Any], windows: Sequence[str], jobs: int,
               events: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    zones = _zones(out, ops)
    ts_lines = ts_line_catalogue(_snapshot(ops["W6"]["path"])["net"])
    (out / "ts_lines.json").write_text(json.dumps(ts_lines), encoding="utf-8")
    print(f"zones {zones}; {len(ts_lines)} N-1 transmission lines", flush=True)
    todo = [w for w in windows if not (out / "layer_a" / f"{w}.json").exists()]
    res = _pool(layer_a_task, min(jobs, max(1, len(todo))),
                [(w, ops[w]["path"], zones, ts_lines, str(out), events) for w in todo], "A")
    write_tables(out)
    return dict(windows=len(res), failed=[r["window"] for r in res if r["status"] != "done"])


def simulate_b(out: Path, ops: Dict[str, Any], windows: Sequence[str], jobs: int, sel: Dict[str, Any],
               cases_only: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    zones = _zones(out, ops)
    (out / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    todo = [w for w in windows if not (out / "settle" / f"{w}.json").exists()]
    st = _pool(settle_task, min(jobs, max(1, len(todo))), [(w, ops[w]["path"], zones, str(out)) for w in todo],
               "settle")
    bad = [r["window"] for r in st if r.get("status") != "settled"]
    if bad:
        raise RuntimeError(f"reference settle failed at {bad}")
    cases = case_list(windows, sel["taps"], sel["ts_line"])
    if cases_only:
        cases = [c for c in cases if _ckey(c) in cases_only or f"{c['event']}__{c['mode']}" in cases_only]
    todo_c = [c for c in cases if not (out / "cases" / f"{_ckey(c)}.json").exists()]
    # longest first (development check 2026-11-15: embedded ~1200 s, coupler U ~1100 s, others ~500 s)
    todo_c.sort(key=lambda c: {"ts": 0, "coupler": 1}.get(c["kind"], 2 if c["mode"] != "S" else 3))
    print(f"[cases] {len(todo_c)} to run ({len(cases)} in the design), {jobs} workers", flush=True)
    res = _pool(case_task, jobs, [(c, ops[c["window"]]["path"], zones, str(out)) for c in todo_c], "case")
    write_tables(out)
    counts: Dict[str, int] = {}
    for r in res:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return counts


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layer", choices=("A", "B"))
    ap.add_argument("--ops", type=Path, help="ops.json of k3_ops.py (run 0004)")
    ap.add_argument("--layer-a", type=Path, default=None, help="Layer A run (selects tap and TS-line events)")
    ap.add_argument("--select", default="", help="override the selection: tap events and TS line, "
                                                  "e.g. tap1_max,tap3_min,tsl12 (development only)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--windows", default="", help="subset (development only)")
    ap.add_argument("--events", default="", help="Layer A event subset (development only)")
    ap.add_argument("--cases", default="", help="Layer B case subset, <event>__<mode> (development only)")
    ap.add_argument("--dev-out", type=Path, default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--table", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.table is not None:
        write_tables(a.table)
        return
    if a.layer is None or a.ops is None:
        ap.error("--layer and --ops are required")
    from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
    ops = resolve_paths(json.loads(a.ops.read_text(encoding="utf-8")), a.ops)
    windows = [w.strip() for w in a.windows.split(",") if w.strip()] or list(
        WINDOWS_A if a.layer == "A" else WINDOWS_B)
    events = [e.strip() for e in a.events.split(",") if e.strip()] or None
    cases = [c.strip() for c in a.cases.split(",") if c.strip()] or None
    if a.dev_out is None and (a.windows or a.events or a.cases or a.select):
        ap.error("--windows/--events/--cases/--select only with --dev-out")
    sel: Dict[str, Any] = {}
    if a.layer == "B":
        if a.select:
            items = [s.strip() for s in a.select.split(",") if s.strip()]
            sel = dict(taps=[s for s in items if s.startswith("tap")],
                       ts_line=next((int(s[3:]) for s in items if s.startswith("tsl")), None), psi={},
                       source="--select (development)")
        elif a.layer_a is not None:
            sel = dict(select_from_layer_a(a.layer_a), source=str(a.layer_a))
        else:
            ap.error("Layer B needs --layer-a (or --select with --dev-out)")

    def _go(out: Path):
        (out / "ops.json").write_text(json.dumps({w: ops[w] for w in windows}, indent=1, default=str),
                                      encoding="utf-8")
        if a.layer == "A":
            return simulate_a(out, ops, windows, a.jobs, events)
        return simulate_b(out, ops, windows, a.jobs, sel, cases)

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        print("done:", _go(a.dev_out))
        return
    from experiments.ch_11_case2_multisystem import variants as _v
    from experiments.thesis_runs import start_thesis_run
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    snap = _snapshot(ops[windows[0]]["path"])
    params: Dict[str, Any] = {
        "sts": snap["sts_id"], "layer": a.layer, "ops": {w: ops[w].get("start") for w in windows},
        "design": "docs/architecture/2026-11-15_ch11_k3_rob_wgt_design.md sections 4, 7",
        "weights": "paramset v5 unchanged; U = controller rebuilt at the post-event state (route A); "
                   f"Uk = U with the loop-gain cap {sv.lambda_cap():.4g}; S = model of the anchor kept",
        "events": "STS lines out (swp2_variants.ROB, splits kept), couplers out at unit rating (SWP2 T23_U, "
                  "T13_U, T12_U), coupler taps at min / anchor-4 / anchor+4 / max, model of anchor i on "
                  "the plant at anchor j, the STS embedded in the full benchmark (TS machines PV, distributed "
                  "slack, TS controls held, other IBGs at captured Q): as captured, G3 out, each N-1 TS line out",
        "analysis": "M = G_w^-1 H0^T G H_true on IBG columns and the objective rows (interface Q, monitored "
                    f"V); psi_s = max |lambda|^2 / Re lambda (contracts iff < 2 and no Re lambda < 0), rho_s = "
                    f"max|1-lambda|, both over |lambda| > {LAMBDA_ZERO_REL:g} lambda0; gamma_eff = "
                    "max Re lambda / lambda_max(B0); H_true by the controller's own code at the post-event "
                    "net (local model for fixed-boundary events, the full net for the embedded ones)",
        "jobs": a.jobs, "host": socket.gethostname()}
    if a.layer == "B":
        params.update(selection=sel, settle_s=SETTLE_S, hold_s=HOLD_S, horizon_s=HORIZON_S,
                      request=f"common, {REQ_TOTAL_MVAR:g} Mvar total split equally over the couplers in "
                              "service, +/-, from the held state; setpoint base = pre-event flows",
                      classification=f"cycle: alternation >= {CYCLE_ALT} and peak-to-peak >= "
                                     f"{CYCLE_AMP_MVAR} Mvar over the last {CYCLE_WINDOW_S:g} s; else "
                                     "metrics_sts settled/tracked (1 Mvar)",
                      noise="minimum, cfg seed + 1000 seed_k (window)")
    with start_thesis_run(
            __file__, target=TARGET, feeds=FEEDS, config=snap["config"], paramset=_v.PARAMSET,
            parameters=params,
            time_series=("captured anchors " + ", ".join(windows) + " (run 0004), profiles held"),
            note=a.note, tag=a.tag, resume=a.run_dir) as run:
        counts = _go(run.root)
        if a.layer == "A":
            run.describe_output("layer_a/", "<window>.json: model blocks b0 and one record per event")
            run.describe_output("rob_A.csv", "one row per window and event, plus op_<i>-><j> model/plant pairs")
            run.describe_output("ts_lines.json", "N-1 transmission lines (345 kV stays connected)")
        else:
            run.describe_output("settle/", "<window>.json: reference rebuilt and settled 30 min")
            run.describe_output("settled/", "<window>.pkl: settled reference, start of every case")
            run.describe_output("cases/", "<window>__<event>__<mode>.json: hold and two requests, "
                                          "classes and trajectories")
            run.describe_output("rob_B.csv", "one row per case and segment")
            run.describe_output("selection.json", "tap and TS-line events selected from Layer A")
        run.describe_output("zones.json", "STS bus -> coupler position (transformer zone)")
        print("done:", counts)


if __name__ == "__main__":
    main()
