"""K3-SWP2 Layer A: network capability of the selected STS at the fixed
boundary, by AC optimal power flow -- no controller, no weights.

Design: docs/architecture/2026-11-12_ch11_k3_swp2_redesign.md (Z:\\Python_Projekte\\qOFO).

Model: the isolated STS of ``sts_boundary.isolate`` (ext_grids at the coupler
primaries at the window's boundary phasors), profile P held, taps and tertiary
banks held, plant-side controllers removed.  The OPF is our own
(``opf_rect``: Pyomo, rectangular voltages, pandapower's admittance matrices,
global solve by Gurobi); pandapower's own OPF was abandoned (author
2026-11-12: "the pandapower opf convergence is very bad").

Decision variables: the reactive outputs of the STS IBGs within the plant
envelope (``der_qv_local_loop._qv_capability`` at their P, the function the
controller bounds mirror).  Constraints: AC power flow with ZIP loads, the STS
voltage band on the controller's monitored buses, line current <= 100 % on the
controller's lines, coupling-transformer winding current <= 100 % (all three
windings, at their terminals).

Problems (interface Q = ``res_trafo3w.q_hv_mvar`` at the hv terminal,
positive = import):
  E1 +/-   max / min  sum_j Q_j                           (split between transformers free)
  E2 j+/-  max / min  Q_j  with Q_k held at base, k != j   (individual control)
  E3 j+/-  max / min  Q_j  with the others free            (the marginal bound CAIR approximates)

Every optimum is accepted only if an independent pandapower power flow of the
net with the IBG outputs fixed at the optimum reproduces it and satisfies the
admissibility rule of ``metrics_sts`` (band on the monitored buses, line and
winding loading <= 100 %).  ``opf_rect.check_model`` first verifies the model
against the base power flow.

The plant's Q(V) loops are left out: with its anchor at the local voltage of
the optimum and its setpoint at the optimal output, a loop reproduces that
output exactly, so any output inside the envelope is a steady state of the
plant.

  python -m experiments.ch_12_case3_sts_support.k3_swp2_cap \\
      --op results/.../0004_.../W6_DSO_2.pkl --op .../W2_DSO_2.pkl --out <dir>
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandapower as pp

from controller.der_qv_local_loop import _qv_capability
from experiments.ch_12_case3_sts_support import opf_rect as orc

#: admissibility tolerances, the rule of metrics_sts (margin >= 0, loading <= 100 %)
LOADING_LIMIT_PCT = 100.0
V_TOL_PU = 1e-5            # acceptance: margin >= -V_TOL_PU
LOAD_TOL_PCT = 0.05        # acceptance: loading <= 100 + LOAD_TOL_PCT
REPRO_TOL_MVAR = 0.5       # acceptance PF against the OPF interface flows
MODEL_TOL_MVA = 1e-3       # check_model: power balance of the base state
#: binding-limit detection at the optimum
BIND_V_PU = 2e-4
BIND_Q_MVAR = 0.05
BIND_LOAD_PCT = 99.5
HOLD_TOL_MVAR = 0.05       # E2: held interfaces within +/- this of base


@dataclass
class Sets:
    """The STS elements Layer A acts on, as the controller defines them."""
    ibg: List[int]
    trafos: List[int]
    ext: List[int]                 # ext_grid per transformer (its primary bus)
    v_buses: List[int]             # monitored buses (controller voltage_bus_indices)
    lines: List[int]               # controller current lines
    band: tuple
    q_base: np.ndarray = field(default_factory=lambda: np.zeros(0))
    p_base: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: boundary block applied (K3-SWP2-B) and the admissibility of the zero-request state
    boundary: Dict[str, Any] = field(default_factory=dict)


def _band(snapshot: Dict[str, Any]) -> tuple:
    """The STS voltage band of the captured controller (else of the config)."""
    c = getattr(snapshot.get("controller"), "config", None)
    if c is not None and hasattr(c, "v_min_pu"):
        return float(c.v_min_pu), float(c.v_max_pu)
    cfg = snapshot.get("config")
    if cfg is not None and hasattr(cfg, "dso_v_min_pu"):
        return float(cfg.dso_v_min_pu), float(cfg.dso_v_max_pu)
    raise ValueError("snapshot has neither a controller nor a config with the STS band")


def layer_a_net(snapshot: Dict[str, Any], band: Optional[tuple] = None,
                ref_trafos: Optional[Sequence[int]] = None):
    """Isolated STS without plant controllers, IBGs at their actual outputs,
    base power flow solved.  Returns (net, Sets, repro) where ``repro`` is the
    deviation of the base interface flows from the snapshot's (at zero shift).

    Boundary block (K3-SWP2-B, optional): ``snapshot["boundary_shift_pu"]``
    = {reference position: dv} shifts the source |V| at each coupler primary
    (angles kept; position 0, 1, 2 = transformers 1, 2, 3, 3 = an added fourth);
    ``snapshot["boundary_taps"]`` = "held" (taps at the captured positions) or
    "relay" (the coupler tap relays re-settle once after the shift, then held).
    ``sets.boundary`` records the block, the taps and the zero-request state.

    Common tap offset (K3-SWP2-T, docs/architecture/2026-11-15_ch11_k3_swp2_tap_offset_plan.md,
    optional): ``snapshot["tap_offset"]`` = s adds s steps to the tap position
    of every coupler after the boundary shift (taps held only).  The base
    interface flows are taken at the captured taps first (``q_base_taps0``);
    ``sets.q_base`` stays at them, so every capability is measured against the
    state in which the request arrives.  The flows of the offset state are
    recorded as ``q_base_offset`` and ``dq_tap_offset``; ``base_admissible``
    refers to the offset state.  An offset outside the tap range raises
    ``TapOffsetClipped`` (the task records it and solves nothing)."""
    from experiments.ch_12_case3_sts_support.sts_boundary import isolate
    hv = snapshot["hv"]
    bmodel = snapshot.get("boundary_model", "ideal")
    if bmodel not in ("ideal", "ts"):
        raise ValueError(f"boundary_model {bmodel!r}: 'ideal' or 'ts'")
    net = isolate(snapshot) if bmodel == "ideal" else ts_model_net(snapshot)
    trafos = [int(t) for t in hv.coupling_trafo_indices]
    # a coupler added by a variant has no snapshot result (NaN, left out of repro)
    q_snap = net.res_trafo3w["q_hv_mvar"].reindex(trafos).astype(float).to_numpy()
    # actual outputs (the Q(V) loops act on top of q_mvar), then no controllers
    for s in net.sgen.index:
        if s in net.res_sgen.index and np.isfinite(net.res_sgen.at[s, "q_mvar"]):
            net.sgen.at[s, "q_mvar"] = float(net.res_sgen.at[s, "q_mvar"])
    prim = [int(net.trafo3w.at[t, "hv_bus"]) for t in trafos]
    ext = []
    for b in (prim if bmodel == "ideal" else []):
        e = [int(i) for i in net.ext_grid.index if int(net.ext_grid.at[i, "bus"]) == b]
        if len(e) != 1:
            raise ValueError(f"primary bus {b}: {len(e)} ext_grids")
        ext.append(e[0])
    shift = snapshot.get("boundary_shift_pu")
    if bmodel == "ts":
        if shift is not None and any(abs(float(v)) > 0.0 for v in shift.values()):
            raise ValueError("boundary_model 'ts': the boundary is the transmission system itself, no shift")
        shift = None
    taps = snapshot.get("boundary_taps", "held")
    if taps not in ("held", "relay"):
        raise ValueError(f"boundary_taps {taps!r}: 'held' or 'relay'")
    if taps == "relay" and shift is None:
        raise ValueError("boundary_taps 'relay' needs a boundary_shift_pu")
    bnd: Dict[str, Any] = dict(taps=taps, shift_pu=None, boundary_model=bmodel)
    repro0 = None
    if shift is not None:
        pp.runpp(net, calculate_voltage_angles=True)             # zero shift: isolation check
        d0 = np.abs(np.array([float(net.res_trafo3w.at[t, "q_hv_mvar"]) for t in trafos]) - q_snap)
        repro0 = float(np.nanmax(d0)) if np.isfinite(d0).any() else float("nan")
        pos = _positions(ref_trafos, trafos)
        dv = [float(shift[p]) for p in pos]
        bnd.update(shift_pu=dv, ext_vm_pu_snap=[float(net.ext_grid.at[e, "vm_pu"]) for e in ext])
        for e, x in zip(ext, dv):
            net.ext_grid.at[e, "vm_pu"] = float(net.ext_grid.at[e, "vm_pu"]) + x
        bnd["ext_vm_pu"] = [float(net.ext_grid.at[e, "vm_pu"]) for e in ext]
        bnd["tap_before"] = [int(net.trafo3w.at[t, "tap_pos"]) for t in trafos]
        if taps == "relay":
            bnd.update(_relay(net, trafos, snapshot["config"]))
        bnd["tap_after"] = [int(net.trafo3w.at[t, "tap_pos"]) for t in trafos]
    net.controller = net.controller.iloc[0:0]
    pv_and_slack = {int(b) for b in net.ext_grid.bus}
    lines = [int(li) for li in hv.line_indices
             if int(net.line.at[li, "from_bus"]) not in pv_and_slack
             and int(net.line.at[li, "to_bus"]) not in pv_and_slack]
    sets = Sets(ibg=[int(s) for s in hv.sgen_indices], trafos=trafos, ext=ext,
                v_buses=[int(b) for b in hv.bus_indices], lines=lines,
                band=band if band is not None else _band(snapshot))
    s_off = snapshot.get("tap_offset")
    taps0_state = None
    if s_off is not None:
        if taps != "held":
            raise ValueError("tap_offset: taps 'held' only")
        base_state(net, sets)                                    # base flows at the captured taps
        taps0_state = (sets.q_base.copy(), sets.p_base.copy(),
                       [float(net.res_bus.at[int(net.trafo3w.at[t, "mv_bus"]), "vm_pu"]) for t in trafos])
        _apply_tap_offset(net, trafos, int(s_off), bnd)
    base_state(net, sets)
    vm = net.res_bus.loc[sets.v_buses, "vm_pu"].astype(float)
    acc = accept(net, sets, {s: float(net.res_sgen.at[s, "q_mvar"]) for s in sets.ibg}, sets.q_base)
    bnd.update(vm_mon_min_base=float(vm.min()), vm_mon_max_base=float(vm.max()),
               base_admissible=bool(acc["ok"]), base_reason=acc.get("reason", ""),
               base_v_margin=acc.get("v_margin_min"), base_line_max=acc.get("line_loading_max"),
               base_winding_max=acc.get("winding_loading_max"))
    if taps0_state is not None:
        q0, p0, vmv0 = taps0_state
        bnd.update(q_base_taps0=q0.tolist(), q_base_offset=sets.q_base.tolist(),
                   dq_tap_offset=(sets.q_base - q0).tolist(), vm_mv_taps0=vmv0,
                   vm_mv_offset=[float(net.res_bus.at[int(net.trafo3w.at[t, "mv_bus"]), "vm_pu"])
                                 for t in trafos])
        sets.q_base, sets.p_base = q0, p0                       # measured against the pre-tap base
    sets.boundary = bnd
    if repro0 is not None:
        return net, sets, repro0
    d = np.abs(sets.q_base - q_snap)
    return net, sets, (float(np.nanmax(d)) if np.isfinite(d).any() else float("nan"))


def ts_model_net(snapshot: Dict[str, Any]):
    """The captured FULL benchmark net as the Layer A model with the
    transmission system included (K3-SWP2-T stiff-boundary check, 2026-11-16):
    every in-service TS machine becomes an ideal source at its captured |V|
    and angle (AVR-held voltage; its Q limit is not modelled), so the 345 kV
    network between the coupler primaries and the machines, its loads and the
    other STSs (IBGs at their captured outputs) respond to the request.  The
    base power flow reproduces the captured state.  Variants whose OP is an
    isolated net (edits by ``swp2_variants``) are refused."""
    if snapshot.get("isolated"):
        raise ValueError("boundary_model 'ts' needs the full captured net (a variant without isolation)")
    net = copy.deepcopy(snapshot["net"])
    for gi in net.gen.index[net.gen.in_service.astype(bool)]:
        b = int(net.gen.at[gi, "bus"])
        pp.create_ext_grid(net, bus=b, vm_pu=float(net.res_bus.at[b, "vm_pu"]),
                           va_degree=float(net.res_bus.at[b, "va_degree"]), name=f"ts_machine_{int(gi)}")
        net.gen.at[gi, "in_service"] = False
    # solved once with more iterations: from its DC start pandapower needs 10 (W6) / 11 (W2) iterations
    # here (2026-11-17); later power flows start from these results
    pp.runpp(net, calculate_voltage_angles=True, max_iteration=30)
    return net


class TapOffsetClipped(ValueError):
    """A common tap offset would leave the tap range of a coupler."""


def _apply_tap_offset(net, trafos: Sequence[int], s: int, bnd: Dict[str, Any]) -> None:
    """Add the common offset ``s`` to the tap position of every coupler.  Out
    of range: ``TapOffsetClipped`` (the problem would be a different one)."""
    before = [int(net.trafo3w.at[t, "tap_pos"]) for t in trafos]
    after = [p + s for p in before]
    lo = [int(net.trafo3w.at[t, "tap_min"]) for t in trafos]
    hi = [int(net.trafo3w.at[t, "tap_max"]) for t in trafos]
    bnd.update(tap_offset=s, tap_pos_taps0=before, tap_pos_offset=after,
               clipped=any(a < l or a > h for a, l, h in zip(after, lo, hi)))
    if bnd["clipped"]:
        raise TapOffsetClipped(f"tap offset {s:+d}: positions {after} outside {list(zip(lo, hi))}")
    for t, a in zip(trafos, after):
        net.trafo3w.at[t, "tap_pos"] = a


def _relay(net, trafos: Sequence[int], cfg) -> Dict[str, Any]:
    """The coupler tap relays re-settle once at the shifted boundary: only
    coupler ``DiscreteTapControl`` (MV side, band ``oltc_init_v_target_pu`` +/-
    ``coupler_relay_tol_pu``, as the runner's local mode sets them), one
    ``run_control`` power flow, IBG Q at the captured outputs.  The captured
    nets carry no coupler relays (OFO mode drops them), so they are created
    here.  Returns the band and the MV voltages before and after."""
    from pandapower.control import DiscreteTapControl
    tol = getattr(cfg, "coupler_relay_tol_pu", None)
    if tol is None:
        raise ValueError("relay: config has no coupler_relay_tol_pu")
    v0 = float(cfg.oltc_init_v_target_pu)
    band = (v0 - float(tol), v0 + float(tol))
    mv = [int(net.trafo3w.at[t, "mv_bus"]) for t in trafos]
    net.controller = net.controller.iloc[0:0]
    pp.runpp(net, calculate_voltage_angles=True)
    vm_pre = [float(net.res_bus.at[b, "vm_pu"]) for b in mv]
    for t in trafos:
        DiscreteTapControl(net, element_index=int(t), vm_lower_pu=band[0], vm_upper_pu=band[1],
                           side="mv", element="trafo3w")
    pp.runpp(net, calculate_voltage_angles=True, run_control=True)
    return dict(relay_band=list(band), vm_mv_pre_relay=vm_pre,
                vm_mv_post_relay=[float(net.res_bus.at[b, "vm_pu"]) for b in mv])


def base_state(net, sets: Sets) -> None:
    """Power flow of ``net`` as it stands; the base interface flows.  A power
    flow that needs more than the default iterations (TS model at W2) is
    retried with 50; the ideal model always converges at the first attempt."""
    _runpp_robust(net)
    sets.q_base = np.array([float(net.res_trafo3w.at[t, "q_hv_mvar"]) for t in sets.trafos])
    sets.p_base = np.array([float(net.res_trafo3w.at[t, "p_hv_mw"]) for t in sets.trafos])


def envelope(net, sets: Sets) -> Dict[int, tuple]:
    """Plant reactive envelope (qmin, qmax) of every IBG at its present P."""
    out = {}
    for s in sets.ibg:
        sn = float(net.sgen.at[s, "sn_mva"])
        diag = str(net.sgen.at[s, "op_diagram"]) if "op_diagram" in net.sgen.columns else "VDE"
        p = float(net.sgen.at[s, "p_mw"])
        out[s] = tuple(float(x) for x in _qv_capability(sn, diag, p))
    return out


def state_from_v(net, g: orc.Grid, sets: Sets, V: np.ndarray, q_ibg: Dict[int, float],
                 taps: Optional[Dict[int, tuple]] = None) -> Dict[str, Any]:
    """Interface flows, monitored voltages and loadings (%) of a model solution.
    ``taps``: free taps of the solution, {position j: (s_j, w_j)}."""
    rw = {}
    for j, (_, w) in (taps or {}).items():
        rw[orc.trafo3w_terminals(net, g, sets.trafos[j])["hv"][0]] = w
    q_if, p_if = [], []
    for t in sets.trafos:
        r, end = orc.trafo3w_terminals(net, g, t)["hv"]
        _, s = orc._flows(g, V, r, end, rw.get(r))
        q_if.append(s.imag * orc.S_BASE)
        p_if.append(s.real * orc.S_BASE)
    line = {}
    for r, end, imax, li in orc.line_limits(net, g, sets.lines):
        i, _ = orc._flows(g, V, r, end)
        line[li] = max(line.get(li, 0.0), 100.0 * abs(i) / imax)
    wind = {}
    for r, end, imax, t in orc.winding_limits(net, g, sets.trafos):
        i, _ = orc._flows(g, V, r, end, rw.get(r))
        wind[t] = max(wind.get(t, 0.0), 100.0 * abs(i) / imax)
    return dict(q_iface=q_if, p_iface=p_if, q_ibg=dict(q_ibg),
                vm={int(b): float(abs(V[int(g.lk[int(b)])])) for b in sets.v_buses},
                line_loading=line, winding_loading=[wind[t] for t in sets.trafos])


def binding(st: Dict[str, Any], sets: Sets, env: Dict[int, tuple]) -> List[str]:
    """Limits active at a state: IBG at its envelope, monitored bus at the
    band, line or winding at its limit."""
    out = []
    for s, q in st["q_ibg"].items():
        lo, hi = env[s]
        if hi - lo > 1e-6 and (q >= hi - BIND_Q_MVAR or q <= lo + BIND_Q_MVAR):
            out.append(f"ibg{s}:{'max' if q >= hi - BIND_Q_MVAR else 'min'}")
    lo, hi = sets.band
    for b, v in st["vm"].items():
        if v >= hi - BIND_V_PU:
            out.append(f"bus{b}:vmax")
        elif v <= lo + BIND_V_PU:
            out.append(f"bus{b}:vmin")
    for li, x in st["line_loading"].items():
        if x >= BIND_LOAD_PCT:
            out.append(f"line{li}")
    for t, x in zip(sets.trafos, st["winding_loading"]):
        if x >= BIND_LOAD_PCT:
            out.append(f"trafo3w{t}")
    return out


def accept(net, sets: Sets, q_ibg: Dict[int, float], q_opf: Sequence[float],
           taps: Optional[Dict[int, tuple]] = None, v_init=None) -> Dict[str, Any]:
    """Independent pandapower power flow with the IBG outputs fixed at
    ``q_ibg`` (and the coupler taps moved by the free offsets ``taps``,
    {position j: (s_j, w_j)}, fractional positions allowed); the admissibility
    rule of metrics_sts and the reproduction of the interface flows ``q_opf``.
    ``v_init``: if given and the power flow does not converge within
    pandapower's default iterations (large tap offsets in the TS model,
    2026-11-17), it is retried once with 50 iterations; the checks are the
    same (``pf_retried``)."""
    n = copy.deepcopy(net)
    for s, q in q_ibg.items():
        n.sgen.at[s, "q_mvar"] = float(q)
    for j, (sj, _) in (taps or {}).items():
        t = sets.trafos[j]
        n.trafo3w.at[t, "tap_pos"] = float(n.trafo3w.at[t, "tap_pos"]) + float(sj)
    retried = False
    try:
        pp.runpp(n, calculate_voltage_angles=True)
    except Exception as exc:  # noqa: BLE001 -- recorded, the point is rejected
        if v_init is None:
            return dict(ok=False, reason=f"pf: {type(exc).__name__}")
        try:                                             # more Newton iterations (dev check 2026-11-17:
            pp.runpp(n, calculate_voltage_angles=True, max_iteration=50)   # 30 suffice where 10 fail)
            retried = True
        except Exception as exc2:  # noqa: BLE001
            return dict(ok=False, reason=f"pf: {type(exc).__name__}; retry with 50 iterations: {type(exc2).__name__}")
    lo, hi = sets.band
    vm = n.res_bus.loc[sets.v_buses, "vm_pu"].to_numpy()
    margin = float(np.min(np.minimum(vm - lo, hi - vm)))
    line = float(n.res_line.loc[sets.lines, "loading_percent"].max()) if sets.lines else 0.0
    wind = float(n.res_trafo3w.loc[sets.trafos, "loading_percent"].max())
    q_if = [float(n.res_trafo3w.at[t, "q_hv_mvar"]) for t in sets.trafos]
    repro = float(np.max(np.abs(np.asarray(q_if) - np.asarray(q_opf))))
    checks = (("band", margin < -V_TOL_PU), ("line", line > LOADING_LIMIT_PCT + LOAD_TOL_PCT),
              ("winding", wind > LOADING_LIMIT_PCT + LOAD_TOL_PCT), ("repro", repro > REPRO_TOL_MVAR))
    return dict(ok=not any(c for _, c in checks), reason=";".join(r for r, c in checks if c),
                v_margin_min=margin, line_loading_max=line, winding_loading_max=wind,
                repro_mvar=repro, q_iface=q_if, **({"pf_retried": True} if retried else {}))


STARTS = ("base", "qmax", "qmin", "qzero", "rand1", "rand2")


def starts(net, sets: Sets, env: Dict[int, tuple], g: orc.Grid, seed: int = 0):
    """Initial points of the multistart: the base state and pandapower power
    flows with the IBGs at their maximum, minimum, zero and two random
    outputs inside the envelope (consistent voltages, ppc order).  A start
    whose power flow fails is left out."""
    from pandapower.pypower.idx_bus import VA, VM
    rng = np.random.default_rng(seed)
    out = [("base", g.v0, {s: float(net.res_sgen.at[s, "q_mvar"]) for s in sets.ibg})]
    for name in STARTS[1:]:
        q = {}
        for s in sets.ibg:
            lo, hi = env[s]
            fixed = dict(qmax=hi, qmin=lo, qzero=min(max(0.0, lo), hi))
            q[s] = fixed[name] if name in fixed else float(rng.uniform(lo, hi))
        n = copy.deepcopy(net)
        for s_, v in q.items():
            n.sgen.at[s_, "q_mvar"] = v
        try:
            if sets.boundary.get("boundary_model") == "ts":
                _runpp_robust(n)
            else:
                pp.runpp(n, calculate_voltage_angles=True)
        except Exception:  # noqa: BLE001 -- start dropped
            continue
        bus = n._ppc["bus"]
        if bus.shape[0] != g.nb:
            continue
        out.append((name, bus[:, VM].real * np.exp(1j * np.deg2rad(bus[:, VA].real)), q))
    return out


def solve(net, sets: Sets, env: Dict[int, tuple], cost: Sequence[float],
          hold: Optional[Dict[int, float]] = None, grid: Optional[orc.Grid] = None,
          start_points=None, ipopt_options: Optional[Dict[str, Any]] = None,
          total: Optional[float] = None, v_target: Optional[Dict[int, float]] = None,
          free_taps: Optional[Dict[int, tuple]] = None, common_taps: bool = False) -> Dict[str, Any]:
    """One OPF, minimise sum_j cost_j * Q_j (interface import, Mvar) with the
    interfaces in ``hold`` (position -> Mvar) held: Ipopt from every start,
    each optimum checked by the acceptance power flow; the best accepted
    optimum, the values of all starts and their spread.

    ``free_taps`` {position j: (s_lo, s_hi)}: the coupler tap offsets are
    continuous variables (``opf_rect.build``); a start may then carry its own
    offsets as a fourth element {j: s_init} (its voltages solved at them).

    Gurobi's global solve (``opf_rect.solve``, NonConvex=2) was tried first on
    W6 E1 import: after 60 s its incumbent was still near the base point with
    a loose bound, so the global certificate is replaced by the multistart."""
    g = grid if grid is not None else orc.grid_from_net(net, sets.ibg)
    sp = start_points if start_points is not None else starts(net, sets, env, g)
    t0 = time.perf_counter()
    tried, best = [], None
    for start in sp:
        name, v0, q0 = start[:3]
        ft = None
        if free_taps:
            s_init = start[3] if len(start) > 3 else {}
            ft = {j: (lo, hi, float(s_init.get(j, 0.0))) for j, (lo, hi) in free_taps.items()}
        m = orc.build(net, g, ibg_bounds=env, v_buses=sets.v_buses, band=sets.band, lines=sets.lines,
                      trafos=sets.trafos, cost=cost, hold=hold, hold_tol_mvar=HOLD_TOL_MVAR,
                      v_init=v0, q_init=q0, total=total, v_target=v_target,
                      **(dict(free_taps=ft, common_taps=common_taps) if ft else {}))
        try:
            info = orc.solve_ipopt(m, ipopt_options)
        except Exception as exc:  # noqa: BLE001
            info = dict(status=f"{type(exc).__name__}", sol_count=0)
        rec = dict(start=name, status=info.get("status"), runtime_s=info.get("runtime_s"))
        if info.get("sol_count"):
            V, q = orc.solution(m, g)
            taps = orc.taps_solution(m) or None
            st = state_from_v(net, g, sets, V, q, taps)
            acc = accept(net, sets, q, st["q_iface"], taps, v_init=(g, V))
            rec.update(obj=info["obj"], q_iface=st["q_iface"], accepted=acc["ok"], reason=acc["reason"])
            if taps:
                rec["taps"] = {int(j): s for j, (s, _) in taps.items()}
            if acc["ok"] and (best is None or info["obj"] < best["obj"] - 1e-12):
                best = dict(obj=info["obj"], start=name, V=V, q=q, st=st, acc=acc, taps=taps)
        tried.append(rec)
    out = dict(starts=tried, wall_s=time.perf_counter() - t0)
    if best is None:
        out.update(converged=False, reason="no accepted optimum: " + ";".join(
            f"{r['start']}={r.get('reason') or r['status']}" for r in tried))
        return out
    out.update(converged=True, best_start=best["start"], binding=binding(best["st"], sets, env),
               accept=best["acc"],
               vm_ext=[float(abs(best["V"][int(g.lk[int(net.ext_grid.at[e, "bus"])])])) for e in sets.ext],
               **best["st"])
    if best.get("taps"):
        out["taps"] = [float(best["taps"][j][0]) if j in best["taps"] else 0.0 for j in range(len(sets.trafos))]
    return out


def _positions(ref_trafos, trafos) -> List[int]:
    """Reference position of each coupler (0, 1, 2 = transformers 1, 2, 3); a
    coupler added by a variant continues the numbering (3 = transformer 4)."""
    ref_t = list(ref_trafos) if ref_trafos is not None else list(trafos)
    extra = [t for t in trafos if t not in ref_t]
    return [ref_t.index(t) if t in ref_t else len(ref_t) + extra.index(t) for t in trafos]


def problems(n_t: int) -> List[Dict[str, Any]]:
    """E1 +/-, then E2 and E3 +/- for each transformer position."""
    out = [dict(kind="E1", sign=s, j=None, cost=[-s] * n_t) for s in (+1, -1)]
    for kind in ("E2", "E3"):
        for j in range(n_t):
            for s in (+1, -1):
                c = [0.0] * n_t
                c[j] = -s
                out.append(dict(kind=kind, sign=s, j=j, cost=c))
    return out


def capability(snapshot: Dict[str, Any], *, label: str, verbose: bool = True,
               ref_trafos: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """All Layer A problems of one (variant) OP.  ``ref_trafos``: the reference
    coupler order, to name the kept transformers of a coupler variant."""
    # positions 0, 1, 2 = transformers 1, 2, 3
    net, sets, repro, env, g, chk, positions, sp = _setup(snapshot, label, ref_trafos)
    rows = []
    for pb in problems(len(sets.trafos)):
        hold = ({k: float(sets.q_base[k]) for k in range(len(sets.trafos)) if k != pb["j"]}
                if pb["kind"] == "E2" else None)
        r = solve(net, sets, env, pb["cost"], hold=hold, grid=g, start_points=sp)

        def val(q_if, pb=pb):
            d = np.asarray(q_if) - sets.q_base
            return float(d.sum()) if pb["kind"] == "E1" else float(d[pb["j"]])

        vals = [val(t["q_iface"]) for t in r["starts"] if t.get("accepted")]
        value = val(r["q_iface"]) if r.get("converged") else None
        starts_rec = []
        for t in r["starts"]:
            rec = {k: v for k, v in t.items() if k != "q_iface"}
            rec["value"] = val(t["q_iface"]) if "q_iface" in t else None
            starts_rec.append(rec)
        row = dict(label=label, kind=pb["kind"], sign=pb["sign"], j=pb["j"],
                   transformer=(None if pb["j"] is None else positions[pb["j"]] + 1),
                   value=value, n_starts=len(r["starts"]), n_accepted=len(vals),
                   spread=(float(max(vals) - min(vals)) if vals else None),
                   best_start=r.get("best_start"), reason=r.get("reason", ""),
                   binding=r.get("binding"),
                   dq=(np.asarray(r["q_iface"]) - sets.q_base).tolist() if r.get("converged") else None,
                   accept=r.get("accept"), q_ibg=r.get("q_ibg"), wall_s=r["wall_s"], starts=starts_rec,
                   vm_ext_dev=(float(np.max(np.abs(np.asarray(r["vm_ext"]) - np.asarray(
                       [float(net.ext_grid.at[e, "vm_pu"]) for e in sets.ext])))) if r.get("converged") and sets.ext
                               else None))
        rows.append(row)
        if verbose:
            v = "  n/a  " if value is None else f"{value:8.1f}"
            sp_s = "  -  " if row["spread"] is None else f"{row['spread']:.2f}"
            print(f"  [{label}] {pb['kind']} T{row['transformer'] or '-'} {'+' if pb['sign'] > 0 else '-'}: "
                  f"{v} Mvar  accepted {row['n_accepted']}/{row['n_starts']} spread {sp_s}  "
                  f"{row['wall_s']:.1f} s  binding {row['binding']} {row['reason'][:80]}", flush=True)
    return dict(label=label, repro_mvar=repro, model_check=chk, q_base=sets.q_base.tolist(),
                p_base=sets.p_base.tolist(), band=list(sets.band), positions=positions,
                boundary=sets.boundary,
                envelope={int(k): list(v) for k, v in env.items()},
                n_ibg_active=int(sum(1 for lo, hi in env.values() if hi - lo > 1e-6)),
                starts=[n for n, _, _ in sp], rows=rows)


#: E4 amounts (design D-a, recommendation, not yet confirmed by the author)
E4_SINGLE_MVAR = 25.0
E4_TOTAL_MVAR = 50.0


def e4(snapshot: Dict[str, Any], *, label: str, verbose: bool = True,
       ref_trafos: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """E4: the smallest voltage displacement of the monitored buses from the
    zero-request state that a fixed interface change needs -- +/-E4_TOTAL_MVAR
    in total (split free) and +/-E4_SINGLE_MVAR at one transformer (others
    held).  Value: RMS over the monitored buses of |V| - |V0| (1e-3 pu) and the
    largest single displacement; n/a if the change is not reachable."""
    net, sets, repro, env, g, chk, positions, sp = _setup(snapshot, label, ref_trafos)
    v0 = {int(g.lk[int(b)]): float(net.res_bus.at[b, "vm_pu"]) for b in sets.v_buses}
    n_t = len(sets.trafos)
    probs = [dict(j=None, sign=sg, total=float(sets.q_base.sum()) + sg * E4_TOTAL_MVAR, hold=None)
             for sg in (+1, -1)]
    for j in range(n_t):
        for sg in (+1, -1):
            h = {k: float(sets.q_base[k]) for k in range(n_t)}
            h[j] += sg * E4_SINGLE_MVAR
            probs.append(dict(j=j, sign=sg, total=None, hold=h))
    rows = []
    for pb in probs:
        r = solve(net, sets, env, [0.0] * n_t, hold=pb["hold"], grid=g, start_points=sp,
                  total=pb["total"], v_target=v0)
        ok = bool(r.get("converged"))
        rms = dmax = None
        if ok:
            dv = np.array([r["vm"][int(b)] - v0[int(g.lk[int(b)])] for b in sets.v_buses])
            rms, dmax = float(np.sqrt(np.mean(dv ** 2))) * 1e3, float(np.max(np.abs(dv))) * 1e3
        vals = [t["obj"] for t in r["starts"] if t.get("accepted")]
        row = dict(label=label, kind="E4", sign=pb["sign"], j=pb["j"],
                   transformer=(None if pb["j"] is None else positions[pb["j"]] + 1),
                   amount=(E4_TOTAL_MVAR if pb["j"] is None else E4_SINGLE_MVAR) * pb["sign"],
                   rms_e3pu=rms, max_e3pu=dmax, n_starts=len(r["starts"]), n_accepted=len(vals),
                   spread_obj=(float(max(vals) - min(vals)) if vals else None),
                   binding=r.get("binding"), reason=r.get("reason", ""),
                   dq=(np.asarray(r["q_iface"]) - sets.q_base).tolist() if ok else None,
                   q_ibg=r.get("q_ibg"), accept=r.get("accept"))
        rows.append(row)
        if verbose:
            v = "  n/a" if rms is None else f"{rms:6.2f}"
            print(f"  [{label}] E4 T{row['transformer'] or '-'} {row['amount']:+.0f} Mvar: RMS dV {v} e-3 pu "
                  f"accepted {row['n_accepted']}/{row['n_starts']}", flush=True)
    return dict(label=label, repro_mvar=repro, model_check=chk, q_base=sets.q_base.tolist(),
                band=list(sets.band), positions=positions, v0={int(k): v for k, v in v0.items()},
                boundary=sets.boundary, starts=[n for n, _, _ in sp], rows=rows)


#: fractions of each extreme at which the voltage-displacement frontier is evaluated
FRONTIER_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
#: directions of the 2-D capability regions (pairs of transformers, the others held)
REGION_ANGLES = 24


def _setup(snapshot, label, ref_trafos):
    net, sets, repro = layer_a_net(snapshot, ref_trafos=ref_trafos)
    env = envelope(net, sets)
    g = orc.grid_from_net(net, sets.ibg)
    chk = orc.check_model(net, g, sets.trafos, sets.lines)
    if chk["balance_mva"] > MODEL_TOL_MVA or chk["iface_q_mvar"] > MODEL_TOL_MVA:
        raise RuntimeError(f"{label}: OPF model does not reproduce the base power flow: {chk}")
    positions = _positions(ref_trafos, sets.trafos)
    sp = starts(net, sets, env, g)
    _zero_feasible(net, sets, env, g, sp)
    return net, sets, repro, env, g, chk, positions, sp


def _zero_feasible(net, sets: Sets, env, g, sp) -> None:
    """Whether the interface flows of the zero-request state (``q_base``) can
    be held by an admissible state: true if the base itself is admissible,
    else an OPF with every interface held at base (no objective).  The
    capability is measured from ``q_base`` either way (K3-SWP2-B: an
    inadmissible base is recorded, never replaced).  With a non-zero tap
    offset ``q_base`` is the pre-tap flow, which the offset state does not
    carry, so the OPF is always solved."""
    b = sets.boundary
    if b.get("base_admissible", True) and not b.get("tap_offset"):
        b["zero_feasible"] = True
        return
    n_t = len(sets.trafos)
    r = solve(net, sets, env, [0.0] * n_t, hold={k: float(sets.q_base[k]) for k in range(n_t)},
              grid=g, start_points=sp)
    b["zero_feasible"] = bool(r.get("converged"))
    b["zero_feasible_reason"] = r.get("reason", "")


def frontier(snapshot: Dict[str, Any], *, label: str, verbose: bool = True,
             ref_trafos: Optional[Sequence[int]] = None,
             fractions: Sequence[float] = FRONTIER_FRACTIONS) -> Dict[str, Any]:
    """Capability-cost frontier (author 2026-11-13: what does requesting the
    maximum, or a defined share of it, at one interface mean for the voltages?).
    First the capability problems; then, for every total and individual
    extreme and every fraction f, the smallest voltage displacement of the
    monitored buses (RMS of |V| - |V0|) that a change of f x extreme needs
    (total: split free; individual: the others held)."""
    cap = capability(snapshot, label=label, verbose=False, ref_trafos=ref_trafos)
    net, sets, repro, env, g, chk, positions, sp = _setup(snapshot, label, ref_trafos)
    v0 = {int(g.lk[int(b)]): float(net.res_bus.at[b, "vm_pu"]) for b in sets.v_buses}
    n_t = len(sets.trafos)
    rows = []
    for r in cap["rows"]:
        if r["kind"] not in ("E1", "E2") or r["value"] is None:
            continue
        for f in fractions:
            amount = f * r["value"]
            if r["kind"] == "E1":
                hold, total = None, float(sets.q_base.sum()) + amount
            else:
                hold = {k: float(sets.q_base[k]) for k in range(n_t)}
                hold[r["j"]] += amount
                total = None
            res = solve(net, sets, env, [0.0] * n_t, hold=hold, grid=g, start_points=sp, total=total,
                        v_target=v0)
            rms = dmax = None
            if res.get("converged"):
                dv = np.array([res["vm"][int(b)] - v0[int(g.lk[int(b)])] for b in sets.v_buses])
                rms, dmax = float(np.sqrt(np.mean(dv ** 2))) * 1e3, float(np.max(np.abs(dv))) * 1e3
            rows.append(dict(kind=r["kind"], sign=r["sign"], j=r["j"], transformer=r["transformer"],
                             fraction=f, amount=amount, rms_e3pu=rms, max_e3pu=dmax,
                             n_accepted=sum(1 for t in res["starts"] if t.get("accepted")),
                             binding=res.get("binding"), reason=res.get("reason", "")))
            if verbose:
                v = "  n/a" if rms is None else f"{rms:6.2f}"
                print(f"  [{label}] {r['kind']} T{r['transformer'] or '-'} f={f:.2f} "
                      f"({amount:+.1f} Mvar): RMS dV {v} e-3 pu", flush=True)
    cap["frontier"] = rows
    return cap


def region(snapshot: Dict[str, Any], *, label: str, verbose: bool = True,
           ref_trafos: Optional[Sequence[int]] = None, n_angles: int = REGION_ANGLES) -> Dict[str, Any]:
    """2-D slices of the realisable set: for every pair of transformers (a, b),
    the others held, the extreme point of the change (dQ_a, dQ_b) in each of
    ``n_angles`` directions -- the boundary of what the network can deliver at
    the two interfaces together (its corners on the axes are the individual
    capabilities E2)."""
    net, sets, repro, env, g, chk, positions, sp = _setup(snapshot, label, ref_trafos)
    n_t = len(sets.trafos)
    rows = []
    for a in range(n_t):
        for b in range(a + 1, n_t):
            hold = {k: float(sets.q_base[k]) for k in range(n_t) if k not in (a, b)}
            for i in range(n_angles):
                th = 2.0 * np.pi * i / n_angles
                cost = [0.0] * n_t
                cost[a], cost[b] = -float(np.cos(th)), -float(np.sin(th))
                r = solve(net, sets, env, cost, hold=hold, grid=g, start_points=sp)
                dq = (np.asarray(r["q_iface"]) - sets.q_base) if r.get("converged") else None
                rows.append(dict(a=a, b=b, ta=positions[a] + 1, tb=positions[b] + 1, angle_deg=360.0 * i / n_angles,
                                 dqa=None if dq is None else float(dq[a]), dqb=None if dq is None else float(dq[b]),
                                 dq=None if dq is None else dq.tolist(), binding=r.get("binding"),
                                 n_accepted=sum(1 for t in r["starts"] if t.get("accepted")),
                                 reason=r.get("reason", "")))
            if verbose:
                print(f"  [{label}] region T{positions[a] + 1}-T{positions[b] + 1}: "
                      f"{sum(1 for x in rows[-n_angles:] if x['dqa'] is not None)}/{n_angles} directions", flush=True)
    return dict(label=label, repro_mvar=repro, model_check=chk, q_base=sets.q_base.tolist(),
                positions=positions, boundary=sets.boundary, rows=rows)


#: directions of the 3-D capability body (Fibonacci points on the unit sphere)
BODY_DIRECTIONS = 192


def body_directions(n: int = BODY_DIRECTIONS) -> np.ndarray:
    """``n`` nearly uniform unit vectors (Fibonacci sphere), rows (x, y, z)."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def body(snapshot: Dict[str, Any], *, label: str, verbose: bool = True,
         ref_trafos: Optional[Sequence[int]] = None, n_dir: int = BODY_DIRECTIONS,
         chunk: int = 0, n_chunks: int = 1) -> Dict[str, Any]:
    """3-D capability body of transformers 1-3 (reference numbering): for each
    direction c, the extreme point of the change (dQ1, dQ2, dQ3) along c, with
    no transformer held except an added fourth one.  Directions i with
    i % n_chunks == chunk only, so that one variant can be spread over workers.
    The support points span the body; its cuts at dQ_k = 0 are the 2-D regions,
    its projections the sets that the CAIR box should be compared with."""
    net, sets, repro, env, g, chk, positions, sp = _setup(snapshot, label, ref_trafos)
    n_t = len(sets.trafos)
    own = [positions.index(k) for k in range(3)]         # local index of transformers 1, 2, 3
    hold = {k: float(sets.q_base[k]) for k in range(n_t) if k not in own}
    D = body_directions(n_dir)
    rows = []
    for i in range(chunk, n_dir, n_chunks):
        cost = [0.0] * n_t
        for j, k in enumerate(own):
            cost[k] = -float(D[i, j])
        r = solve(net, sets, env, cost, hold=hold or None, grid=g, start_points=sp)
        dq = (np.asarray(r["q_iface"]) - sets.q_base) if r.get("converged") else None
        rows.append(dict(i=i, d=D[i].tolist(), dq=None if dq is None else [float(dq[k]) for k in own],
                         dq_all=None if dq is None else dq.tolist(), binding=r.get("binding"),
                         n_accepted=sum(1 for t in r["starts"] if t.get("accepted")),
                         reason=r.get("reason", "")))
    if verbose:
        print(f"  [{label}] body chunk {chunk}/{n_chunks}: "
              f"{sum(1 for x in rows if x['dq'] is not None)}/{len(rows)} directions", flush=True)
    return dict(label=label, repro_mvar=repro, model_check=chk, q_base=sets.q_base.tolist(),
                positions=positions, boundary=sets.boundary, n_dir=n_dir, chunk=chunk,
                n_chunks=n_chunks, rows=rows)


# --- maximum deliverable shape (K3-SWP2-T, author 2026-11-16: "show the enlarged body ... as a maximum
# deliverable shape when all actuators would be used to their maximum")
#: start offsets of the free-tap multistart besides the captured taps (common, steps)
TAP_START_OFFSETS = (-3, 3)
#: magnitude of the direction-aware start offset (steps)
TAP_START_DIR = 3


def _runpp_robust(n) -> None:
    """pandapower power flow; if it does not converge within the default
    iterations, once more with 50 (large tap offsets in the TS model)."""
    try:
        pp.runpp(n, calculate_voltage_angles=True)
    except Exception:  # noqa: BLE001
        pp.runpp(n, calculate_voltage_angles=True, max_iteration=50)


def net_at_taps(net, sets: Sets, offsets: Dict[int, float]):
    """Copy of ``net`` with coupler j moved by ``offsets[j]`` steps (IBG Q
    unchanged) and its power flow solved; None if it fails."""
    n = copy.deepcopy(net)
    for j, s in offsets.items():
        t = sets.trafos[j]
        n.trafo3w.at[t, "tap_pos"] = float(n.trafo3w.at[t, "tap_pos"]) + float(s)
    try:
        _runpp_robust(n)
    except Exception:  # noqa: BLE001 -- start dropped
        return None
    return n


def tap_start(net, sets: Sets, g: orc.Grid, name: str, offsets: Dict[int, float]):
    """A free-tap start: the power flow at the given offsets, IBGs at their base outputs."""
    from pandapower.pypower.idx_bus import VA, VM
    n = net_at_taps(net, sets, offsets)
    if n is None or n._ppc["bus"].shape[0] != g.nb:
        return None
    bus = n._ppc["bus"]
    return (name, bus[:, VM].real * np.exp(1j * np.deg2rad(bus[:, VA].real)),
            {s: float(net.res_sgen.at[s, "q_mvar"]) for s in sets.ibg}, dict(offsets))


def tap_ranges(net, sets: Sets, span: Optional[int] = None) -> Dict[int, tuple]:
    """Offset range (steps) of every coupler: its full tap range from the present
    position, limited to +/- ``span`` steps if given (the tap travel allowed)."""
    out = {}
    for j, t in enumerate(sets.trafos):
        lo = float(net.trafo3w.at[t, "tap_min"]) - float(net.trafo3w.at[t, "tap_pos"])
        hi = float(net.trafo3w.at[t, "tap_max"]) - float(net.trafo3w.at[t, "tap_pos"])
        if span is not None:
            lo, hi = max(lo, -float(span)), min(hi, float(span))
        out[j] = (lo, hi)
    return out


def _free_tap_solver(net, sets: Sets, env, g, sp, rng: Dict[int, tuple], common: bool):
    """Per-direction solver of the maximum deliverable shape: the continuous-tap
    optimum along ``cost`` (others in ``hold_d`` held) and the best whole-step
    one over the floor/ceil tap combinations.  Shared by maxbody and maxregion."""
    n_t = len(sets.trafos)
    fixed_starts = [s for s in (tap_start(net, sets, g, f"tap{o:+d}",
                                          {j: float(np.clip(o, *rng[j])) for j in range(n_t)})
                                for o in TAP_START_OFFSETS) if s is not None]
    cache: Dict[tuple, Any] = {}

    def one(cost: Sequence[float], hold_d: Optional[Dict[int, float]]) -> Dict[str, Any]:
        """Continuous-tap optimum along ``cost`` and the best whole-step one."""
        c = np.asarray(cost, dtype=float)
        # direction-aware start: a lower tap at j raises the import at j (2026-11-16 power-flow probe)
        if common:
            o = -TAP_START_DIR * float(np.sign(-c.sum())) if abs(c.sum()) > 1e-9 else 0.0
            d_off = {j: o for j in range(n_t)}
        else:
            sc = max(float(np.max(np.abs(c))), 1e-9)
            d_off = {j: float(np.clip(np.round(TAP_START_DIR * c[j] / sc), *rng[j])) for j in range(n_t)}
        ds = tap_start(net, sets, g, "tapdir", d_off)
        sp_i = [(n, v, q, {}) for n, v, q in sp] + fixed_starts + ([ds] if ds is not None else [])
        r = solve(net, sets, env, list(cost), hold=hold_d or None, grid=g, start_points=sp_i,
                  free_taps=rng, common_taps=common)
        dq = (np.asarray(r["q_iface"]) - sets.q_base) if r.get("converged") else None
        out = dict(dq_all=None if dq is None else dq.tolist(), taps=r.get("taps"), binding=r.get("binding"),
                   n_accepted=sum(1 for t in r["starts"] if t.get("accepted")), best_start=r.get("best_start"),
                   reason=r.get("reason", ""),
                   start_values={t["start"]: (float(np.dot(np.asarray(t["q_iface"]) - sets.q_base, -c))
                                              if "q_iface" in t and t.get("accepted") else None) for t in r["starts"]})
        if r.get("taps") is None:
            return out
        # whole tap steps: every floor/ceil combination of the continuous offsets (at most 2^3; plain
        # rounding can be infeasible at the band, dev check 2026-11-16); the best accepted one
        opts = [sorted({int(np.floor(x + 1e-9)), int(np.ceil(x - 1e-9))}) for x in r["taps"]]
        cands = sorted(set(itertools.product(*opts)))
        if common:
            cands = [k for k in cands if len(set(k)) == 1]
        best_i, tried_i = None, 0
        for key in cands:
            if key not in cache:
                n_i = net_at_taps(net, sets, {j: float(s) for j, s in enumerate(key)})
                if n_i is None:
                    cache[key] = None
                else:
                    g_i = orc.grid_from_net(n_i, sets.ibg)
                    cache[key] = (n_i, g_i, starts(n_i, sets, env, g_i))
            if cache[key] is None:
                continue
            n_i, g_i, sp_int = cache[key]
            ri = solve(n_i, sets, env, list(cost), hold=hold_d or None, grid=g_i, start_points=sp_int)
            tried_i += 1
            if ri.get("converged"):
                obj_i = float(np.dot(cost, ri["q_iface"]))
                if best_i is None or obj_i < best_i[2] - 1e-9:
                    best_i = (key, ri, obj_i)
        out.update(n_int_candidates=len(cands), n_int_solved=tried_i)
        if best_i is not None:
            key, ri, _ = best_i
            out.update(taps_int=list(key), dq_all_int=(np.asarray(ri["q_iface"]) - sets.q_base).tolist(),
                       binding_int=ri.get("binding"), reason_int="")
        else:
            out.update(taps_int=None, dq_all_int=None, reason_int="no floor/ceil tap combination accepted")
        return out

    return one


def maxbody(snapshot: Dict[str, Any], *, label: str, verbose: bool = True,
            ref_trafos: Optional[Sequence[int]] = None, n_dir: int = BODY_DIRECTIONS,
            chunk: int = 0, n_chunks: int = 1, mode: str = "individual",
            span: Optional[int] = None) -> Dict[str, Any]:
    """Maximum deliverable shape: the 3-D body of ``body`` with the coupler
    taps as continuous decision variables over their full range (``mode``
    individual: one offset per coupler; common: one offset for all), measured
    against the base flows at the captured taps.  Per direction: the support
    point with continuous taps (upper envelope) and, re-solved with the IBGs
    only at every floor/ceil combination of those taps, the best support point
    with whole tap steps (``dq_int``, a lower bound of the integer optimum).
    Chunk 0 also solves E1 +/- and E2 j +/- (others held at the pre-tap
    flows) the same way (``axes``): the individual capability with taps.
    The union over tap positions is not available at one operating point:
    each direction has its own taps."""
    if mode not in ("individual", "common"):
        raise ValueError(f"maxbody mode {mode!r}")
    net, sets, repro, env, g, chk, positions, sp = _setup(snapshot, label, ref_trafos)
    n_t = len(sets.trafos)
    own = [positions.index(k) for k in range(3)]
    hold_body = {k: float(sets.q_base[k]) for k in range(n_t) if k not in own}
    rng = tap_ranges(net, sets, span)
    common = mode == "common"
    one = _free_tap_solver(net, sets, env, g, sp, rng, common)

    D = body_directions(n_dir)
    rows = []
    for i in range(chunk, n_dir, n_chunks):
        cost = [0.0] * n_t
        for j, k in enumerate(own):
            cost[k] = -float(D[i, j])
        o = one(cost, hold_body)
        o["dq"] = None if o["dq_all"] is None else [float(o["dq_all"][k]) for k in own]
        if "dq_all_int" in o:
            o["dq_int"] = None if o["dq_all_int"] is None else [float(o["dq_all_int"][k]) for k in own]
        rows.append(dict(i=i, d=D[i].tolist(), **o))
    axes = []
    if chunk == 0:
        for pb in problems(n_t):
            if pb["kind"] == "E3":
                continue
            hold_d = ({k: float(sets.q_base[k]) for k in range(n_t) if k != pb["j"]}
                      if pb["kind"] == "E2" else None)
            o = one(pb["cost"], hold_d)

            def val(dq, pb=pb):
                if dq is None:
                    return None
                return float(np.sum(dq)) if pb["kind"] == "E1" else float(dq[pb["j"]])

            axes.append(dict(kind=pb["kind"], sign=pb["sign"], j=pb["j"],
                             transformer=(None if pb["j"] is None else positions[pb["j"]] + 1),
                             value=val(o["dq_all"]), value_int=val(o.get("dq_all_int")), **o))
    if verbose:
        print(f"  [{label}] maxbody {mode} chunk {chunk}/{n_chunks}: "
              f"{sum(1 for x in rows if x['dq'] is not None)}/{len(rows)} directions", flush=True)
    return dict(label=label, repro_mvar=repro, model_check=chk, q_base=sets.q_base.tolist(),
                positions=positions, boundary=sets.boundary, n_dir=n_dir, chunk=chunk,
                n_chunks=n_chunks, mode=mode, span=span, tap_ranges={int(j): list(v) for j, v in rng.items()},
                rows=rows, axes=axes)


def maxaxes(snapshot: Dict[str, Any], *, label: str, verbose: bool = True,
            ref_trafos: Optional[Sequence[int]] = None, mode: str = "individual",
            span: Optional[int] = None) -> Dict[str, Any]:
    """E1 +/- and E2 j +/- (the other interfaces held at the pre-tap flows)
    with the coupler taps as continuous variables (and the best whole-step
    point): the individual capability with taps, without the body directions.
    Any number of couplers (positions as in ``capability``)."""
    net, sets, repro, env, g, chk, positions, sp = _setup(snapshot, label, ref_trafos)
    n_t = len(sets.trafos)
    rng = tap_ranges(net, sets, span)
    one = _free_tap_solver(net, sets, env, g, sp, rng, mode == "common")
    rows = []
    for pb in problems(n_t):
        if pb["kind"] == "E3":
            continue
        hold_d = ({k: float(sets.q_base[k]) for k in range(n_t) if k != pb["j"]} if pb["kind"] == "E2" else None)
        o = one(pb["cost"], hold_d)

        def val(dq, pb=pb):
            if dq is None:
                return None
            return float(np.sum(dq)) if pb["kind"] == "E1" else float(dq[pb["j"]])

        rows.append(dict(kind=pb["kind"], sign=pb["sign"], j=pb["j"],
                         transformer=(None if pb["j"] is None else positions[pb["j"]] + 1),
                         value=val(o["dq_all"]), value_int=val(o.get("dq_all_int")), **o))
    if verbose:
        print(f"  [{label}] maxaxes {mode} span {span}: {sum(1 for r in rows if r['value'] is not None)}/{len(rows)}",
              flush=True)
    return dict(label=label, repro_mvar=repro, model_check=chk, q_base=sets.q_base.tolist(), positions=positions,
                boundary=sets.boundary, mode=mode, span=span,
                tap_ranges={int(j): list(v) for j, v in rng.items()}, rows=rows)


def maxregion(snapshot: Dict[str, Any], *, label: str, verbose: bool = True,
              ref_trafos: Optional[Sequence[int]] = None, n_angles: int = REGION_ANGLES,
              chunk: int = 0, n_chunks: int = 1, mode: str = "individual",
              span: Optional[int] = None) -> Dict[str, Any]:
    """2-D slices of the maximum deliverable shape (``region`` with free taps):
    for every pair of transformers (a, b), the others held at the pre-tap
    flows, the extreme change (dQ_a, dQ_b) in ``n_angles`` directions with the
    coupler taps as continuous variables (and the best whole-step point).
    Pair p of the pairs is computed when p % n_chunks == chunk."""
    net, sets, repro, env, g, chk, positions, sp = _setup(snapshot, label, ref_trafos)
    n_t = len(sets.trafos)
    rng = tap_ranges(net, sets, span)
    one = _free_tap_solver(net, sets, env, g, sp, rng, mode == "common")
    pairs = [(a, b) for a in range(n_t) for b in range(a + 1, n_t)]
    rows = []
    for p, (a, b) in enumerate(pairs):
        if p % n_chunks != chunk:
            continue
        hold = {k: float(sets.q_base[k]) for k in range(n_t) if k not in (a, b)}
        for i in range(n_angles):
            th = 2.0 * np.pi * i / n_angles
            cost = [0.0] * n_t
            cost[a], cost[b] = -float(np.cos(th)), -float(np.sin(th))
            o = one(cost, hold)
            dq, dqi = o["dq_all"], o.get("dq_all_int")
            rows.append(dict(a=a, b=b, ta=positions[a] + 1, tb=positions[b] + 1, angle_deg=360.0 * i / n_angles,
                             dqa=None if dq is None else float(dq[a]), dqb=None if dq is None else float(dq[b]),
                             dqa_int=None if dqi is None else float(dqi[a]),
                             dqb_int=None if dqi is None else float(dqi[b]), **o))
        if verbose:
            print(f"  [{label}] maxregion T{positions[a] + 1}-T{positions[b] + 1}: "
                  f"{sum(1 for x in rows[-n_angles:] if x['dqa'] is not None)}/{n_angles} directions", flush=True)
    return dict(label=label, repro_mvar=repro, model_check=chk, q_base=sets.q_base.tolist(), positions=positions,
                boundary=sets.boundary, mode=mode, span=span, chunk=chunk, n_chunks=n_chunks,
                tap_ranges={int(j): list(v) for j, v in rng.items()}, rows=rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--op", type=Path, action="append", required=True,
                    help="captured OP pickle (sts_boundary.save_op); repeatable")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from experiments.ch_12_case3_sts_support.sts_boundary import load_op
    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.op:
        snap = load_op(p)
        label = p.stem
        t0 = time.perf_counter()
        res = capability(snap, label=label)
        res["wall_s"] = time.perf_counter() - t0
        res["op"] = str(p)
        (a.out / f"{label}.json").write_text(json.dumps(res, indent=1, default=float), "utf-8")
        print(f"{label}: repro {res['repro_mvar']:.3f} Mvar, model check {res['model_check']}, "
              f"{res['n_ibg_active']} active IBGs, {res['wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
