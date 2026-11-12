"""K3-SWP2 Layer A: network capability of the selected STS at the fixed
boundary, by AC optimal power flow -- no controller, no weights.

Design: docs/architecture/2026-11-12_ch11_k3_swp2_redesign.md (Z:\\Python_Projekte\\qOFO).

Model: the isolated STS of ``sts_boundary.isolate`` (ext_grids at the coupler
primaries at the window's boundary phasors), profile P held, taps and tertiary
banks held, plant-side controllers removed.  Decision variables are the
reactive outputs of the STS IBGs within the plant envelope
(``der_qv_local_loop._qv_capability`` at their P, the function the controller
bounds mirror).  Constraints: AC power flow, the STS voltage band on the
controller's monitored buses, line loading <= 100 % on the controller's lines,
coupling-transformer winding loading <= 100 % (all three windings).

Problems (interface Q = ``res_trafo3w.q_hv_mvar``, positive = import):
  E1 +/-   max / min  sum_j Q_j                       (split between transformers free)
  E2 j+/-  max / min  Q_j  with Q_k held at base, k != j   (individual control)
  E3 j+/-  max / min  Q_j  with the others free        (the marginal bound CAIR approximates)

Every optimum is accepted only if an independent AC power flow of the net with
the IBG outputs fixed at the optimum reproduces it and satisfies the
admissibility rule of ``metrics_sts`` (band on the monitored buses, line and
winding loading <= 100 %).  Two starts (init "pf" from the base state and
"flat"); the spread between accepted optima is reported.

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
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandapower as pp

from controller.der_qv_local_loop import _qv_capability

#: admissibility tolerances, the rule of metrics_sts (margin >= 0, loading <= 100 %)
LOADING_LIMIT_PCT = 100.0
V_TOL_PU = 1e-5            # acceptance: margin >= -V_TOL_PU
LOAD_TOL_PCT = 0.05        # acceptance: loading <= 100 + LOAD_TOL_PCT
REPRO_TOL_MVAR = 0.5       # acceptance PF against the OPF interface flows
#: binding-limit detection at the optimum
BIND_V_PU = 2e-4
BIND_Q_MVAR = 0.05
BIND_LOAD_PCT = 99.5
HOLD_TOL_MVAR = 0.05       # E2: held interfaces within +/- this of base
FREE_Q_MVAR = 1e4
STARTS = ("pf", "flat")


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


def _band(snapshot: Dict[str, Any]) -> tuple:
    """The STS voltage band of the captured controller (else of the config)."""
    ctrl = snapshot.get("controller")
    c = getattr(ctrl, "config", None)
    if c is not None and hasattr(c, "v_min_pu"):
        return float(c.v_min_pu), float(c.v_max_pu)
    cfg = snapshot.get("config")
    if cfg is not None and hasattr(cfg, "dso_v_min_pu"):
        return float(cfg.dso_v_min_pu), float(cfg.dso_v_max_pu)
    raise ValueError("snapshot has neither a controller nor a config with the STS band")


def _freeze_loads(n, vm) -> None:
    """Voltage-dependent loads -> constant power at the voltages ``vm`` (bus ->
    pu).  The OPF then sees the loads the AC power flow sees at that state; the
    caller iterates until the acceptance power flow reproduces the optimum."""
    if not len(n.load):
        return
    cols = ("const_z_p_percent", "const_i_p_percent", "const_z_q_percent", "const_i_q_percent")
    for c in cols:
        if c not in n.load.columns:
            n.load[c] = 0.0
    v = n.load.bus.map(lambda b: float(vm[b])).to_numpy()
    zp, ip = n.load.const_z_p_percent.to_numpy() / 100, n.load.const_i_p_percent.to_numpy() / 100
    zq, iq = n.load.const_z_q_percent.to_numpy() / 100, n.load.const_i_q_percent.to_numpy() / 100
    n.load["p_mw"] = n.load.p_mw.to_numpy() * (zp * v ** 2 + ip * v + (1 - zp - ip))
    n.load["q_mvar"] = n.load.q_mvar.to_numpy() * (zq * v ** 2 + iq * v + (1 - zq - iq))
    for c in cols:
        n.load[c] = 0.0


def layer_a_net(snapshot: Dict[str, Any], band: Optional[tuple] = None):
    """Isolated STS without plant controllers, IBGs at their actual outputs,
    base power flow solved.  Returns (net, Sets, repro) where ``repro`` is the
    deviation of the base interface flows from the snapshot's."""
    from experiments.ch_12_case3_sts_support.sts_boundary import isolate, sts_buses
    hv = snapshot["hv"]
    net = isolate(snapshot)
    trafos = [int(t) for t in hv.coupling_trafo_indices]
    q_snap = np.array([float(net.res_trafo3w.at[t, "q_hv_mvar"]) for t in trafos])
    # actual outputs (the Q(V) loops act on top of q_mvar), then no controllers
    for s in net.sgen.index:
        if s in net.res_sgen.index and np.isfinite(net.res_sgen.at[s, "q_mvar"]):
            net.sgen.at[s, "q_mvar"] = float(net.res_sgen.at[s, "q_mvar"])
    net.controller = net.controller.iloc[0:0]
    prim = [int(net.trafo3w.at[t, "hv_bus"]) for t in trafos]
    ext = []
    for b in prim:
        e = [int(i) for i in net.ext_grid.index if int(net.ext_grid.at[i, "bus"]) == b]
        if len(e) != 1:
            raise ValueError(f"primary bus {b}: {len(e)} ext_grids")
        ext.append(e[0])
    pv_and_slack = {int(b) for b in net.ext_grid.bus}
    lines = [int(li) for li in hv.line_indices
             if int(net.line.at[li, "from_bus"]) not in pv_and_slack
             and int(net.line.at[li, "to_bus"]) not in pv_and_slack]
    sets = Sets(ibg=[int(s) for s in hv.sgen_indices], trafos=trafos, ext=ext,
                v_buses=[int(b) for b in hv.bus_indices], lines=lines,
                band=band if band is not None else _band(snapshot))
    pp.runpp(net, calculate_voltage_angles=True)
    sets.q_base = np.array([float(net.res_trafo3w.at[t, "q_hv_mvar"]) for t in trafos])
    sets.p_base = np.array([float(net.res_trafo3w.at[t, "p_hv_mw"]) for t in trafos])
    repro = float(np.max(np.abs(sets.q_base - q_snap)))
    _ = sts_buses  # (inner buses are not monitored by the admissibility rule)
    return net, sets, repro


def envelope(net, sets: Sets) -> Dict[int, tuple]:
    """Plant reactive envelope (qmin, qmax) of every IBG at its present P."""
    out = {}
    for s in sets.ibg:
        sn = float(net.sgen.at[s, "sn_mva"])
        diag = str(net.sgen.at[s, "op_diagram"]) if "op_diagram" in net.sgen.columns else "VDE"
        p = float(net.sgen.at[s, "p_mw"])
        out[s] = tuple(float(x) for x in _qv_capability(sn, diag, p))
    return out


def _opf_net(net, sets: Sets, env: Dict[int, tuple], vm=None):
    """Copy of ``net`` with the OPF fields: IBG Q free in its envelope (P
    fixed), everything else fixed, the limits of the admissibility rule,
    loads frozen at the voltages ``vm`` (default: the base state)."""
    n = copy.deepcopy(net)
    _freeze_loads(n, net.res_bus.vm_pu if vm is None else vm)
    n.sgen["controllable"] = False
    for s in sets.ibg:
        p = float(n.sgen.at[s, "p_mw"])
        lo, hi = env[s]
        n.sgen.at[s, "controllable"] = True
        n.sgen.at[s, "min_p_mw"], n.sgen.at[s, "max_p_mw"] = p, p
        n.sgen.at[s, "min_q_mvar"], n.sgen.at[s, "max_q_mvar"] = lo, hi
    if len(n.load):
        n.load["controllable"] = False
    if len(n.gen):
        n.gen["controllable"] = False
    if len(n.storage):
        n.storage["controllable"] = False
    n.ext_grid["min_p_mw"], n.ext_grid["max_p_mw"] = -FREE_Q_MVAR, FREE_Q_MVAR
    n.ext_grid["min_q_mvar"], n.ext_grid["max_q_mvar"] = -FREE_Q_MVAR, FREE_Q_MVAR
    lo, hi = sets.band
    n.bus["min_vm_pu"], n.bus["max_vm_pu"] = 0.5, 1.5
    n.bus.loc[sets.v_buses, "min_vm_pu"] = lo
    n.bus.loc[sets.v_buses, "max_vm_pu"] = hi
    # Boundary voltage magnitudes held at the snapshot phasors: a non-controllable
    # ext_grid pins VMIN = VMAX = vm_pu (+/- delta) at its own bus only
    # (pandapower build_gen).  Tight bus limits must NOT be used for this:
    # pandapower copies the hv-bus limits onto the trafo3w star point
    # (build_bus._fill_auxiliary_buses), which would freeze the coupler flows.
    # Angles are held because every ext_grid bus is a REF bus.
    n.ext_grid["controllable"] = False
    n.line["max_loading_percent"] = 1e3
    n.line.loc[sets.lines, "max_loading_percent"] = LOADING_LIMIT_PCT
    n.trafo3w["max_loading_percent"] = 1e3
    n.trafo3w.loc[sets.trafos, "max_loading_percent"] = LOADING_LIMIT_PCT
    if len(n.trafo):
        n.trafo["max_loading_percent"] = 1e3
    n.poly_cost = n.poly_cost.iloc[0:0]
    return n


def _state(n, sets: Sets) -> Dict[str, Any]:
    return dict(
        q_iface=[float(n.res_trafo3w.at[t, "q_hv_mvar"]) for t in sets.trafos],
        p_iface=[float(n.res_trafo3w.at[t, "p_hv_mw"]) for t in sets.trafos],
        q_ibg={int(s): float(n.res_sgen.at[s, "q_mvar"]) for s in sets.ibg},
        vm={int(b): float(n.res_bus.at[b, "vm_pu"]) for b in sets.v_buses},
        vm_ext=[float(n.res_bus.at[int(n.ext_grid.at[e, "bus"]), "vm_pu"]) for e in sets.ext],
        va_ext=[float(n.res_bus.at[int(n.ext_grid.at[e, "bus"]), "va_degree"]) for e in sets.ext],
        line_loading={int(li): float(n.res_line.at[li, "loading_percent"]) for li in sets.lines},
        winding_loading=[float(n.res_trafo3w.at[t, "loading_percent"]) for t in sets.trafos],
    )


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


def accept(net, sets: Sets, q_ibg: Dict[int, float], q_opf: Sequence[float]) -> Dict[str, Any]:
    """Independent AC power flow with the IBG outputs fixed at ``q_ibg``; the
    admissibility rule of metrics_sts and the reproduction of ``q_opf``."""
    n = copy.deepcopy(net)
    for s, q in q_ibg.items():
        n.sgen.at[s, "q_mvar"] = float(q)
    try:
        pp.runpp(n, calculate_voltage_angles=True)
    except Exception as exc:  # noqa: BLE001 -- recorded, the point is rejected
        return dict(ok=False, reason=f"pf: {type(exc).__name__}")
    st = _state(n, sets)
    lo, hi = sets.band
    margin = min(min(v - lo, hi - v) for v in st["vm"].values())
    line = max(st["line_loading"].values(), default=0.0)
    wind = max(st["winding_loading"])
    repro = float(np.max(np.abs(np.asarray(st["q_iface"]) - np.asarray(q_opf))))
    ok = (margin >= -V_TOL_PU and line <= LOADING_LIMIT_PCT + LOAD_TOL_PCT
          and wind <= LOADING_LIMIT_PCT + LOAD_TOL_PCT and repro <= REPRO_TOL_MVAR)
    reason = "" if ok else ";".join(
        r for r, c in (("band", margin < -V_TOL_PU), ("line", line > LOADING_LIMIT_PCT + LOAD_TOL_PCT),
                       ("winding", wind > LOADING_LIMIT_PCT + LOAD_TOL_PCT),
                       ("repro", repro > REPRO_TOL_MVAR)) if c)
    return dict(ok=bool(ok), reason=reason, v_margin_min=float(margin), line_loading_max=float(line),
                winding_loading_max=float(wind), repro_mvar=repro, q_iface=st["q_iface"])


#: load-freezing iterations of one OPF (loads re-evaluated at the OPF voltages)
LOAD_ITERS = 4


def solve(net, sets: Sets, env: Dict[int, tuple], cost: Sequence[float],
          hold: Optional[Dict[int, float]] = None, init: str = "pf") -> Dict[str, Any]:
    """One OPF: minimise sum_j cost_j * q_ext_j (ext_grid injection = interface
    import) with the interfaces in ``hold`` (position -> Mvar) held.  The
    voltage-dependent loads are frozen at the latest voltages and the OPF is
    repeated until the acceptance power flow reproduces it (at most
    ``LOAD_ITERS`` passes)."""
    t0 = time.perf_counter()
    vm, out = None, None
    for it in range(LOAD_ITERS):
        n = _opf_net(net, sets, env, vm=vm)
        for j, e in enumerate(sets.ext):
            pp.create_poly_cost(n, e, "ext_grid", cp1_eur_per_mw=0.0,
                                cq1_eur_per_mvar=float(cost[j]))
            if hold and j in hold:
                n.ext_grid.at[e, "min_q_mvar"] = hold[j] - HOLD_TOL_MVAR
                n.ext_grid.at[e, "max_q_mvar"] = hold[j] + HOLD_TOL_MVAR
        try:
            pp.runopp(n, init=init, calculate_voltage_angles=True, verbose=False,
                      suppress_warnings=True)
        except Exception as exc:  # noqa: BLE001 -- recorded as not converged
            return dict(converged=False, reason=f"{type(exc).__name__}: {str(exc)[:120]}",
                        init=init, load_iters=it + 1, wall_s=time.perf_counter() - t0)
        st = _state(n, sets)
        q_ext = [float(n.res_ext_grid.at[e, "q_mvar"]) for e in sets.ext]
        out = dict(converged=True, init=init, q_ext=q_ext, binding=binding(st, sets, env), **st)
        out["accept"] = accept(net, sets, st["q_ibg"], st["q_iface"])
        out["load_iters"] = it + 1
        if out["accept"].get("repro_mvar", np.inf) <= REPRO_TOL_MVAR:
            break
        vm = n.res_bus.vm_pu.copy()
    out["wall_s"] = time.perf_counter() - t0
    return out


def ext_hold(net, sets: Sets, j: int) -> Dict[int, float]:
    """Ext_grid injections of the base state for every interface except j."""
    q = [float(net.res_ext_grid.at[e, "q_mvar"]) for e in sets.ext]
    return {k: q[k] for k in range(len(sets.ext)) if k != j}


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


def capability(snapshot: Dict[str, Any], *, label: str, starts: Sequence[str] = STARTS,
               verbose: bool = True) -> Dict[str, Any]:
    """All Layer A problems of one (variant) OP; per problem the best accepted
    optimum over the starts and their spread."""
    net, sets, repro = layer_a_net(snapshot)
    env = envelope(net, sets)
    rows = []
    for pb in problems(len(sets.trafos)):
        hold = ext_hold(net, sets, pb["j"]) if pb["kind"] == "E2" else None
        runs = [solve(net, sets, env, pb["cost"], hold=hold, init=i) for i in starts]
        good = [r for r in runs if r.get("converged") and r["accept"]["ok"]]

        def value(r):
            q = np.asarray(r["q_iface"]) - sets.q_base
            return float(q.sum()) if pb["kind"] == "E1" else float(q[pb["j"]])

        vals = [value(r) for r in good]
        best = None
        if good:
            best = good[int(np.argmax(vals))] if pb["sign"] > 0 else good[int(np.argmin(vals))]
        row = dict(label=label, kind=pb["kind"], sign=pb["sign"], j=pb["j"],
                   value=(value(best) if best else None),
                   spread=(float(max(vals) - min(vals)) if len(vals) > 1 else 0.0),
                   n_accepted=len(good), n_runs=len(runs),
                   binding=(best["binding"] if best else None),
                   dq=(list(np.asarray(best["q_iface"]) - sets.q_base) if best else None),
                   accept=(best["accept"] if best else None),
                   vm_ext_dev=(float(np.max(np.abs(np.asarray(best["vm_ext"])
                               - np.asarray([float(net.ext_grid.at[e, "vm_pu"]) for e in sets.ext]))))
                               if best else None),
                   va_ext_dev=(float(np.max(np.abs(np.asarray(best["va_ext"])
                               - np.asarray([float(net.ext_grid.at[e, "va_degree"]) for e in sets.ext]))))
                               if best else None),
                   runs=[dict(init=r["init"], converged=r.get("converged"),
                              reason=r.get("reason") or (r["accept"]["reason"] if r.get("converged") else ""),
                              value=(value(r) if r.get("converged") else None),
                              wall_s=r.get("wall_s")) for r in runs])
        rows.append(row)
        if verbose:
            v = "  n/a  " if row["value"] is None else f"{row['value']:8.1f}"
            print(f"  [{label}] {pb['kind']} j={pb['j']} {'+' if pb['sign'] > 0 else '-'}: {v} Mvar "
                  f"spread {row['spread']:.2f}  accepted {row['n_accepted']}/{row['n_runs']}  "
                  f"binding {row['binding']}", flush=True)
    return dict(label=label, repro_mvar=repro, q_base=sets.q_base.tolist(),
                p_base=sets.p_base.tolist(), band=list(sets.band),
                envelope={int(k): list(v) for k, v in env.items()},
                n_ibg_active=int(sum(1 for lo, hi in env.values() if hi - lo > 1e-6)),
                rows=rows)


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
        print(f"{label}: repro {res['repro_mvar']:.3f} Mvar, {res['n_ibg_active']} active IBGs, "
              f"{res['wall_s']:.0f} s -> {a.out / (label + '.json')}", flush=True)


if __name__ == "__main__":
    main()
