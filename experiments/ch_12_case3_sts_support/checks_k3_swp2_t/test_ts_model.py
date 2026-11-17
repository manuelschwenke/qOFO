"""Checks of the 'ts' boundary model (TS included) before any run with it.

T1: base reproduces the captured state, OPF model check on the full net.
T2: free-tap model pinned at (+1, 0, -1) == fixed-tap OPF at those taps (hv buses are NOT references now).
T3: E1 +/- and three directions at the captured taps and with free taps: ideal sources vs TS included;
    the TS-model optimum is then re-checked in the true full net (PV machines, distributed slack, Q limits).
"""
import copy
import json
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2, opf_rect as orc  # noqa
from experiments.ch_12_case3_sts_support import sts_boundary as sb  # noqa
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths  # noqa

p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path(
    "results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
snap = K._snapshot(ops["W6"]["path"])
ref = [int(t) for t in snap["hv"].coupling_trafo_indices]


def var_for(model):
    var = v2.apply(snap, "ref", zones)
    var["boundary_shift_pu"] = K.shift_map("c+0.00")
    var["boundary_taps"] = "held"
    if model != "ideal":
        var["boundary_model"] = model
    return var


print("isolated flag of the ref variant:", v2.apply(snap, "ref", zones).get("isolated"))
M = {}
for model in ("ideal", "ts"):
    t0 = time.perf_counter()
    net, sets, repro, env, g, chk, positions, sp = ka._setup(var_for(model), "ref", ref)
    M[model] = (net, sets, env, g, sp)
    print(f"T1 {model:5s}: buses {g.nb}, refs {len(g.ref)}, repro {repro:.2e} Mvar, model check {chk}, "
          f"q_base {np.round(sets.q_base, 3)}, base admissible {sets.boundary['base_admissible']} ({time.perf_counter() - t0:.0f} s)")

# T2 pinned taps in the ts model
net, sets, env, g, sp = M["ts"]
combo = {0: 1.0, 1: 0.0, 2: -1.0}
n_i = ka.net_at_taps(net, sets, combo)
g_i = orc.grid_from_net(n_i, sets.ibg)
sp_i = ka.starts(n_i, sets, env, g_i)
for name, cost in (("E1+", [-1, -1, -1]), ("E1-", [1, 1, 1]), ("T1 imp/T2 exp", [-1, 1, 0])):
    a = ka.solve(n_i, sets, env, cost, grid=g_i, start_points=sp_i)
    b = ka.solve(net, sets, env, cost, grid=g, start_points=[(n, v, q, combo) for n, v, q in sp_i],
                 free_taps={j: (s, s) for j, s in combo.items()})
    if not (a.get("converged") and b.get("converged")):
        print(f"T2 {name}: fixed {a.get('converged')} {a.get('reason', '')[:60]} | pinned {b.get('converged')} {b.get('reason', '')[:60]}")
        continue
    da, db = np.asarray(a["q_iface"]), np.asarray(b["q_iface"])
    print(f"T2 {name:14s}: fixed {np.round(da - sets.q_base, 3)} pinned {np.round(db - sets.q_base, 3)} "
          f"max |diff| {np.max(np.abs(da - db)):.2e} Mvar")

# T3 ideal vs ts, captured and free taps; ts optimum re-checked in the true full net
cfg = snap["config"]
full0 = copy.deepcopy(snap["net"])
for s_ in full0.sgen.index:
    if s_ in full0.res_sgen.index and np.isfinite(full0.res_sgen.at[s_, "q_mvar"]):
        full0.sgen.at[s_, "q_mvar"] = float(full0.res_sgen.at[s_, "q_mvar"])
full0.controller = full0.controller.loc[[i for i, o in full0.controller["object"].items()
                                         if getattr(o, "sgen_idx", None) is None]].copy()
sb.make_plant(full0, cfg, distributed_slack=bool(cfg.distributed_slack)).advance()
qf0 = np.array([float(full0.res_trafo3w.at[t, "q_hv_mvar"]) for t in ref])


def true_full(q_ibg, taps):
    n = copy.deepcopy(full0)
    for s_, q in q_ibg.items():
        n.sgen.at[s_, "q_mvar"] = float(q)
    for j, sj in enumerate(taps or [0.0] * 3):
        n.trafo3w.at[ref[j], "tap_pos"] = float(n.trafo3w.at[ref[j], "tap_pos"]) + float(sj)
    sb.make_plant(n, cfg, distributed_slack=bool(cfg.distributed_slack)).advance()
    vm = n.res_bus.loc[sets.v_buses, "vm_pu"].to_numpy()
    q = np.array([float(n.res_trafo3w.at[t, "q_hv_mvar"]) for t in ref])
    return q - qf0, float(vm.min()), float(vm.max())


dirs = {"E1+": np.ones(3) / np.sqrt(3), "E1-": -np.ones(3) / np.sqrt(3), "T2 alone+": np.array([0, 1.0, 0]),
        "T1>T2": np.array([1.0, -1.0, 0]) / np.sqrt(2)}
for name, D in dirs.items():
    cost = list(-D)
    line = f"T3 {name:9s}"
    for model in ("ideal", "ts"):
        net, sets, env, g, sp = M[model]
        rng = ka.tap_ranges(net, sets)
        tap_sp = [s_ for s_ in (ka.tap_start(net, sets, g, f"tap{o:+d}", {j: float(o) for j in range(3)})
                                for o in ka.TAP_START_OFFSETS) if s_ is not None]
        for lab, kw, spts in (("fixed", {}, sp), ("free", dict(free_taps=rng), [(n_, v_, q_, {}) for n_, v_, q_ in sp] + tap_sp)):
            r = ka.solve(net, sets, env, cost, grid=g, start_points=spts, **kw)
            if not r.get("converged"):
                line += f" | {model}/{lab}: n/a"
                continue
            val = float(np.dot(np.asarray(r["q_iface"]) - sets.q_base, D))
            extra = ""
            if model == "ts":
                dq_f, vmin, vmax = true_full(r["q_ibg"], r.get("taps"))
                extra = f" (true full net {float(np.dot(dq_f, D)):.1f}, band [{vmin:.3f},{vmax:.3f}])"
            line += f" | {model}/{lab}: {val:.1f}{extra}"
    print(line, flush=True)
