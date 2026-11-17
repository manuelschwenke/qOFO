"""Stiff-boundary check of the maximum deliverable shape (ref, W6, zero shift).

For characteristic directions D: the OPF support point of the isolated STS (ideal sources at the
coupler primaries) with the captured taps and with free individual taps (full range).  The same
IBG outputs and tap positions are then applied to the captured FULL benchmark net (TS machines PV
with distributed slack and Q limits, as the K3-ROB embedded plant), and the interface-flow change
there is compared with the isolated one.  Every sgen holds its captured actual output (no Q(V)
loops), so the full-net base reproduces the captured state.

Run from F:/qOFO_k3:  python fullgrid_check.py <out dir>
"""
import copy
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2  # noqa: E402
from experiments.ch_12_case3_sts_support import sts_boundary as sb  # noqa: E402
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path(
    "results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
snap = K._snapshot(ops["W6"]["path"])
cfg = snap["config"]
ref = [int(t) for t in snap["hv"].coupling_trafo_indices]
var = v2.apply(snap, "ref", zones)
var["boundary_shift_pu"] = K.shift_map("c+0.00")
var["boundary_taps"] = "held"
net, sets, repro, env, g, chk, positions, sp = ka._setup(var, "ref", ref)
rng = ka.tap_ranges(net, sets)
tap_sp = [s for s in (ka.tap_start(net, sets, g, f"tap{o:+d}", {j: float(o) for j in range(3)})
                      for o in ka.TAP_START_OFFSETS) if s is not None]

# full net: every sgen at its captured actual output, no IBG loops; TS machines and their controllers kept
full0 = copy.deepcopy(snap["net"])
for s in full0.sgen.index:
    if s in full0.res_sgen.index and np.isfinite(full0.res_sgen.at[s, "q_mvar"]):
        full0.sgen.at[s, "q_mvar"] = float(full0.res_sgen.at[s, "q_mvar"])
keep = [i for i, o in full0.controller["object"].items() if getattr(o, "sgen_idx", None) is None]
full0.controller = full0.controller.loc[keep].copy()
prim = [int(full0.trafo3w.at[t, "hv_bus"]) for t in sets.trafos]


def advance(n):
    sb.make_plant(n, cfg, distributed_slack=bool(cfg.distributed_slack)).advance()


advance(full0)
q_full0 = np.array([float(full0.res_trafo3w.at[t, "q_hv_mvar"]) for t in sets.trafos])
v_prim0 = full0.res_bus.loc[prim, "vm_pu"].to_numpy()
print(f"base: isolated q {np.round(sets.q_base, 2)}  full q {np.round(q_full0, 2)}  "
      f"(|diff| {np.max(np.abs(q_full0 - sets.q_base)):.3f} Mvar); primaries |V| {np.round(v_prim0, 4)}")


def in_full(q_ibg, taps):
    n = copy.deepcopy(full0)
    for s_, q in q_ibg.items():
        n.sgen.at[s_, "q_mvar"] = float(q)
    for j, sj in enumerate(taps or [0.0] * 3):
        t = sets.trafos[j]
        n.trafo3w.at[t, "tap_pos"] = float(n.trafo3w.at[t, "tap_pos"]) + float(sj)
    try:
        advance(n)
    except Exception as exc:  # noqa: BLE001
        return dict(ok=False, reason=f"pf: {type(exc).__name__}")
    q = np.array([float(n.res_trafo3w.at[t, "q_hv_mvar"]) for t in sets.trafos])
    vm = n.res_bus.loc[sets.v_buses, "vm_pu"].to_numpy()
    lo, hi = sets.band
    gq = []
    for gi in n.gen.index:
        if bool(n.gen.at[gi, "in_service"]):
            qg = float(n.res_gen.at[gi, "q_mvar"])
            gq.append(qg >= float(n.gen.at[gi, "max_q_mvar"]) - 1e-3 or qg <= float(n.gen.at[gi, "min_q_mvar"]) + 1e-3)
    return dict(ok=True, dq=(q - q_full0).tolist(), dv_prim=(n.res_bus.loc[prim, "vm_pu"].to_numpy() - v_prim0).tolist(),
                band_ok=bool(np.all(vm >= lo - 1e-5) and np.all(vm <= hi + 1e-5)),
                vm_min=float(vm.min()), vm_max=float(vm.max()), gens_at_qlim=int(sum(gq)))


dirs = {}
for k in range(3):
    e = np.zeros(3); e[k] = 1.0
    dirs[f"+T{k + 1}"], dirs[f"-T{k + 1}"] = e, -e
dirs["+all"], dirs["-all"] = np.ones(3) / np.sqrt(3), -np.ones(3) / np.sqrt(3)
for a in range(3):
    for b in range(a + 1, 3):
        e = np.zeros(3); e[a], e[b] = 1.0, -1.0
        dirs[f"T{a + 1}>T{b + 1}"], dirs[f"T{b + 1}>T{a + 1}"] = e / np.sqrt(2), -e / np.sqrt(2)

rows = []
for name, D in dirs.items():
    cost = list(-D)
    sc = max(np.max(np.abs(cost)), 1e-9)
    ds = ka.tap_start(net, sets, g, "tapdir", {j: float(np.clip(np.round(3 * cost[j] / sc), *rng[j])) for j in range(3)})
    for label, kw, spts in (("captured taps", {}, sp),
                            ("free taps", dict(free_taps=rng), [(n_, v_, q_, {}) for n_, v_, q_ in sp] + tap_sp + [ds])):
        r = ka.solve(net, sets, env, cost, grid=g, start_points=spts, **kw)
        if not r.get("converged"):
            rows.append(dict(direction=name, case=label, ok=False, reason=r.get("reason", "")[:80]))
            continue
        dq_iso = np.asarray(r["q_iface"]) - sets.q_base
        f = in_full(r["q_ibg"], r.get("taps"))
        row = dict(direction=name, case=label, taps=r.get("taps"), dq_iso=dq_iso.tolist(),
                   value_iso=float(np.dot(dq_iso, D)), **f)
        if f.get("ok"):
            row["value_full"] = float(np.dot(f["dq"], D))
            row["ratio"] = row["value_full"] / row["value_iso"] if abs(row["value_iso"]) > 1e-6 else None
        rows.append(row)
        print(f"{name:7s} {label:13s} iso {row['value_iso']:7.1f}  full {row.get('value_full', float('nan')):7.1f}  "
              f"ratio {row.get('ratio') or float('nan'):.3f}  taps {np.round(r.get('taps') or [0, 0, 0], 1)}  "
              f"dV_prim {np.round(np.array(f.get('dv_prim', [np.nan] * 3)) * 1e3, 1)} e-3  band in full {f.get('band_ok')} "
              f"[{f.get('vm_min', np.nan):.3f},{f.get('vm_max', np.nan):.3f}]  gens at Q limit {f.get('gens_at_qlim')}", flush=True)
(out / "fullgrid_check.json").write_text(json.dumps(dict(variant="ref", window="W6", q_base_iso=sets.q_base.tolist(),
                                                          q_base_full=q_full0.tolist(), rows=rows), indent=1, default=float),
                                         encoding="utf-8")
for case in ("captured taps", "free taps"):
    rr = [r["ratio"] for r in rows if r.get("case") == case and r.get("ratio") is not None]
    if rr:
        print(f"{case}: full / isolated support value: median {np.median(rr):.3f}, range {min(rr):.3f} .. {max(rr):.3f} "
              f"({len(rr)} directions); band violated in the full net: "
              f"{sum(1 for r in rows if r.get('case') == case and r.get('ok') and not r.get('band_ok'))}")
