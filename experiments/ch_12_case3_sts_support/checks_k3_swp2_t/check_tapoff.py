"""Unit checks 2c-2 and 2c-3 of the tap-offset plan (no OPF solved)."""
import json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path(
    "results/ch_12_case3_sts_support/0020_2026-11-13_161830_k3_swp2_k3_swp2_bshift_frontier/zones.json").read_text()).items()}
for w in ("W6", "W2"):
    snap = K._snapshot(ops[w]["path"])
    ref = [int(t) for t in snap["hv"].coupling_trafo_indices]
    res = {}
    for blk in ("c-0.02", "c+0.00", "c+0.02"):
        for s in (None, 0, -3, -2, -1, 1, 2, 3):
            var = v2.apply(snap, "ref", zones)
            var["boundary_shift_pu"] = K.shift_map(blk); var["boundary_taps"] = "held"
            if s is not None: var["tap_offset"] = s
            net, sets, _ = ka.layer_a_net(var, ref_trafos=ref)
            b = sets.boundary
            tp = [int(net.trafo3w.at[t, "tap_pos"]) for t in sets.trafos]
            mv = [float(net.res_bus.at[int(net.trafo3w.at[t, "mv_bus"]), "vm_pu"]) for t in sets.trafos]
            res[(blk, s)] = dict(tp=tp, mv=mv, q=sets.q_base.copy(), b=b)
    print(f"== {w}")
    for blk in ("c-0.02", "c+0.00", "c+0.02"):
        a, z = res[(blk, None)], res[(blk, 0)]
        print(f"{blk}: s=None vs s=0: |dq_base| {np.max(np.abs(a['q']-z['q'])):.2e}, tap {a['tp']} / {z['tp']}, "
              f"adm {a['b']['base_admissible']}/{z['b']['base_admissible']}")
        for s in (-3, -2, -1, 0, 1, 2, 3):
            r = res[(blk, s)]; b = r["b"]
            print(f"   s={s:+d} tap {r['tp']} (taps0 {b['tap_pos_taps0']})  MV {np.round(r['mv'],4)}  "
                  f"dMV vs s0 {np.round(np.array(r['mv'])-np.array(z['mv']),4)}  dq_tap {np.round(b['dq_tap_offset'],2)}  "
                  f"q_base==taps0 {np.allclose(r['q'], b['q_base_taps0'])}  adm {b['base_admissible']} {b['base_reason']}  "
                  f"vmon [{b['vm_mon_min_base']:.4f},{b['vm_mon_max_base']:.4f}]")
    c0 = np.array(res[("c+0.00", 0)]["mv"])
    for s in (1, 2):
        print(f"c+0.02 s=+{s} MV - c+0.00 s=0 MV: {np.round(np.array(res[('c+0.02', s)]['mv']) - c0, 4)}")
    print(f"c-0.02 s=-2 MV - c+0.00 s=0 MV: {np.round(np.array(res[('c-0.02', -2)]['mv']) - c0, 4)}")
