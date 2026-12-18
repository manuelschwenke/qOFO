import json, warnings, copy; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandapower as pp
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path("results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
snap = K._snapshot(ops["W6"]["path"]); ref = [int(t) for t in snap["hv"].coupling_trafo_indices]
for v in ("ref", "split_conc_T1", "Z0.5"):
    var = v2.apply(snap, v, zones); var["boundary_shift_pu"] = K.shift_map("c+0.00"); var["boundary_taps"] = "held"
    net, sets, _ = ka.layer_a_net(var, ref_trafos=ref)
    q0 = sets.q_base.copy()
    mv = [int(net.trafo3w.at[t, "mv_bus"]) for t in sets.trafos]
    v0 = net.res_bus.loc[mv, "vm_pu"].to_numpy()
    print(f"== {v} W6 (base Q {np.round(q0, 1)} Mvar, positive = import into the STS)")
    for j, t in enumerate(sets.trafos):
        for st in (+1, -1):
            n = copy.deepcopy(net); n.trafo3w.at[t, "tap_pos"] = int(n.trafo3w.at[t, "tap_pos"]) + st
            pp.runpp(n, calculate_voltage_angles=True)
            dq = np.array([float(n.res_trafo3w.at[x, "q_hv_mvar"]) for x in sets.trafos]) - q0
            dv = n.res_bus.loc[mv, "vm_pu"].to_numpy() - v0
            ld = float(n.res_trafo3w.loc[sets.trafos, "loading_percent"].max())
            print(f"  T{j+1} {st:+d} step: dQ = {np.round(dq, 1)}  sum {dq.sum():+.1f}  dV_MV {np.round(dv*1e3, 1)} e-3 pu  max winding {ld:.0f} %")
