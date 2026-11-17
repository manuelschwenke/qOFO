import json, warnings, copy; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandapower as pp
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2, opf_rect as orc
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path("results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
snap = K._snapshot(ops["W2"]["path"]); ref = [int(t) for t in snap["hv"].coupling_trafo_indices]
var = v2.apply(snap, "ref", zones); var["boundary_shift_pu"] = K.shift_map("c+0.00"); var["boundary_taps"] = "held"
net, sets, _ = ka.layer_a_net(var, ref_trafos=ref)
g0 = orc.grid_from_net(net, sets.ibg)
print("model check at captured taps:", orc.check_model(net, g0, sets.trafos, sets.lines))
for j, t in enumerate(sets.trafos):
    r, end = orc.trafo3w_terminals(net, g0, t)["hv"]
    n0 = float(net.trafo3w.at[t, "tap_pos"]); step = float(net.trafo3w.at[t, "tap_step_percent"]) / 100
    for ds in (+1, -2, 0.5):
        n = copy.deepcopy(net); n.trafo3w.at[t, "tap_pos"] = n0 + ds
        pp.runpp(n, calculate_voltage_angles=True)
        g1 = orc.grid_from_net(n, sets.ibg)
        k = (1 + (n0 + ds) * step) / (1 + n0 * step)
        fb, tb = g0.f_bus[r], g0.t_bus[r]
        rat = dict(Yff=g1.Yf[r, fb] / g0.Yf[r, fb], Yft=g1.Yf[r, tb] / g0.Yf[r, tb],
                   Ytf=g1.Yt[r, fb] / g0.Yt[r, fb], Ytt=g1.Yt[r, tb] / g0.Yt[r, tb])
        D = (g1.Y - g0.Y).tocoo()
        changed = sorted({(int(a), int(b)) for a, b, x in zip(D.row, D.col, D.data) if abs(x) > 1e-12})
        print(f"T{j+1} (tap {n0:+.0f} -> {n0+ds:+.1f}) end={end} f=hv? {fb == int(g0.lk[int(net.trafo3w.at[t,'hv_bus'])])} "
              f"ref-bus f? {fb in g0.ref} | Yff x{abs(rat['Yff']):.6f} (1/k^2 {1/k**2:.6f}) Yft x{abs(rat['Yft']):.6f} "
              f"Ytf x{abs(rat['Ytf']):.6f} (1/k {1/k:.6f}) Ytt x{abs(rat['Ytt']):.6f}; Ybus entries changed {changed} (f={fb}, star={tb})")
