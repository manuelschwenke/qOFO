import json, warnings, copy; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandapower as pp
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
for w in ("W6", "W2"):
    snap = K._snapshot(ops[w]["path"])
    full = snap["net"]
    print(w, "gens at Q limit in the capture:", [(int(g), round(float(full.res_gen.at[g, 'q_mvar']), 1), float(full.gen.at[g, 'max_q_mvar'])) for g in full.gen.index if full.gen.at[g, 'in_service'] and (abs(float(full.res_gen.at[g, 'q_mvar']) - float(full.gen.at[g, 'max_q_mvar'])) < 1e-3 or abs(float(full.res_gen.at[g, 'q_mvar']) - float(full.gen.at[g, 'min_q_mvar'])) < 1e-3)])
    n = ka.ts_model_net(snap)
    for s in n.sgen.index:
        if s in n.res_sgen.index and np.isfinite(n.res_sgen.at[s, "q_mvar"]):
            n.sgen.at[s, "q_mvar"] = float(n.res_sgen.at[s, "q_mvar"])
    n.controller = n.controller.iloc[0:0]
    vm0 = full.res_bus.vm_pu.copy()
    for it in (10, 30):
        try:
            nn = copy.deepcopy(n); pp.runpp(nn, calculate_voltage_angles=True, max_iteration=it)
            print(f"  {w} PF max_it {it}: converged, max |dV| to capture {float((nn.res_bus.vm_pu - vm0).abs().max()):.2e}, iterations {nn._ppc['iterations'] if 'iterations' in nn._ppc else '?'}")
            break
        except Exception as e:
            print(f"  {w} PF max_it {it}: {type(e).__name__}")
    print("  captured net converged flag:", full.converged, " controllers in capture:", sorted({type(o).__name__ for o in full.controller['object']}))
