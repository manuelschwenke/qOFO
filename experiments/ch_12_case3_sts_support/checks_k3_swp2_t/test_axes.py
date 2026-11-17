import json, warnings, time; warnings.filterwarnings("ignore")
from pathlib import Path
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path("results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
snap = K._snapshot(ops["W6"]["path"]); ref = [int(t) for t in snap["hv"].coupling_trafo_indices]
var = v2.apply(snap, "split_conc_T1", zones); var["boundary_shift_pu"] = K.shift_map("c+0.00"); var["boundary_taps"] = "held"
t0 = time.perf_counter()
res = ka.maxbody(var, label="t", ref_trafos=ref, n_dir=8, chunk=0, n_chunks=8, mode="individual", verbose=False)
print(f"{time.perf_counter() - t0:.0f} s; body rows {len(res['rows'])}")
for a in res["axes"]:
    print(f"  {a['kind']} T{a['transformer'] or '-'} {a['sign']:+d}: value {a['value']}  int {a['value_int']}  taps {a.get('taps')}  int {a.get('taps_int')}  acc {a['n_accepted']}  {a['reason'][:60]}")
