import json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
from experiments.ch_12_case3_sts_support.sts_boundary import load_op, isolate
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
for w in ("W6", "W2"):
    s = load_op(Path(ops[w]["path"]))
    tr = [int(t) for t in s["hv"].coupling_trafo_indices]
    net = isolate(s)
    cols = [c for c in ("hv_bus","mv_bus","lv_bus","tap_side","tap_pos","tap_neutral","tap_min","tap_max","tap_step_percent","tap_changer_type","tap_at_star_point","vn_hv_kv","vn_mv_kv") if c in net.trafo3w.columns]
    print(w, tr); print(net.trafo3w.loc[tr, cols].to_string())
    c = s["config"]; print("oltc_init_v_target_pu", getattr(c, "oltc_init_v_target_pu", None))
