import json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from experiments.ch_12_case3_sts_support import k3_swp2 as K
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
s = K._snapshot(ops["W6"]["path"])
c = s["controller"]
print("coupling trafos:", list(s["hv"].coupling_trafo_indices))
print("STS controller OLTC actuators:", list(c.config.oltc_trafo_indices))
cfg = s["config"]
for k in ("dso_gamma_oltc_q", "dso_g_w_oltc", "dso_oltc_g_w", "dso_gamma_oltc_q_per_area"):
    if hasattr(cfg, k): print(k, getattr(cfg, k))
print([k for k in vars(cfg) if "oltc" in k.lower()][:20])
