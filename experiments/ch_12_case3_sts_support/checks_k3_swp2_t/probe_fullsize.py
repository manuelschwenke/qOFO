import json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from experiments.ch_12_case3_sts_support import k3_swp2 as K
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
snap = K._snapshot(ops["W6"]["path"]); n = snap["net"]
print("buses", len(n.bus), "in service", int(n.bus.in_service.sum()), "lines", len(n.line), "trafo", len(n.trafo), "trafo3w", len(n.trafo3w))
print("gens", n.gen[["bus", "vm_pu", "slack", "min_q_mvar", "max_q_mvar", "in_service"]].to_string())
print("ext_grid", len(n.ext_grid), "shunts", len(n.shunt), "sgens", len(n.sgen), "loads", len(n.load))
for tab in ("storage", "ward", "xward", "motor", "impedance", "svc", "dcline"):
    if tab in n and len(n[tab]): print(tab, len(n[tab]), int(n[tab].get("in_service", True).sum()))
print("controllers", [type(o).__name__ for o in n.controller["object"]][:12], len(n.controller))
