import json, warnings, logging; warnings.filterwarnings("ignore"); logging.getLogger("pyomo").setLevel(logging.ERROR)
from pathlib import Path
import numpy as np
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path("results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
snap = K._snapshot(ops["W6"]["path"]); ref = [int(t) for t in snap["hv"].coupling_trafo_indices]
var = v2.apply(snap, "ref", zones); var["boundary_shift_pu"] = K.shift_map("c+0.00"); var["boundary_taps"] = "held"; var["boundary_model"] = "ts"
net, sets, repro, env, g, chk, positions, sp = ka._setup(var, "ref", ref)
rng = ka.tap_ranges(net, sets)
tap_sp = [ka.tap_start(net, sets, g, f"tap{o:+d}", {j: float(o) for j in range(3)}) for o in ka.TAP_START_OFFSETS]
print("tap starts:", [None if t is None else (t[0], bool(np.isnan(t[1]).any())) for t in tap_sp])
D = np.ones(3) / np.sqrt(3)
r = ka.solve(net, sets, env, list(-D), grid=g, start_points=[(n, v, q, {}) for n, v, q in sp] + [t for t in tap_sp if t], free_taps=rng)
for t in r["starts"]:
    print(t["start"], t["status"], round(t.get("runtime_s") or 0, 1), t.get("accepted"), (t.get("reason") or "")[:60], t.get("taps"),
          None if "q_iface" not in t else round(float(np.dot(np.asarray(t["q_iface"]) - sets.q_base, D)), 1))

import copy, pandapower as pp
best = [t for t in r["starts"] if t["start"] == "base"][0]
m_taps = best["taps"]
# re-solve base start only to get q_ibg and V
r2 = ka.solve(net, sets, env, list(-D), grid=g, start_points=[(n, v, q, {}) for n, v, q in sp[:1]], free_taps=rng)
print("r2 converged", r2.get("converged"), r2.get("reason", "")[:80])
