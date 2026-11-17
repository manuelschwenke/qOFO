import json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path("results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
snap = K._snapshot(ops["W6"]["path"]); full = snap["net"]
for v in ("ref", "split_conc_T1", "Z0.5"):
    var = v2.apply(snap, v, zones); var["boundary_shift_pu"] = K.shift_map("c+0.00"); var["boundary_taps"] = "held"
    net, sets, _ = ka.layer_a_net(var, ref_trafos=[int(t) for t in snap["hv"].coupling_trafo_indices])
    extra_bus = sorted(set(net.bus.index) - set(full.bus.index))
    ibg = sets.ibg
    moved = [s for s in ibg if s not in full.sgen.index or int(full.sgen.at[s, "bus"]) != int(net.sgen.at[s, "bus"])]
    dline = [li for li in net.line.index if li not in full.line.index or abs(float(net.line.at[li, "x_ohm_per_km"]) - float(full.line.at[li, "x_ohm_per_km"])) > 1e-12]
    print(f"{v}: iso buses not in full {extra_bus[:6]} ({len(extra_bus)}); IBGs {len(ibg)}, moved/new {moved[:6]} ({len(moved)}); lines changed {len(dline)}; "
          f"edits {[e for e, _ in v2.ALL[v]['edits']]}")
cfg = snap["config"]
print("distributed_slack", cfg.distributed_slack, "enforce_q_lims_plant", cfg.enforce_q_lims_plant, "gens", len(full.gen), "ext_grids", len(full.ext_grid))
