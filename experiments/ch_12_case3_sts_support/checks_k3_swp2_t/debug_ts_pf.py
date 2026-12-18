import json, warnings, logging, copy; warnings.filterwarnings("ignore"); logging.getLogger("pyomo").setLevel(logging.ERROR)
from pathlib import Path
import numpy as np, pandapower as pp, pyomo.environ as pyo
from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2, opf_rect as orc
from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
zones = {int(k): int(v) for k, v in json.loads(Path("results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
snap = K._snapshot(ops["W6"]["path"]); ref = [int(t) for t in snap["hv"].coupling_trafo_indices]
var = v2.apply(snap, "ref", zones); var["boundary_shift_pu"] = K.shift_map("c+0.00"); var["boundary_taps"] = "held"; var["boundary_model"] = "ts"
net, sets, repro, env, g, chk, positions, sp = ka._setup(var, "ref", ref)
rng = ka.tap_ranges(net, sets)
D = np.ones(3) / np.sqrt(3)
name, v0, q0 = sp[0]
m = orc.build(net, g, ibg_bounds=env, v_buses=sets.v_buses, band=sets.band, lines=sets.lines, trafos=sets.trafos,
              cost=list(-D), v_init=v0, q_init=q0, free_taps={j: (lo, hi, 0.0) for j, (lo, hi) in rng.items()})
info = orc.solve_ipopt(m)
V, q = orc.solution(m, g); taps = orc.taps_solution(m)
print("ipopt", info["status"], "taps", {j: round(s, 3) for j, (s, w) in taps.items()})
n = copy.deepcopy(net)
for s_, qq in q.items(): n.sgen.at[s_, "q_mvar"] = qq
for j, (sj, _) in taps.items(): n.trafo3w.at[sets.trafos[j], "tap_pos"] = float(n.trafo3w.at[sets.trafos[j], "tap_pos"]) + sj
for init in ("auto", "flat", "dc"):
    for it in (10, 30, 100):
        try:
            pp.runpp(copy.deepcopy(n), calculate_voltage_angles=True, init=init, max_iteration=it); print(f"PF init={init} max_it={it}: converged"); break
        except Exception as e:
            print(f"PF init={init} max_it={it}: {type(e).__name__}")
# residual of the OPF point in pandapower's own equations: run 1 NR iteration from the OPF voltages with the ppc of n
n2 = copy.deepcopy(n)
try:
    pp.runpp(n2, calculate_voltage_angles=True, max_iteration=100, init="flat", tolerance_mva=1e-6)
except Exception as e:
    print("flat 100:", type(e).__name__)
# compare ratio parameters in ppc for the tapped branches at the OPF taps
try:
    pp.runpp(n2, calculate_voltage_angles=True, max_iteration=1, init="flat")
except Exception:
    pass
from pandapower.pypower.idx_brch import TAP
for j, t in enumerate(sets.trafos):
    r_, end = orc.trafo3w_terminals(net, g, t)["hv"]
    print(f"T{j+1}: OPF w {taps[j][1]:.6f} -> ratio factor {1/taps[j][1]:.6f}; ppc TAP base {net._ppc['branch'][r_, TAP].real:.6f} new {n2._ppc['branch'][r_, TAP].real:.6f} ratio {n2._ppc['branch'][r_, TAP].real/net._ppc['branch'][r_, TAP].real:.6f}")
vm = np.abs(V); print("OPF |V| range on non-dead buses:", np.round(np.min(vm[vm > 0]), 3), np.round(np.max(vm), 3))
