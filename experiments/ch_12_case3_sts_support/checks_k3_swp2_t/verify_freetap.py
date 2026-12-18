"""V2: free-tap model pinned at (+1, 0, -1) = fixed-tap OPF at those taps.  V3: continuous taps vs integer enumeration."""
import json, itertools, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

G = {}

def setup():
    from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2, opf_rect as orc
    from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
    p = Path("results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json")
    ops = resolve_paths(json.loads(p.read_text("utf-8")), p)
    zones = {int(k): int(v) for k, v in json.loads(Path("results/ch_12_case3_sts_support/0027_2026-11-16_150650_k3_swp2_k3_swp2_tapoff/zones.json").read_text()).items()}
    snap = K._snapshot(ops["W6"]["path"]); ref = [int(t) for t in snap["hv"].coupling_trafo_indices]
    var = v2.apply(snap, "ref", zones); var["boundary_shift_pu"] = K.shift_map("c+0.00"); var["boundary_taps"] = "held"
    net, sets, repro, env, g, chk, positions, sp = ka._setup(var, "ref", ref)
    G.update(ka=ka, orc=orc, net=net, sets=sets, env=env, g=g, sp=sp)

def fixed_value(args):
    key, cost = args
    ka, net, sets, env = G["ka"], G["net"], G["sets"], G["env"]
    n_i = ka.net_at_taps(net, sets, {j: float(s) for j, s in enumerate(key)})
    if n_i is None:
        return key, None
    g_i = G["orc"].grid_from_net(n_i, sets.ibg)
    r = ka.solve(n_i, sets, env, cost, grid=g_i, start_points=ka.starts(n_i, sets, env, g_i))
    if not r.get("converged"):
        return key, None
    dq = np.asarray(r["q_iface"]) - sets.q_base
    return key, (float(np.dot(dq, -np.asarray(cost))), dq.tolist())

if __name__ == "__main__":
    setup()
    ka, orc, net, sets, env, g, sp = (G[k] for k in ("ka", "orc", "net", "sets", "env", "g", "sp"))
    # V2: pinned taps
    combo = {0: 1.0, 1: 0.0, 2: -1.0}
    n_i = ka.net_at_taps(net, sets, combo); g_i = orc.grid_from_net(n_i, sets.ibg); sp_i = ka.starts(n_i, sets, env, g_i)
    for name, cost in (("E1+", [-1, -1, -1]), ("E1-", [1, 1, 1]), ("T1 imp/T2 exp", [-1, 1, 0])):
        a = ka.solve(n_i, sets, env, cost, grid=g_i, start_points=sp_i)
        b = ka.solve(net, sets, env, cost, grid=g, start_points=[(n, v, q, combo) for n, v, q in sp_i],
                     free_taps={j: (s, s) for j, s in combo.items()})
        da, db = np.asarray(a["q_iface"]), np.asarray(b["q_iface"])
        print(f"V2 {name:14s}: fixed-tap OPF {np.round(da - sets.q_base, 3)}  pinned free-tap {np.round(db - sets.q_base, 3)}  "
              f"max |diff| {np.max(np.abs(da - db)):.2e} Mvar, taps {b.get('taps')}, accepted {b['accept']['ok']}")
    # V3: continuous vs enumeration
    rng = ka.tap_ranges(net, sets)
    fixed_starts = [ka.tap_start(net, sets, g, f"tap{o:+d}", {j: float(o) for j in range(3)}) for o in ka.TAP_START_OFFSETS]
    for name, D in (("T1 imp + T2 exp", np.array([1, -1, 0]) / np.sqrt(2)), ("T1 export", np.array([-1.0, 0, 0])),
                    ("all export", -np.ones(3) / np.sqrt(3))):
        cost = list(-D)
        sc = max(np.max(np.abs(cost)), 1e-9)
        ds = ka.tap_start(net, sets, g, "tapdir", {j: float(np.clip(np.round(3 * cost[j] / sc), *rng[j])) for j in range(3)})
        t0 = time.perf_counter()
        r = ka.solve(net, sets, env, cost, grid=g, start_points=[(n, v, q, {}) for n, v, q in sp] + fixed_starts + [ds],
                     free_taps=rng)
        dq = np.asarray(r["q_iface"]) - sets.q_base
        vc = float(np.dot(dq, D)); s = r["taps"]
        k0 = tuple(int(round(x)) for x in s)
        grid = [tuple(k0[j] + d[j] for j in range(3)) for d in itertools.product(range(-2, 3), repeat=3)]
        grid = [k for k in grid if all(rng[j][0] <= k[j] <= rng[j][1] for j in range(3))]
        with ProcessPoolExecutor(max_workers=10, initializer=setup) as ex:
            res = dict(ex.map(fixed_value, [(k, cost) for k in grid]))
        ok = {k: v for k, v in res.items() if v is not None}
        kb = max(ok, key=lambda k: ok[k][0])
        print(f"V3 {name:16s}: continuous {vc:7.2f} Mvar at taps {np.round(s, 2)} ({time.perf_counter()-t0:.0f} s); "
              f"rounded {k0}: {ok.get(k0, (None,))[0]}; best of {len(ok)}/{len(grid)} integer combos {ok[kb][0]:7.2f} at {kb}; "
              f"captured taps (0,0,0): {ok.get((0,0,0), (None,))[0]}")
