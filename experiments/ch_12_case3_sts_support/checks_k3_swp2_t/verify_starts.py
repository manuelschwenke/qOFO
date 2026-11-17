import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, sys
sys.path.insert(0, ".")
exec(open(__import__("os").path.join(__import__("os").path.dirname(__file__), "verify_freetap.py")).read().split('if __name__ == "__main__":')[0])
setup()
ka, orc, net, sets, env, g, sp = (G[k] for k in ("ka", "orc", "net", "sets", "env", "g", "sp"))
rng = ka.tap_ranges(net, sets)
fixed_starts = [ka.tap_start(net, sets, g, f"tap{o:+d}", {j: float(o) for j in range(3)}) for o in ka.TAP_START_OFFSETS]
for name, D in (("T1 imp + T2 exp", np.array([1, -1, 0]) / np.sqrt(2)), ("all import", np.ones(3) / np.sqrt(3)), ("T3 import", np.array([0, 0, 1.0]))):
    cost = list(-D); sc = max(np.max(np.abs(cost)), 1e-9)
    ds = ka.tap_start(net, sets, g, "tapdir", {j: float(np.clip(np.round(3 * cost[j] / sc), *rng[j])) for j in range(3)})
    r = ka.solve(net, sets, env, cost, grid=g, start_points=[(n, v, q, {}) for n, v, q in sp] + fixed_starts + [ds], free_taps=rng)
    print(f"== {name}: best {r.get('best_start')}")
    for t in r["starts"]:
        val = None if "q_iface" not in t else float(np.dot(np.asarray(t["q_iface"]) - sets.q_base, D))
        print(f"   {t['start']:7s} {str(t['status']):16s} {t['runtime_s']:6.1f} s  value {val if val is None else round(val, 2)}  acc {t.get('accepted')}  taps {np.round(t.get('taps', {}).get(0, np.nan), 2) if t.get('taps') else '-'},{np.round(t['taps'][1], 2) if t.get('taps') else ''},{np.round(t['taps'][2], 2) if t.get('taps') else ''}")
