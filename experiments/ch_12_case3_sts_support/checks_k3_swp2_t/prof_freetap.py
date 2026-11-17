import cProfile, pstats, io, warnings; warnings.filterwarnings("ignore")
import numpy as np, os
exec(open(__import__("os").path.join(__import__("os").path.dirname(__file__), "verify_freetap.py")).read().split('if __name__ == "__main__":')[0])
setup()
ka, orc, net, sets, env, g, sp = (G[k] for k in ("ka", "orc", "net", "sets", "env", "g", "sp"))
rng = ka.tap_ranges(net, sets)
cost = [-1.0, 1.0, 0.0]
pr = cProfile.Profile(); pr.enable()
r = ka.solve(net, sets, env, cost, grid=g, start_points=[(n, v, q, {}) for n, v, q in sp[:2]], free_taps=rng)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(18); print(s.getvalue()[:3500])
import time
t0 = time.perf_counter(); r2 = ka.solve(net, sets, env, cost, grid=g, start_points=sp[:2]); print("fixed-tap solve, 2 starts:", round(time.perf_counter() - t0, 2), "s")
