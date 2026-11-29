"""Would the plant OEL/UEL have bound in the Case 2 runs? Replay logged machine (P, Q, V) against the
capability curve the plant limiter would enforce (core.actuator_bounds.compute_generator_q_limits with
generator_parameters_for_type(type, sn, sn, 0), exactly as controller/gen_capability_limit.py of qOFO 5435cc1).

usage: python oel_check.py <label> <log.pkl> [<label> <log.pkl> ...]
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the rerun branch
from core.actuator_bounds import compute_generator_q_limits, generator_parameters_for_type  # noqa: E402

# zone arrays: 1 = [G10, G9, G1], 2 = [G3], 3 = [G4, G7]; G1 (slack) is limited separately to +-1200 Mvar
MACH = {(1, 0): ("G10", "Hydro", 1000.0), (1, 1): ("G9", "Nuclear", 1000.0),
        (2, 0): ("G3", "Nuclear", 800.0), (3, 0): ("G4", "Coal", 800.0), (3, 1): ("G7", "Coal", 700.0)}
PAR = {k: generator_parameters_for_type(t, sn, sn, 0.0) for k, (_, t, sn) in MACH.items()}
TOL = float(__import__("os").environ.get("OEL_TOL", "1e-4"))  # Mvar; G3 of the rerun (limiter tol 1e-4)

args = sys.argv[1:]
for label, path in zip(args[0::2], args[1::2]):
    log = pickle.load(open(path, "rb"))
    dt_min = (log[1].time_s - log[0].time_s) / 60.0
    res = {}
    for r in log:
        for (z, i), (name, _, sn) in MACH.items():
            try:
                p = float(r.zone_p_gen[z][i]); q = float(r.zone_q_gen[z][i]); v = float(r.zone_v_gen[z][i])
            except (KeyError, IndexError):
                continue
            if abs(p) < 1e-6 and abs(q) < 1e-6:      # out of service
                continue
            lo, hi = compute_generator_q_limits(PAR[(z, i)], p, v)
            over, under = q - hi, lo - q
            d = res.setdefault(name, dict(n=0, n_oel=0, n_uel=0, max_oel=0.0, max_uel=0.0, t_first=None, qmax=-1e9, qmin=1e9))
            d["n"] += 1
            d["qmax"] = max(d["qmax"], q); d["qmin"] = min(d["qmin"], q)
            if over > TOL:
                d["n_oel"] += 1; d["max_oel"] = max(d["max_oel"], over)
                d["t_first"] = d["t_first"] if d["t_first"] is not None else r.time_s / 60
            if under > TOL:
                d["n_uel"] += 1; d["max_uel"] = max(d["max_uel"], under)
                d["t_first"] = d["t_first"] if d["t_first"] is not None else r.time_s / 60
    print(f"== {label}  ({len(log)} steps of {dt_min * 60:.0f} s)")
    for name, d in res.items():
        flag = "" if (d["n_oel"] + d["n_uel"]) == 0 else "   <-- beyond the curve"
        print(f"   {name:4s} in service {d['n'] * dt_min:6.1f} min; Q {d['qmin']:7.1f}..{d['qmax']:6.1f} Mvar; "
              f"above OEL {d['n_oel'] * dt_min:6.1f} min (max {d['max_oel']:6.1f} Mvar); "
              f"below UEL {d['n_uel'] * dt_min:6.1f} min (max {d['max_uel']:6.1f} Mvar)"
              + (f"; first at {d['t_first']:.1f} min" if d["t_first"] is not None else "") + flag)
    sys.stdout.flush()
