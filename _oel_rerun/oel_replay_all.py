"""Replay check of every rerun run (handover step 2): per run, minutes beyond the capability curve the plant limiter
enforces (core.actuator_bounds.compute_generator_q_limits with generator_parameters_for_type(type, sn, sn, 0), as
controller/gen_capability_limit.py of this branch), at 1e-4 Mvar (the limiter's tolerance) and 0.5 Mvar (its loose
tolerance after n_tight re-solves), and minutes held at the OEL / UEL from records.gen_plant_q_held.
Same machine table and replay as oel_check_g3.py / plant_oel_check_2026-11-28/oel_mc.py.

usage: python oel_replay_all.py OUT_CSV LABEL=GLOB [LABEL=GLOB ...]      (GLOB of log.pkl files)
"""
import csv
import glob
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = str(Path(__file__).resolve().parents[1])
MACH = {(1, 0): ("G10", "Hydro", 1000.0), (1, 1): ("G9", "Nuclear", 1000.0),
        (2, 0): ("G3", "Nuclear", 800.0), (3, 0): ("G4", "Coal", 800.0), (3, 1): ("G7", "Coal", 700.0)}
HELD = {1: ["G10", "G9", "G1"], 2: ["G3"], 3: ["G4", "G7"]}


def job(args):
    label, path = args
    sys.path.insert(0, ROOT)
    from core.actuator_bounds import compute_generator_q_limits, generator_parameters_for_type
    par = {k: generator_parameters_for_type(t, sn, sn, 0.0) for k, (_, t, sn) in MACH.items()}
    try:
        log = pickle.load(open(path, "rb"))
    except Exception as exc:                      # noqa: BLE001
        return dict(set=label, run=path, error=f"{type(exc).__name__}: {exc}")
    dt = (log[1].time_s - log[0].time_s) / 60.0 if len(log) > 1 else 20.0 / 60.0
    row = dict(set=label, run=path, n=len(log), beyond_1e4_min=0.0, beyond_05_min=0.0, beyond_max=0.0,
               beyond_machines="", held_oel_min=0.0, held_uel_min=0.0, held_machines="", no_held_field=0)
    bey, held = set(), set()
    for r in log:
        for (z, i), (name, _, sn) in MACH.items():
            try:
                p = float(r.zone_p_gen[z][i]); q = float(r.zone_q_gen[z][i]); v = float(r.zone_v_gen[z][i])
            except (KeyError, IndexError, TypeError):
                continue
            if abs(p) < 1e-6 and abs(q) < 1e-6:
                continue
            lo, hi = compute_generator_q_limits(par[(z, i)], p, v)
            ex = max(q - hi, lo - q)
            if ex > 1e-4:
                row["beyond_1e4_min"] += dt; bey.add(name)
                row["beyond_max"] = max(row["beyond_max"], ex)
            if ex > 0.5:
                row["beyond_05_min"] += dt
        h = getattr(r, "gen_plant_q_held", None)
        if h is None:
            row["no_held_field"] += 1
            continue
        for z, arr in h.items():
            for i, x in enumerate(np.asarray(arr)):
                if x > 0:
                    row["held_oel_min"] += dt; held.add(HELD[z][i] + "+")
                elif x < 0:
                    row["held_uel_min"] += dt; held.add(HELD[z][i] + "-")
    row["beyond_machines"] = " ".join(sorted(bey)); row["held_machines"] = " ".join(sorted(held))
    return row


if __name__ == "__main__":
    out = Path(sys.argv[1])
    jobs = []
    for a in sys.argv[2:]:
        label, g = a.split("=", 1)
        files = sorted(glob.glob(g))
        assert files, a
        jobs += [(label, f) for f in files]
    rows = []
    with Pool(12) as pool:
        for k, r in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            rows.append(r)
            if k % 100 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    keys = ["set", "run", "n", "beyond_1e4_min", "beyond_05_min", "beyond_max", "beyond_machines", "held_oel_min",
            "held_uel_min", "held_machines", "no_held_field", "error"]
    rows.sort(key=lambda x: (x["set"], x["run"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"\n{len(rows)} runs -> {out}")
    sets = sorted({r["set"] for r in rows})
    for s in sets:
        rr = [r for r in rows if r["set"] == s]
        err = [r for r in rr if r.get("error")]
        ok = [r for r in rr if not r.get("error")]
        b4 = [r for r in ok if r["beyond_1e4_min"] > 0]
        b5 = [r for r in ok if r["beyond_05_min"] > 0]
        hd = [r for r in ok if r["held_oel_min"] + r["held_uel_min"] > 0]
        nf = sum(r["no_held_field"] for r in ok)
        bmax = max([r["beyond_max"] for r in ok] or [0.0])
        print(f"{s:10s} runs {len(rr):4d}  errors {len(err)}  beyond >1e-4 Mvar: {len(b4)} runs "
              f"(max {bmax:.4f} Mvar)  beyond >0.5 Mvar: {len(b5)} runs  held: {len(hd)} runs "
              f"(OEL {sum(r['held_oel_min'] for r in ok):.1f} min, UEL {sum(r['held_uel_min'] for r in ok):.1f} min)  "
              f"records without held-field {nf}")
