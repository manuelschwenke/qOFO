"""Gate G1: compare limiter-OFF runs of the merged branch with the record runs, step by
step, within TOL (handover: every logged series equal to the record within 1e-9).

    python gate_compare.py ref NEW_VARIANT_DIR RECORD_VARIANT_DIR
    python gate_compare.py mc  NEW_CAMPAIGN SEED VARIANT RECORD_CAMPAIGN

ref compares <dir>/log.pkl over the steps of the shorter run; mc compares
runs/<seed>_<v>.json (outcome, n_records, metrics) and runs/<seed>_<v>.log.pkl.
Fields only one side has are listed, not failed (new logging of the merged code,
e.g. gen_plant_q_held, which is empty with the limiter off).  Timing fields
(wall/solve/elapsed/time_ms) are skipped.  Prints PASS/FAIL per comparison.
"""
import dataclasses
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # records unpickle from the repo

TOL = 1e-9
SKIP = ("wall", "solve_time", "solve_s", "elapsed", "_ms", "runtime", "cpu_time", "timing", "duration_s")


def _skip(name):
    n = name.lower()
    return any(s in n for s in SKIP)


def flat(obj, prefix, out):
    if obj is None:
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        # the instance's own attributes: older pickles lack fields added since
        for k, v in vars(obj).items():
            if not _skip(k):
                flat(v, f"{prefix}.{k}" if prefix else k, out)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not _skip(str(k)):
                flat(v, f"{prefix}[{k}]", out)
    elif isinstance(obj, (list, tuple)):
        if obj and all(isinstance(x, (int, float, bool, np.number)) and not isinstance(x, str) for x in obj):
            out[prefix] = np.asarray(obj, dtype=float)
        else:
            for i, v in enumerate(obj):
                flat(v, f"{prefix}[{i}]", out)
    elif isinstance(obj, np.ndarray):
        if obj.dtype.kind in "biuf":
            out[prefix] = obj.astype(float).ravel()
        elif obj.dtype.kind == "O":
            for i, v in enumerate(obj.ravel()):
                flat(v, f"{prefix}[{i}]", out)
    elif isinstance(obj, (bool, int, float, np.number)):
        out[prefix] = np.asarray([float(obj)])
    elif hasattr(obj, "__dict__") and not isinstance(obj, (str, bytes)):
        for k, v in vars(obj).items():
            if not k.startswith("_") and not _skip(k):
                flat(v, f"{prefix}.{k}", out)


def compare_logs(new, rec, label):
    n = min(len(new), len(rec))
    worst = {}
    only = set()
    for i in range(n):
        a, b = {}, {}
        flat(new[i], "", a)
        flat(rec[i], "", b)
        only |= set(a) ^ set(b)
        for k in set(a) & set(b):
            x, y = a[k], b[k]
            top = k.split("[")[0].split(".")[0] if k else k
            if x.shape != y.shape:
                worst[top] = max(worst.get(top, 0.0), math.inf)
                continue
            both_nan = np.isnan(x) & np.isnan(y)
            d = np.abs(x - y)
            d[both_nan] = 0.0
            d[np.isnan(d)] = math.inf
            m = float(d.max()) if d.size else 0.0
            if m > worst.get(top, -1.0):
                worst[top] = m
    bad = {k: v for k, v in worst.items() if v > TOL}
    tops_only = sorted({k.split("[")[0].split(".")[0] for k in only})
    print(f"{'PASS' if not bad else 'FAIL'} {label}: {n} steps compared "
          f"(new {len(new)}, record {len(rec)}); max |diff| over all fields "
          f"{max(worst.values()) if worst else 0.0:.3g}")
    for k, v in sorted(bad.items(), key=lambda kv: -kv[1])[:25]:
        print(f"     {k}: {v:.3g}")
    if tops_only:
        print(f"     fields on one side only: {tops_only}")
    return not bad


def load(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def main():
    mode = sys.argv[1]
    if mode == "ref":
        new, rec = Path(sys.argv[2]), Path(sys.argv[3])
        ok = compare_logs(load(new / "log.pkl"), load(rec / "log.pkl"), f"{new.parent.name}/{new.name}")
    else:
        new, seed, v, rec = Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
        a = json.loads((new / "runs" / f"{seed}_{v}.json").read_text())
        b = json.loads((rec / "runs" / f"{seed}_{v}.json").read_text())
        ok = a["outcome"] == b["outcome"] and a["n_records"] == b["n_records"]
        md = {}

        def walk(x, y, key):
            if isinstance(x, dict) and isinstance(y, dict):
                for k in set(x) | set(y):
                    walk(x.get(k), y.get(k), f"{key}.{k}" if key else str(k))
            elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
                for i, (u, w) in enumerate(zip(x, y)):
                    walk(u, w, f"{key}[{i}]")
            elif isinstance(x, (int, float)) and isinstance(y, (int, float)) \
                    and not isinstance(x, bool) and not isinstance(y, bool):
                if not (math.isnan(x) and math.isnan(y)):
                    md[key] = abs(x - y)
            elif x != y:
                md[key] = math.inf
        walk(a.get("metrics") or {}, b.get("metrics") or {}, "")
        bad = {k: d for k, d in md.items() if d > TOL}
        ok = ok and not bad
        print(f"{'PASS' if ok else 'FAIL'} mc {seed} {v}: outcome {a['outcome']}/{b['outcome']}, "
              f"n_records {a['n_records']}/{b['n_records']}, metrics max |diff| "
              f"{max(md.values()) if md else 0.0:.3g}" + (f" bad {sorted(bad)[:8]}" if bad else ""))
        pa, pb = new / "runs" / f"{seed}_{v}.log.pkl", rec / "runs" / f"{seed}_{v}.log.pkl"
        if pa.exists() and pb.exists():
            ok = compare_logs(load(pa), load(pb), f"mc {seed} {v} series") and ok
        else:
            print(f"     series not compared (log.pkl new {pa.exists()}, record {pb.exists()})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
