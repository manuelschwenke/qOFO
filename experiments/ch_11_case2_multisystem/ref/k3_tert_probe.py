"""
K3-TERT stability probe evaluation: does the TS loop cycle at a given reserve weight?

The curvature that the reserve term adds, g_res (dQ_gen/du)^2 / Q_half^2, does not depend on r, so a calm
stretch shows the weight at which the AVR set-points start a period-2 cycle. Per machine, over the TS dispatches
(every 180 s) of the first ``--minutes`` minutes:

* ``flip_share``: share of consecutive set-point steps that reverse sign (period-2 signature, ~1 when cycling);
* ``step_late/step_early``: mean |step| of the last third over the first third (growth);
* ``r_start``, ``r_end``: reserve coordinate at the first and the last dispatch.

Usage::

    python -m experiments.ch_11_case2_multisystem.ref.k3_tert_probe RUN_DIR [RUN_DIR ...] [--minutes 30]

Author: Manuel Schwenke / Claude Code (2026-11-18)
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from experiments.ch_11_case2_multisystem.ref.k3_tert_screen import MACHINES, VARIANT_NAME, _fleet


def probe(log: list, minutes: float, t_ts: float = 180.0):
    recs = [r for r in log if float(r.time_s) <= 60.0 * minutes + 1e-6]
    # one sample per dispatch interval: the last record before the next dispatch
    by_k = {}
    for r in recs:
        by_k[int(float(r.time_s) // t_ts)] = r
    disp = [by_k[k] for k in sorted(by_k)]
    out = []
    for z, names in MACHINES.items():
        V = np.array([np.asarray(r.zone_v_gen.get(z, np.full(len(names) + 1, np.nan)), float)[:len(names)]
                      for r in disp])
        Rr = []
        for r in disp:
            f = _fleet(r, z)
            if f is None:
                Rr.append(np.full(len(names), np.nan))
                continue
            q, lo, hi, keep = (x[:len(names)] for x in f)
            half = 0.5 * (hi - lo)
            Rr.append(np.where(keep & (half > 1e-6), (q - 0.5 * (hi + lo)) / np.where(half > 1e-6, half, 1), np.nan))
        Rr = np.vstack(Rr)
        for i, m in enumerate(names):
            d = np.diff(V[:, i])
            d = d[np.isfinite(d) & (np.abs(d) > 1e-6)]
            flips = float(np.mean(np.sign(d[1:]) != np.sign(d[:-1]))) if d.size > 2 else float("nan")
            n3 = max(1, d.size // 3)
            growth = (float(np.mean(np.abs(d[-n3:])) / np.mean(np.abs(d[:n3])))
                      if d.size >= 3 and np.mean(np.abs(d[:n3])) > 0 else float("nan"))
            out.append(dict(area=z, machine=m, n_steps=int(d.size), flip_share=flips,
                            step_mean_mpu=float(np.mean(np.abs(d)) * 1e3) if d.size else float("nan"),
                            step_late_over_early=growth,
                            r_start=float(Rr[0, i]), r_end=float(Rr[-1, i])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--minutes", type=float, default=30.0)
    a = ap.parse_args()
    import pandas as pd
    rows = []
    for rd in map(Path, a.runs):
        man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
        g = (man["parameters"].get("config_set") or {}).get("tso_g_res_sg", 0.0)
        for vdir in sorted(p for p in rd.iterdir() if p.is_dir() and (p / "log.pkl").exists()):
            with open(vdir / "log.pkl", "rb") as fh:
                log = pickle.load(fh)
            st = json.loads((vdir / "status.json").read_text(encoding="utf-8")).get("status")
            for r in probe(log, a.minutes):
                rows.append(dict(g_res=g, variant=VARIANT_NAME.get(vdir.name, vdir.name), status=st, **r))
    df = pd.DataFrame(rows).sort_values(["variant", "g_res", "area", "machine"])
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
