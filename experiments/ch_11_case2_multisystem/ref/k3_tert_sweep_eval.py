"""
K3-TERT sweep evaluation (Ch 11 ``ch:case_sts:tertiary``): what does the reserve term g_res buy, and at what cost,
in the stressed situations K0-K3 under OFO (O2) and OFO+ (O3)?

Reads every given ``run_ref`` folder (the g_res = 0 screen runs and the sweep runs; g_res from the manifest's
``config_set``) and writes one row per (scenario, variant, g_res):

* benefit -- ``t_lim_min``: longest time any machine spends at |r| >= 0.95, ``t_over_min``: at r > 1 (beyond the
  capability band), ``r_peak``: largest |r|, ``rsym_mean``: symmetric reserve sum_i min(Q_max-Q, Q-Q_min) [Mvar],
  ``rp_min_a<z>`` / ``rm_min_a<z>``: lowest area reserve R+ / R- (``eq:setup:metrics:reserve``);
* value -- ``ev_post_a<z>``: mean measured RMS voltage error of area z in the 30 min after the last disturbance
  (E2 pattern: line or tie opening at 241:00), ``vmin_post``: lowest measured TS voltage in that window;
* cost -- ``e_v``, ``e_v_a<z>``, ``worst_a<z>``, ``t_out_a<z>`` (``eq:case3:ev``, from ``metrics.json``), AVR
  travel, TS taps, bank operations, ``u_q_sts`` (mean over STSs), ``f_v_sts`` (mean), coupler taps;
* accounting -- ``q_<source>_a<z>``: time-mean reactive output per source {SG, TS-DER, MSC/MSR, STS, Ties} of
  area z over the stress window (from the first disturbance at 30:40) [Mvar].

Usage::

    python -m experiments.ch_11_case2_multisystem.ref.k3_tert_sweep_eval RUN_DIR ... --out CSV

Author: Manuel Schwenke / Claude Code (2026-11-18)
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np

from experiments.ch_11_case2_multisystem.ref.k3_tert_screen import MACHINES, R_LIMIT, VARIANT_NAME, _fleet

T_STRESS_S = 30 * 60 + 40          # first disturbance of every candidate (E2 timing)
T_LAST_S = 240 * 60 + 60           # last disturbance (line / tie opening)
POST_S = 30 * 60
SOURCES = ("SG", "TS-DER", "MSC/MSR", "STS", "Ties")


def log_metrics(log: list) -> Dict[str, float]:
    t = np.array([float(r.time_s) for r in log])
    dt_min = float(np.median(np.diff(t))) / 60.0
    out: Dict[str, float] = {}
    t_lim, t_over, r_peak, rsym = 0.0, 0.0, 0.0, np.zeros(len(log))
    for z, names in MACHINES.items():
        R = []
        for k, r in enumerate(log):
            f = _fleet(r, z)
            if f is None:
                R.append(np.full(len(names), np.nan))
                continue
            q, lo, hi, keep = (x[:len(names)] for x in f)
            half = 0.5 * (hi - lo)
            ok = keep & (half > 1e-6)
            R.append(np.where(ok, (q - 0.5 * (hi + lo)) / np.where(half > 1e-6, half, 1.0), np.nan))
            rsym[k] += float(np.sum(np.where(keep, np.minimum(hi - q, q - lo), 0.0)))
        R = np.vstack(R)
        for i, m in enumerate(names):
            ri = R[:, i]
            if np.all(np.isnan(ri)):
                continue
            tl = float(np.nansum(np.abs(ri) >= R_LIMIT) * dt_min)
            out[f"t_lim_{m}"] = tl
            out[f"rmax_{m}"] = float(np.nanmax(ri))
            out[f"rmin_{m}"] = float(np.nanmin(ri))
            t_lim = max(t_lim, tl)
            t_over = max(t_over, float(np.nansum(np.abs(ri) > 1.0) * dt_min))
            r_peak = max(r_peak, float(np.nanmax(np.abs(ri))))
    out.update(t_lim_min=t_lim, t_over_min=t_over, r_peak=r_peak, rsym_mean=float(np.mean(rsym)))

    post = (t > T_LAST_S) & (t <= T_LAST_S + POST_S)
    stress = t >= T_STRESS_S
    vmins = []
    for z in MACHINES:
        e = np.array([float(r.zone_v_rms_err_meas_pu.get(z, np.nan)) for r in log])
        out[f"ev_post_a{z}"] = float(np.nanmean(e[post]) * 1e3) if post.any() else float("nan")
        out[f"ev_stress_a{z}"] = float(np.nanmean(e[stress]) * 1e3)
        vmins.append(np.array([float(r.zone_v_meas_min.get(z, np.nan)) for r in log]))
        for s in SOURCES:
            x = np.array([float(r.zone_q_source_mvar.get(z, {}).get(s, np.nan)) for r in log])
            out[f"q_{s}_a{z}"] = float(np.nanmean(x[stress]))
    vmin = np.nanmin(np.vstack(vmins), axis=0)
    out["vmin_post"] = float(np.nanmin(vmin[post])) if post.any() else float("nan")
    out["vmin_stress"] = float(np.nanmin(vmin[stress]))
    return out


def run_rows(rd: Path) -> List[Dict[str, object]]:
    man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
    sc = man["parameters"]["scenario"]
    g = float((man["parameters"].get("config_set") or {}).get("tso_g_res_sg", 0.0))
    met = json.loads((rd / "metrics.json").read_text(encoding="utf-8")) if (rd / "metrics.json").exists() else {}
    rows = []
    for vdir in sorted(p for p in rd.iterdir() if p.is_dir() and (p / "log.pkl").exists()):
        st = json.loads((vdir / "status.json").read_text(encoding="utf-8"))
        row: Dict[str, object] = dict(scenario=sc, variant=VARIANT_NAME.get(vdir.name, vdir.name), g_res=g,
                                      status=st.get("status"), run=rd.name)
        m = met.get(vdir.name, {})
        row["e_v"] = float(m.get("e_v_rms_areas", np.nan)) * 1e3
        for z, a in (m.get("areas") or {}).items():
            row[f"e_v_a{z}"] = float(a["e_v"]) * 1e3
            row[f"worst_a{z}"] = float(a["worst"]) * 1e3
            row[f"t_out_a{z}"] = float(a["t_out"])
            row[f"avr_a{z}"] = float(a["avr_trav"])
            row[f"taps_a{z}"] = int(a["taps"])
            row[f"banks_a{z}"] = int(a["shunt_ops"])
            row[f"rp_min_a{z}"] = float(a["r_plus_min"])
            row[f"rm_min_a{z}"] = float(a["r_minus_min"])
            row[f"rp_mean_a{z}"] = float(a["r_plus_mean"])
            row[f"rm_mean_a{z}"] = float(a["r_minus_mean"])
        sts = m.get("sts") or {}
        if sts:
            row["u_q_sts"] = float(np.mean([x["u_q_sts"] for x in sts.values()]))
            row["f_v_sts"] = float(np.mean([x["f_v_sts"] for x in sts.values()])) * 1e3
            row["coupler_taps"] = int(sum(x["coupler_taps"] for x in sts.values()))
        with open(vdir / "log.pkl", "rb") as fh:
            row.update(log_metrics(pickle.load(fh)))
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for rr in ex.map(run_rows, map(Path, a.runs)):
            rows.extend(rr)
    df = pd.DataFrame(rows).sort_values(["scenario", "variant", "g_res"])
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    show = ["scenario", "variant", "g_res", "status", "t_lim_min", "t_over_min", "r_peak", "rsym_mean", "e_v",
            "e_v_a2", "e_v_a3", "vmin_post", "u_q_sts", "f_v_sts"]
    print(df[[c for c in show if c in df]].round(3).to_string(index=False))
    print("->", a.out)


if __name__ == "__main__":
    main()
