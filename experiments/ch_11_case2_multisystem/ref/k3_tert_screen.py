"""
K3-TERT screen evaluation (Ch 11 ``ch:case_sts:tertiary``): which stressed candidates make a synchronous
machine bind at g_res = 0?

Selection rule, declared before the screen (design revision 2, sec. 4.1,
``Z:/Python_Projekte/qOFO/docs/architecture/2026-11-18_ch11_k3_tert_design.md``): a candidate is kept if some
machine spends >= 15 min at |r| >= 0.95 under OFO (O2) or under OFO+ (O3), with
r_i = (Q_i - Q_mid,i) / Q_half,i over the in-service non-slack machines of each area (the reserve
coordinate of ``eq:ofo_reserve_term``).

Usage::

    python -m experiments.ch_11_case2_multisystem.ref.k3_tert_screen RUN_DIR [RUN_DIR ...] --out CSV

Read-only on the run folders (``<run>/<variant>/log.pkl``). Prints one row per (scenario, variant, machine) and
the decision per scenario.

Author: Manuel Schwenke / Claude Code (2026-11-18)
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np

#: Machine names in the zone order of ``zone_q_gen`` (net.gen index order; console of the runs:
#: gen 0 = G10, gen 7 = G9, gen 1 = G3, gen 2 = G4, gen 5 = G7; the G1 equivalent is the slack).
MACHINES = {1: ["G10", "G9"], 2: ["G3"], 3: ["G4", "G7"]}
R_LIMIT = 0.95
T_KEEP_MIN = 15.0
VARIANT_NAME = {"O2": "OFO", "O3": "OFO+"}


def _fleet(r, z):
    if z not in getattr(r, "gen_q_min_mvar", {}) or z not in r.zone_q_gen:
        return None
    q = np.asarray(r.zone_q_gen[z], float)
    lo = np.asarray(r.gen_q_min_mvar[z], float)
    hi = np.asarray(r.gen_q_max_mvar[z], float)
    keep = np.asarray(r.zone_gen_in_service.get(z, np.ones(q.shape, bool)), bool)
    keep &= ~np.asarray(r.zone_gen_is_slack.get(z, np.zeros(q.shape, bool)), bool)
    return q, lo, hi, keep


def machine_rows(log: list) -> List[Dict[str, object]]:
    t = np.array([float(r.time_s) for r in log])
    dt_min = float(np.median(np.diff(t))) / 60.0
    rows = []
    for z, names in MACHINES.items():
        R, RP, RM = [], [], []
        for r in log:
            f = _fleet(r, z)
            if f is None:
                R.append(np.full(len(names), np.nan)); RP.append(np.nan); RM.append(np.nan)
                continue
            q, lo, hi, keep = f
            q, lo, hi, keep = q[:len(names)], lo[:len(names)], hi[:len(names)], keep[:len(names)]
            half = 0.5 * (hi - lo)
            ok = keep & (half > 1e-6)
            R.append(np.where(ok, (q - 0.5 * (hi + lo)) / np.where(half > 1e-6, half, 1.0), np.nan))
            RP.append(float(np.sum(np.where(keep, hi - q, 0.0))))
            RM.append(float(np.sum(np.where(keep, q - lo, 0.0))))
        R, RP, RM = np.vstack(R), np.array(RP), np.array(RM)
        for i, m in enumerate(names):
            ri = R[:, i]
            if np.all(np.isnan(ri)):
                rows.append(dict(area=z, machine=m, online=False))
                continue
            at = np.abs(ri) >= R_LIMIT
            rows.append(dict(
                area=z, machine=m, online=True,
                r_max=float(np.nanmax(ri)), r_min=float(np.nanmin(ri)),
                t_at_limit_min=float(np.nansum(at) * dt_min),
                t_at_hi_min=float(np.nansum(ri >= R_LIMIT) * dt_min),
                t_at_lo_min=float(np.nansum(ri <= -R_LIMIT) * dt_min),
                t_first_at_limit_min=(float(t[np.argmax(at)] / 60.0) if at.any() else float("nan")),
                t_above_06_min=float(np.nansum(np.abs(ri) > 0.6) * dt_min),
                area_r_plus_min=float(np.nanmin(RP)), area_r_minus_min=float(np.nanmin(RM)),
                t_area_r_plus_min=float(t[np.nanargmin(RP)] / 60.0)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import pandas as pd
    rows = []
    for rd in map(Path, a.runs):
        man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
        sc = man["parameters"]["scenario"]
        for vdir in sorted(p for p in rd.iterdir() if p.is_dir() and (p / "log.pkl").exists()):
            st = json.loads((vdir / "status.json").read_text(encoding="utf-8"))
            with open(vdir / "log.pkl", "rb") as fh:
                log = pickle.load(fh)
            for r in machine_rows(log):
                rows.append(dict(scenario=sc, variant=VARIANT_NAME.get(vdir.name, vdir.name),
                                 status=st.get("status"), wall_min=st.get("wall_s", float("nan")) / 60.0,
                                 minutes_sim=len(log) * 20.0 / 60.0, run=rd.name, **r))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    cols = ["scenario", "variant", "status", "machine", "r_max", "r_min", "t_at_limit_min", "t_at_hi_min",
            "t_at_lo_min", "t_first_at_limit_min", "t_above_06_min", "area_r_plus_min", "t_area_r_plus_min"]
    print(df[df.online][cols].round(2).to_string(index=False))
    print("\nDecision (keep if some machine >= %.0f min at |r| >= %.2f under OFO or OFO+):" % (T_KEEP_MIN, R_LIMIT))
    for sc, g in df[df.online].groupby("scenario"):
        best = g.sort_values("t_at_limit_min", ascending=False).iloc[0]
        keep = bool((g.t_at_limit_min >= T_KEEP_MIN).any())
        per_var = {v: float(x.t_at_limit_min.max()) for v, x in g.groupby("variant")}
        print(f"  {sc}: {'KEEP' if keep else 'drop'}; max time at limit per variant {per_var} "
              f"(longest: {best.machine} under {best.variant})")
    if a.out:
        df.to_csv(a.out, index=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
