"""
R3 (P2R_B03B15_L_Q4M): rating-scaled interface droop (mean 2000 Mvar/pu, dead band
0.01 pu, droop-share hand-over) against the R3 run of record, OFO+ (2026-11-20).

    python docs/daily_log/11_2026/2026-11-20_r3_droop_compare.py > docs/daily_log/11_2026/2026-11-20_r3_droop_compare.out
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
NEW = ROOT / "results" / "ch_11_case2_multisystem" / "ref" / "_support_hold_2026-11-20"
REC = Path(r"C:/Users/Manuel Schwenke/qOFO_runs/qOFO_rerun_dip/results/ch_11_case2_multisystem/ref/"
           r"0008_2026-11-12_144210_run_ref_screen_Q4M_dip27")
CASES = [("record 0008", REC), ("base, new code", NEW / "0019_2026-11-20_141332_run_ref_v5rb_R3Q4M_base"),
         ("droop rating db10", NEW / "0020_2026-11-20_141347_run_ref_v5rb_R3Q4M_drpcap_db10")]
T_E = 271.0
A2 = ("DSO_1", "DSO_2", "DSO_3")
STAGES = [0, 60, 120, 180, 240, T_E, 360.01]


def ops_rev(log):
    taps = {}
    for r in log:
        for k, p in r.dso_trafo_tap_pos.items():
            taps.setdefault(k, []).append(int(p))
    ops = rev = 0
    for s in taps.values():
        d = np.diff(s)
        d = d[d != 0]
        ops += int(np.abs(d).sum())
        rev += int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if d.size > 1 else 0
    return ops, rev


rows, ser = {}, {}
for label, run in CASES:
    log = pickle.load(open(run / "O3" / "log.pkl", "rb"))
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["O3"]
    ev = pd.read_csv(run / "events.csv")
    ev = ev[(ev.variant == "O3") & np.isclose(ev.t_e_s, T_E * 60)]
    t = np.array([r.time_s / 60 for r in log])
    e2 = np.array([r.zone_v_rms_err_pu.get(2, np.nan) for r in log]) * 1e3
    eall = np.sqrt(np.nanmean([[r.zone_v_rms_err_pu.get(z, np.nan) ** 2 for z in (1, 2, 3)]
                               for r in log], axis=1)) * 1e3
    sup = np.array([sum(q for k, q in r.dso_trafo_q_actual_mvar.items() if k.split("|")[0] in A2)
                    for r in log])
    # droop active = tracked set-point differs from the last DISPATCHED one
    # (dso_q_set_mvar is recorded only at dispatch steps, so forward-fill it)
    last, act = {}, []
    for r in log:
        last.update({d: v for d, v in r.dso_q_set_mvar.items() if v is not None})
        eff = getattr(r, "dso_q_set_eff_mvar", {}) or {}
        act.append(any(abs(v - last.get(d, v)) > 1e-6 for d, v in eff.items()))
    act = np.array(act)
    vmin = np.array([min(r.dso_group_v_min_pu.values()) for r in log])
    vmax = np.array([max(r.dso_group_v_max_pu.values()) for r in log])
    ops, rev = ops_rev(log)
    after = t >= T_E - 1e-6
    a2 = ev[ev.area == 2]
    rows[label] = dict(
        ev=m["e_v_rms_areas"] * 1e3, ev1=m["areas"]["1"]["e_v"] * 1e3, ev2=m["areas"]["2"]["e_v"] * 1e3,
        ev3=m["areas"]["3"]["e_v"] * 1e3,
        epost2=float(a2.epost.iloc[0]) * 1e3 if len(a2) else np.nan,
        W=float(a2.w_sts_mvar_min_total.iloc[0]) if len(a2) else np.nan,
        peak2_after=float(np.nanmax(e2[after])), rms2_after=float(np.sqrt(np.nanmean(e2[after] ** 2))),
        cpl_ops=ops, cpl_rev=rev, sts_vmin=float(vmin.min()), sts_vmax=float(vmax.max()),
        droop_active_share=float(act.mean()), droop_active_before_te=float(act[~after].mean()),
        avr=sum(m["areas"][z]["avr_trav"] for z in m["areas"]),
        banks=sum(m["areas"][z]["shunt_ops"] for z in m["areas"]),
    )
    rows[label]["stage_rms_all"] = [round(float(np.sqrt(np.nanmean(eall[(t >= lo) & (t < hi)] ** 2))), 2)
                                    for lo, hi in zip(STAGES[:-1], STAGES[1:])]
    rows[label]["stage_rms_a2"] = [round(float(np.sqrt(np.nanmean(e2[(t >= lo) & (t < hi)] ** 2))), 2)
                                   for lo, hi in zip(STAGES[:-1], STAGES[1:])]
    ser[label] = (t, e2, sup)

pd.set_option("display.width", 200)
df = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not kk.startswith("stage")} for k, v in rows.items()})
print("R3, OFO+. Errors in mpu, W in Mvar*min, supply = sum STS 1-3 [Mvar, negative = supply].")
print(df.round(3).to_string())
print("\nStage time-RMS [mpu]: 0-60 | 60-120 ramp up | 120-180 held | 180-240 ramp down | 240-271 | 271-360 after the load step")
for k, v in rows.items():
    print(f"  {k:20s} all {v['stage_rms_all']}\n  {'':20s} a2  {v['stage_rms_a2']}")
t0, e0, s0 = ser["record 0008"]
t1, e1, s1 = ser["base, new code"]
print(f"\nIdentity base vs record: max|de2| = {np.nanmax(np.abs(e0 - e1)):.3e} mpu, "
      f"max|dsupply| = {np.nanmax(np.abs(s0 - s1)):.3e} Mvar")
print("\nArea 2 around the load step (t, e2 [mpu] and supply [Mvar] per case):")
sel = (t0 >= 270.6) & (t0 <= 280.1)
tab = {"t": t0[sel]}
for k, (t, e, s) in ser.items():
    tab[f"e2 {k[:12]}"] = np.interp(t0[sel], t, e)
    tab[f"sup {k[:12]}"] = np.interp(t0[sel], t, s)
print(pd.DataFrame(tab).round(1).to_string(index=False))
