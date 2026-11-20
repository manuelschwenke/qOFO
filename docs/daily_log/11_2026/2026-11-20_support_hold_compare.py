"""
R2 (scenario E2): STS supply hold, parent re-base and interface droop
against the runs of record (2026-11-20, test only).

Reads, per case, ``metrics.json`` and ``events.csv`` of the run (the Ch 10
definitions of e_v, Delta e^post and W) and the variant's ``log.pkl`` for
the time series around the 600 Mvar load step at 91:40.

Run from the worktree root (the record classes must unpickle):

    python docs/daily_log/11_2026/2026-11-20_support_hold_compare.py > \
           docs/daily_log/11_2026/2026-11-20_support_hold_compare.out
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QOFO = Path(r"C:/Users/Manuel Schwenke/qOFO_runs/qOFO_support_hold")
sys.path.insert(0, str(QOFO))
RES = QOFO / "results" / "ch_11_case2_multisystem" / "ref"
REF = Path(r"C:/Users/Manuel Schwenke/qOFO_runs/qOFO_rerun_dip/results/"
           r"ch_11_case2_multisystem/ref/0005_2026-11-12_123242_run_ref_v5rb_E2_dip27")
CEN = Path(r"Z:/Python_Projekte/qOFO/results/ch_11_case2_multisystem/ref/"
           r"0004_2026-11-10_181436_run_ref_v5rb_CEN_E2")

NODIP = Path(r"Z:/Python_Projekte/qOFO/results/ch_11_case2_multisystem/ref/"
             r"0001_2026-11-10_155856_run_ref_v5rb_E2")      # OFO+ before the dip hold
EV = [30 + 40 / 60, 91 + 40 / 60, 152 + 20 / 60, 241.0]   # disturbances [min]
T_E, T_G3 = EV[1], EV[2]
A2 = ("DSO_1", "DSO_2", "DSO_3")


def find(tag: str):
    hits = sorted(p for p in RES.glob(f"*_run_ref_{tag}") if p.is_dir())
    return hits[-1] if hits else None


CASES = [
    ("O3 record (0005)", REF, "O3"),
    ("O3 base, new code", find("v5rb_E2_shbase"), "O3"),
    ("O3 hold", find("v5rb_E2_sh20"), "O3"),
    ("O3 hold + rebase(hold)", find("v5rb_E2_sh20_rbhold"), "O3"),
    ("O3 rebase(always)", find("v5rb_E2_rball"), "O3"),
    ("O3 droop 2000 + rebase", find("v5rb_E2_drp2000_rball"), "O3"),
    ("O3 droop 6000 + rebase", find("v5rb_E2_drp6000_rball"), "O3"),
    ("O3 droop 2000, no rebase", find("v5rb_E2_drp2000"), "O3"),
    ("O3 droop 2000 + droop share", find("v5rb_E2_drp2000_rbdroop"), "O3"),
    ("O3 droop 6000 + droop share", find("v5rb_E2_drp6000_rbdroop"), "O3"),
    ("O3 droop rating + droop share", find("v5rb_E2_drpcap_rbdroop"), "O3"),
    ("O3 droop rating db10 + share", find("v5rb_E2_drpcap_db10_rbdroop"), "O3"),
    ("O3 droop 2000 + share, no dip", find("v5rb_E2_drp2000_rbdroop_nodip"), "O3"),
    ("O3 hold + rebase, no dip", find("v5rb_E2_sh20_rbhold_nodip"), "O3"),
    ("O3 droop 2000 + share, chi1", find("v5rb_E2_drp2000_rbdroop_chi1"), "O3"),
    ("O3 record config, chi1", find("v5rb_E2_chi1"), "O3"),
    ("O3 no dip hold (0001_11-10)", NODIP, "O3"),
    ("S2 record (0005)", REF, "S2"),
    ("S2 hold", find("v5rb_E2_sh20"), "S2"),
    ("CEN record (0004)", CEN, "M"),
]


def load(run: Path, v: str):
    with open(run / v / "log.pkl", "rb") as fh:
        log = pickle.load(fh)
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8")).get(v)
    ev = pd.read_csv(run / "events.csv")
    return log, m, ev[ev.variant == v]


def series(log, fn):
    t = np.array([r.time_s / 60.0 for r in log])
    x = np.array([fn(r) for r in log], dtype=float)
    return t, x


def at(t, x, tm):
    k = int(np.searchsorted(t, tm - 1e-6))
    return float(x[min(k, len(x) - 1)])


def supply_a2(r) -> float:
    return float(sum(q for k, q in r.dso_trafo_q_actual_mvar.items()
                     if k.split("|")[0] in A2))


def coupler_ops(log):
    taps: dict = {}
    for r in log:
        for k, p in getattr(r, "dso_trafo_tap_pos", {}).items():
            taps.setdefault(k, []).append(int(p))
    ops = rev = 0
    for k, s in taps.items():
        d = np.diff(np.asarray(s))
        d = d[d != 0]
        ops += int(np.sum(np.abs(d)))
        rev += int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if d.size > 1 else 0
    return ops, rev


def coupler_window(log, lo=T_E - 1e-6, hi=135.0):
    """Area-2 coupler operations and reversals in [lo, hi) and the lowest
    summed area-2 tap position relative to the step before the window (the
    down-and-up excursion the dip hold was introduced against)."""
    t = np.array([r.time_s / 60.0 for r in log])
    keys = sorted({k for r in log for k in getattr(r, "dso_trafo_tap_pos", {})
                   if k.split("|")[0] in A2})
    i0 = int(np.searchsorted(t, lo))
    k = (t >= lo) & (t < hi)
    idx = [i0 - 1] + list(np.flatnonzero(k))
    ops = rev = 0
    tapsum = []
    for key in keys:
        s = np.array([log[i].dso_trafo_tap_pos.get(key, np.nan) for i in idx], dtype=float)
        d = np.diff(s)
        d = d[np.isfinite(d) & (d != 0)]
        ops += int(np.sum(np.abs(d)))
        rev += int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if d.size > 1 else 0
    for i in idx:
        tapsum.append(sum(log[i].dso_trafo_tap_pos.get(key, 0) for key in keys))
    tapsum = np.array(tapsum, dtype=float) - tapsum[0]
    return ops, rev, float(np.min(tapsum)), float(tapsum[-1])


def row(label, run, v):
    if run is None or not (run / v / "log.pkl").exists():
        return None
    log, m, ev = load(run, v)
    t, e2 = series(log, lambda r: r.zone_v_rms_err_pu.get(2, np.nan) * 1e3)
    _, sup = series(log, supply_a2)
    _, qset = series(log, lambda r: sum((r.dso_q_set_mvar.get(d) or 0.0) for d in A2)
                     if all(r.dso_q_set_mvar.get(d) is not None for d in A2) else np.nan)
    _, vmin = series(log, lambda r: min(r.dso_group_v_min_pu.values()) if r.dso_group_v_min_pu else np.nan)
    _, vmax = series(log, lambda r: max(r.dso_group_v_max_pu.values()) if r.dso_group_v_max_pu else np.nan)
    _, lam = series(log, lambda r: r.reach_lambda_min_JR if r.reach_lambda_min_JR is not None else np.nan)
    i_e = int(np.searchsorted(t, T_E - 1e-6))
    pre = log[i_e].pre_control_trafo_q_mvar           # keys "trafo_<t>", no group
    grp = {k.split("|")[-1]: k.split("|")[0]
           for k in log[i_e - 1].dso_trafo_q_actual_mvar}
    sup_pre_ctrl = (float(sum(q for k, q in pre.items() if grp.get(k) in A2))
                    if pre else np.nan)
    sup_before = float(sup[i_e - 1])
    win = (t >= T_E - 1e-6) & (t < T_G3 - 1e-6)
    ev2 = ev[(ev.area == 2)]
    ls = ev2[np.isclose(ev2.t_e_s, T_E * 60.0)]
    epost = float(ls.epost.iloc[0]) * 1e3 if len(ls) else np.nan
    eplus = float(ls.e_plus.iloc[0]) * 1e3 if len(ls) else np.nan
    w = float(ls.w_sts_mvar_min_total.iloc[0]) if (len(ls) and "w_sts_mvar_min_total" in ls) else np.nan
    epost_other = {round(te / 60, 2): round(float(g.epost.max()) * 1e3, 2)
                   for te, g in ev.groupby("t_e_s") if not np.isclose(te, T_E * 60.0)}
    ops, rev = coupler_ops(log)
    w_ops, w_rev, w_min, w_end = coupler_window(log)
    itf = (m or {}).get("interface", {})
    e_itf = (float(np.sqrt(np.mean([x["e_sts_rms"] ** 2 for x in itf.values()])))
             if itf else np.nan)
    hold_trig = [(round(r.time_s / 60, 2), d, round(x, 1)) for r in log
                 for d, x in getattr(r, "dso_support_hold", {}).items()]
    hold_end = [(round(r.time_s / 60, 2), d, why) for r in log
                for d, why in getattr(r, "dso_support_hold_end", {}).items()]
    rebase_93 = [sum(v_ for k_, v_ in r.tso_pcc_rebase_mvar.items())
                 for r in log if abs(r.time_s / 60 - 93.0) < 1e-6
                 and getattr(r, "tso_pcc_rebase_mvar", None)]
    a = m["areas"] if m else {}
    s = m["sts"] if m else {}
    out = dict(
        label=label, run=run.name, v=v,
        ev=m["e_v_rms_areas"] * 1e3 if m else np.nan,
        ev2=(a.get("2") or a.get(2) or {}).get("e_v", np.nan) * 1e3 if a else np.nan,
        eplus=eplus, epost=epost, W=w,
        peak=float(np.nanmax(e2[win])), t_peak=float(t[win][np.nanargmax(e2[win])]),
        rms_scar=float(np.sqrt(np.nanmean(e2[win] ** 2))),
        sup_before=sup_before, sup_pre_ctrl=sup_pre_ctrl,
        sup_9140=at(t, sup, T_E), sup_9240=at(t, sup, T_E + 1), sup_9300=at(t, sup, 93.0),
        sup_9400=at(t, sup, 94.0), sup_9600=at(t, sup, 96.0), sup_10000=at(t, sup, 100.0),
        sup_11000=at(t, sup, 110.0), sup_12000=at(t, sup, 120.0),
        qset_9300=at(t, qset, 93.0), qset_9600=at(t, qset, 96.0),
        rebase_9300=(rebase_93[0] if rebase_93 else np.nan),
        sts_vmin=float(np.nanmin(vmin)), sts_vmax=float(np.nanmax(vmax)),
        lam_min=float(np.nanmin(lam)) if np.isfinite(lam).any() else np.nan,
        cpl_ops=ops, cpl_rev=rev,
        a2cpl_ops_9167_135=w_ops, a2cpl_rev_9167_135=w_rev,
        a2tapsum_min=w_min, a2tapsum_135=w_end, e_itf_rms=e_itf,
        avr=sum(a[z]["avr_trav"] for z in a) if a else np.nan,
        taps=sum(a[z]["taps"] for z in a) if a else np.nan,
        banks=sum(a[z]["shunt_ops"] for z in a) if a else np.nan,
        uq_sts=(sum(s[g]["u_q_sts"] for g in s) / len(s)) if s else np.nan,
        fv=(math.sqrt(sum(s[g]["f_v_sts"] ** 2 for g in s) / len(s)) * 1e3) if s else np.nan,
        epost_other=epost_other, hold_trig=hold_trig, hold_end=hold_end,
    )
    stages = [0.0] + EV + [360.01]
    out["stage_rms_a2"] = [round(float(np.sqrt(np.nanmean(e2[(t >= lo) & (t < hi)] ** 2))), 2)
                           for lo, hi in zip(stages[:-1], stages[1:])]
    return out, (t, e2, sup)


def main():
    rows, ser = [], {}
    for label, run, v in CASES:
        try:
            r = row(label, run, v)
        except Exception as exc:          # a missing CEN mirror must not stop the rest
            print(f"[skip] {label}: {type(exc).__name__}: {exc}")
            continue
        if r is None:
            print(f"[skip] {label}: run not found")
            continue
        rows.append(r[0])
        ser[label] = r[1]
    keys = ["ev", "ev2", "eplus", "epost", "W", "peak", "t_peak", "rms_scar",
            "sup_before", "sup_pre_ctrl", "sup_9140", "sup_9240", "sup_9300", "qset_9300",
            "rebase_9300", "sup_9400", "sup_9600", "qset_9600", "sup_10000", "sup_11000",
            "sup_12000", "sts_vmin", "sts_vmax", "lam_min", "cpl_ops", "cpl_rev",
            "a2cpl_ops_9167_135", "a2cpl_rev_9167_135", "a2tapsum_min", "a2tapsum_135",
            "e_itf_rms",
            "avr", "taps", "banks", "uq_sts", "fv"]
    df = pd.DataFrame([{k: r[k] for k in ["label"] + keys} for r in rows]).set_index("label")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("Units: e in mpu, W in Mvar*min, supply/set-points = sum STS 1-3 [Mvar, load convention, "
          "negative = supply], STS voltages in pu.")
    print(df.T.round(3).to_string())
    print("\nArea-2 time-RMS per stage [mpu] (0-30.7, 30.7-91.7, 91.7-152.3, 152.3-241, 241-360):")
    for r in rows:
        print(f"  {r['label']:28s} {r['stage_rms_a2']}")
    print("\nDelta e^post of the other events, max over areas [mpu]:")
    for r in rows:
        print(f"  {r['label']:28s} {r['epost_other']}")
    print("\nSupply-hold triggers and ends:")
    for r in rows:
        if r["hold_trig"] or r["hold_end"]:
            print(f"  {r['label']}: triggers {r['hold_trig']}\n      ends {r['hold_end']}")
    # identity of the default path against the run of record
    if "O3 record (0005)" in ser and "O3 base, new code" in ser:
        t0, e0, s0 = ser["O3 record (0005)"]
        t1, e1, s1 = ser["O3 base, new code"]
        if len(t0) == len(t1):
            print(f"\nIdentity O3 base vs record: max|de2| = {np.nanmax(np.abs(e0 - e1)):.3e} mpu, "
                  f"max|dsupply| = {np.nanmax(np.abs(s0 - s1)):.3e} Mvar")
        else:
            print(f"\nIdentity O3 base vs record: lengths differ ({len(t0)} vs {len(t1)})")
    # area-2 supply around the load step, every record 91:20-100:00
    print("\nArea-2 supply [Mvar] 91:20-100:00 (records):")
    labels = [r["label"] for r in rows]
    t_ref = ser[labels[0]][0]
    sel = (t_ref >= 91.3) & (t_ref <= 100.01)
    tab = {"t_min": t_ref[sel]}
    for lb in labels:
        t, _, s = ser[lb]
        tab[lb[:22]] = [at(t, s, x) for x in t_ref[sel]]
    print(pd.DataFrame(tab).round(1).to_string(index=False))
    print("\nArea-2 error e_v,2 [mpu] 91:20-100:00 (records):")
    tab = {"t_min": t_ref[sel]}
    for lb in labels:
        t, e, _ = ser[lb]
        tab[lb[:22]] = [at(t, e, x) for x in t_ref[sel]]
    print(pd.DataFrame(tab).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
