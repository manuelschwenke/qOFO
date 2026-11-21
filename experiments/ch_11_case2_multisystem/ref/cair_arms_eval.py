"""R2 CAIR arms (2026-11-21, author: compare demand and delivery of the STSs, above all STS 3, under the interval
CAIR of the CIGRE paper, the joint box, C+I, the zonotope and the OPF reference of C+I).

Usage (from the checkout root):

    python -X utf8 -m experiments.ch_11_case2_multisystem.ref.cair_arms_eval LABEL=RUN_DIR ... > out.txt

Each RUN_DIR is a run_ref folder with O3/log.pkl and metrics.json.  Per STS and arm, at the last STS step before
every TS dispatch (as the C+I gate):
  * demand   = sum of the dispatched interface setpoints (Mvar, import +),
  * delivery = sum of the measured interface flows,
  * summed error |delivery - effective summed setpoint| (droop included), median;
  * split error = norm of the per-coupler error with its mean removed (what a different split would have fixed);
  * the same after 120 min (R2: after the load step, where STS 3 fell short under the interval CAIR);
  * u_q_sts, f_v_sts, margin_min from metrics.json; TS e_v (RMS over areas, area 2).
For STS 3, the time means of demand and delivery per coupler after 120 min.  For the OPF arm, the OPF status and
runtime and the size of the OPF set against the linear C+I at the same dispatch.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

STS = ("DSO_1", "DSO_2", "DSO_3", "DSO_4")
T_SPLIT_MIN = 120.0
DT_S = 20.0
STEPS_PER_TS = 9


def keys(log, s):
    return sorted((k for k in log[0].dso_trafo_q_set_mvar if k.startswith(s + "|")),
                  key=lambda k: int(k.split("_")[-1]))


def per_dispatch(log, s):
    ks = keys(log, s)
    rows = []
    for r in log:
        if (r.step + 1) % STEPS_PER_TS != 0:
            continue
        q_set = np.array([r.dso_trafo_q_set_mvar[k] for k in ks])
        q_act = np.array([r.dso_trafo_q_actual_mvar[k] for k in ks])
        eff = (r.dso_q_set_eff_mvar or {}).get(s) if getattr(r, "dso_q_set_eff_mvar", None) else None
        target = float(eff) if eff is not None else float(q_set.sum())
        e = q_act - q_set
        rows.append(dict(t_min=(r.step + 1) * DT_S / 60.0, demand=float(q_set.sum()), delivery=float(q_act.sum()),
                         e_sum=float(q_act.sum() - target), e_split=float(np.linalg.norm(e - e.mean())),
                         q_set=q_set, q_act=q_act))
    return rows


def opf_stats(log, s):
    st, rt, ratio, pre = [], [], [], []
    for r in log:
        # the OPF runs at the step before each dispatch (the message the TSO reads at the dispatch)
        f = (r.dso_cair_facets or {}).get(s) or {}
        o = f.get("opf")
        if o is None:
            continue
        pre.append((r.step + 1) % STEPS_PER_TS == 0)
        st.append(bool(o.get("ok")))
        if o.get("runtime_s") is not None:
            rt.append(float(o["runtime_s"]))
        if o.get("ok") and o.get("lin"):
            w_opf = (o["c_hi"] - o["c_lo"]) + float(np.sum(np.asarray(o["d_hi"]) - np.asarray(o["d_lo"])))
            lin = o["lin"]
            w_lin = (lin["c_hi"] - lin["c_lo"]) + float(np.sum(np.asarray(lin["d_hi"]) - np.asarray(lin["d_lo"])))
            ratio.append(w_opf / w_lin if w_lin > 0 else np.nan)
    if not st:
        return None
    return dict(n=len(st), ok=int(np.sum(st)), pre_dispatch=int(np.sum(pre)),
                rt_med=float(np.median(rt)) if rt else np.nan,
                rt_max=float(np.max(rt)) if rt else np.nan,
                width_ratio_med=float(np.nanmedian(ratio)) if ratio else np.nan,
                width_ratio_q05=float(np.nanpercentile(ratio, 5)) if ratio else np.nan,
                width_ratio_q95=float(np.nanpercentile(ratio, 95)) if ratio else np.nan)


def main():
    arms = [a.split("=", 1) for a in sys.argv[1:]]
    res = {}
    for label, d in arms:
        d = Path(d)
        log = pickle.load(open(d / "O3" / "log.pkl", "rb"))
        met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["O3"]
        res[label] = (log, met, d)
    print("== arms")
    for label, (log, met, d) in res.items():
        print(f"  {label:10s} {d.name}  ({len(log)} records)  TS e_v RMS over areas {met['e_v_rms_areas'] * 1e3:.2f} mpu, "
              f"area 2 {met['areas']['2']['e_v'] * 1e3:.2f} mpu")
    for s in STS:
        print(f"\n== {s}")
        print(f"  {'arm':10s} | {'|e_sum| med':>11s} {'after120':>8s} | {'split med':>9s} {'after120':>8s} | "
              f"{'demand':>7s} {'deliv.':>7s} {'(after 120, mean Mvar)':>22s} | {'u_q':>5s} {'f_v':>6s} {'margin':>7s}")
        for label, (log, met, d) in res.items():
            rows = per_dispatch(log, s)
            late = [x for x in rows if x["t_min"] > T_SPLIT_MIN]
            st = met["sts"][s]
            print(f"  {label:10s} | {np.median([abs(x['e_sum']) for x in rows]):11.2f} "
                  f"{np.median([abs(x['e_sum']) for x in late]):8.2f} | "
                  f"{np.median([x['e_split'] for x in rows]):9.2f} {np.median([x['e_split'] for x in late]):8.2f} | "
                  f"{np.mean([x['demand'] for x in late]):7.1f} {np.mean([x['delivery'] for x in late]):7.1f} "
                  f"{'':22s} | {st['u_q_sts']:5.3f} {st['f_v_sts'] * 1e3:6.2f} {st['margin_min'] * 1e3:7.2f}")
        if s == "DSO_3":
            print("  per coupler after 120 min, mean demand / delivery [Mvar]:")
            for label, (log, met, d) in res.items():
                late = [x for x in per_dispatch(log, s) if x["t_min"] > T_SPLIT_MIN]
                qs = np.mean([x["q_set"] for x in late], axis=0)
                qa = np.mean([x["q_act"] for x in late], axis=0)
                print(f"    {label:10s} " + "  ".join(f"T{j + 1} {qs[j]:7.1f} / {qa[j]:7.1f}" for j in range(len(qs))))
    for label, (log, met, d) in res.items():
        stats = {s: opf_stats(log, s) for s in STS}
        if any(v is not None for v in stats.values()):
            print(f"\n== OPF reference ({label}): status, runtime, size against the linear C+I at the same dispatch")
            for s, v in stats.items():
                if v is not None:
                    print(f"  {s}: ok {v['ok']}/{v['n']} (at the step before a dispatch: {v['pre_dispatch']}), runtime median {v['rt_med']:.2f} s (max {v['rt_max']:.2f}); "
                          f"summed half-widths OPF / linear: median {v['width_ratio_med']:.2f} "
                          f"(5-95 % {v['width_ratio_q05']:.2f}-{v['width_ratio_q95']:.2f})")


if __name__ == "__main__":
    main()
