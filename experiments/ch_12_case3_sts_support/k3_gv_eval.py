"""K3-GV evaluation (handover ``Z:\\Python_Projekte\\HANDOVER_k3_gv_2026-11-26.md``, sections 1, 8, 9).

Pilot (``--pilot <run>``), per case and weight c:
  e_q at 60, 120, 240 min; the residual at the requested transformer; the slope
  of e_q over the last 30 min (Mvar/h, least squares); active limits at 240 min;
  f_v and its increase against the zero request of the same (variant, c) (the
  settle); v_margin_min; slack_max; tap_ops; for c = 0 (and any case still
  moving) an exponential fit e(t) = e_inf + A exp(-(t - 120 min) / tau) over the
  last 120 min.
  H-GV1 per case: c = 0: e_q(240) <= 1 Mvar; c = 1: |e_q(240) - e_q(60)| <= 0.3 Mvar.
  Writes ``k3_gv_eval.out`` and ``pilot_eval.csv`` to the run folder and
  ``tikz/gv_ts_dist_far_E2T2m_0.9.dat`` (t_min, e_q at c = 0 and c = 1, one row per minute).

  python -X utf8 -m experiments.ch_12_case3_sts_support.k3_gv_eval --pilot <run dir>
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from experiments.ch_12_case3_sts_support import k3_gv as g

H1_TRACK_MVAR = 1.0          # c = 0: e_q(240) <= 1 Mvar
H1_STATIONARY_MVAR = 0.3     # c = 1: |e_q(240) - e_q(60)| <= 0.3 Mvar
MOVING_MVAR_PER_H = 0.1      # |slope over the last 30 min| above this: still moving
TS_CASE = ("dist_far", "E2T2-", 0.9)


def _ts(run: Path, key: str) -> Dict[str, np.ndarray]:
    with open(run / "ts" / f"{key}.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows]) for k in rows[0]}


def _rows(run: Path, key: str) -> Dict[str, Any]:
    with gzip.open(run / "rows" / f"{key}.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)


def slope_per_h(t_min: np.ndarray, e: np.ndarray, last_min: float = 30.0) -> float:
    sel = t_min >= t_min[-1] - last_min - 1e-9
    return float(np.polyfit(t_min[sel] / 60.0, e[sel], 1)[0])


def exp_fit(t_min: np.ndarray, e: np.ndarray, last_min: float = 120.0) -> Dict[str, Any]:
    """e(t) = e_inf + A exp(-(t - t0) / tau) over the last ``last_min``."""
    from scipy.optimize import curve_fit
    sel = t_min >= t_min[-1] - last_min - 1e-9
    t, y = t_min[sel] - t_min[sel][0], e[sel]

    def f(x, e_inf, a, tau):
        return e_inf + a * np.exp(-x / tau)

    out: Dict[str, Any] = dict(window_min=[float(t_min[sel][0]), float(t_min[-1])])
    try:
        p0 = (float(y[-1]), float(y[0] - y[-1]), 60.0)
        p, cov = curve_fit(f, t, y, p0=p0, bounds=([-np.inf, -np.inf, 1.0], [np.inf, np.inf, 1e6]),
                           maxfev=20000)
        resid = y - f(t, *p)
        out.update(e_inf=float(p[0]), a=float(p[1]), tau_min=float(p[2]),
                   tau_sd_min=float(np.sqrt(np.diag(cov))[2]) if np.all(np.isfinite(cov)) else None,
                   rms_resid=float(np.sqrt(np.mean(resid ** 2))),
                   e_inf_minus_track=float(p[0] - H1_TRACK_MVAR))
    except Exception as exc:  # noqa: BLE001 -- a failed fit is reported
        out.update(error=f"{type(exc).__name__}: {exc}")
    return out


def pilot_eval(run: Path) -> List[Dict[str, Any]]:
    settle = {}
    for f in (run / "settle").glob("*.json"):
        d = json.loads(f.read_text("utf-8"))
        settle[d["key"]] = d
    out = []
    for v, d, f in g.PILOT_CASES:
        for c in g.PILOT_C:
            key = f"{v}__{g.ctag(c)}__enabled__{d}__{f:.2f}"
            rec = json.loads((run / "runs" / f"{key}.json").read_text("utf-8"))
            m = rec["metrics"]
            row: Dict[str, Any] = dict(variant=v, direction=d, fraction=f, c=c, key=key,
                                       outcome=m.get("outcome"))
            if m.get("outcome") == "abort":
                row["error"] = m.get("error")
                out.append(row)
                continue
            s = settle[g.settle_key(v, c)]
            ts = _ts(run, key)
            t_min = ts["t_s"] / 60.0
            res = _rows(run, key)
            q_set = np.asarray(res["q_set"], float)
            j = rec["j"]
            qj = np.array([r["q_iface"][j] for r in res["rows"]])
            ej = np.abs(qj - q_set[j])
            e = ts["e_q"]

            def at(arr, minute):
                i = int(np.searchsorted(t_min, minute - 1e-6))
                return float(arr[i]) if i < len(arr) else float("nan")

            row.update(
                requested=float(rec["dq"][j]), g_v=m.get("g_v"), kappa=s.get("kappa"),
                lambda_ibg=s.get("lambda_ibg"),
                e_q_60=at(e, 60), e_q_120=at(e, 120), e_q_240=at(e, 240),
                e_j_60=at(ej, 60), e_j_120=at(ej, 120), e_j_240=at(ej, 240),
                slope_30_mvar_h=slope_per_h(t_min, e), slope_j_30_mvar_h=slope_per_h(t_min, ej),
                off_axis_mvar=m.get("off_axis_mvar"), realised_fraction=m.get("realised_fraction"),
                active_240=";".join(m.get("active") or []), n_active_240=len(m.get("active") or []),
                shortfall_class=m.get("shortfall_class"), settled=m.get("settled"),
                f_v=m.get("f_v"), f_v_settle=s["settle_metrics"]["f_v"],
                df_v_e3pu=1e3 * (m["f_v"] - s["settle_metrics"]["f_v"]),
                v_rms_end=float(ts["v_rms"][-1]), v_margin_min=m.get("v_margin_min"),
                slack_max=m.get("slack_max"), tap_ops=m.get("tap_ops"),
                taps_end=[int(ts[f"tap{k + 1}"][-1]) for k in range(3)],
                m60_e_q=(rec.get("m60") or {}).get("e_q_end"), m60_class=(rec.get("m60") or {}).get("shortfall_class"),
                wall_s=m.get("wall_s"))
            moving = abs(row["slope_30_mvar_h"]) > MOVING_MVAR_PER_H
            row["moving_at_240"] = bool(moving)
            if c == 0.0:
                row["h_gv1"] = bool(row["e_q_240"] <= H1_TRACK_MVAR)
            else:
                row["h_gv1"] = bool(abs(row["e_q_240"] - row["e_q_60"]) <= H1_STATIONARY_MVAR)
            # handover: fit where the residual still decays (c = 0 not tracked, c = 1 not
            # stationary, or still moving at 240 min); a fit whose tau exceeds 10 windows
            # or that fails is reported as "no identifiable decay"
            if moving or not row["h_gv1"]:
                fit = exp_fit(t_min, e)
                fit["identified"] = bool("error" not in fit and fit["tau_min"] <= 10 * 120.0
                                         and fit["a"] > 0.0)
                row["exp_fit"] = fit
            out.append(row)
    return out


def write_ts_dat(run: Path) -> Path:
    v, d, f = TS_CASE
    cols = {}
    for c in g.PILOT_C:
        ts = _ts(run, f"{v}__{g.ctag(c)}__enabled__{d}__{f:.2f}")
        t_min = ts["t_s"] / 60.0
        keep = np.isclose(t_min, np.round(t_min), atol=1e-6)
        cols[c] = (np.round(t_min[keep]).astype(int), ts["e_q"][keep])
    t = cols[0.0][0]
    if not np.array_equal(t, cols[1.0][0]):
        raise RuntimeError("time grids of c = 0 and c = 1 differ")
    out = run / "tikz"
    out.mkdir(exist_ok=True)
    p = out / f"gv_ts_{v}_{d.replace('+', 'p').replace('-', 'm')}_{f:.1f}.dat"
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("t_min e_q_c0 e_q_c1\n")
        for k in range(len(t)):
            fh.write(f"{t[k]:d} {cols[0.0][1][k]:.4f} {cols[1.0][1][k]:.4f}\n")
    return p


def report(run: Path, rows: List[Dict[str, Any]]) -> str:
    L = [f"K3-GV pilot evaluation, run {run.name}", ""]
    for name in ("r0.out", "r0_pilot60.out"):
        if (run / name).exists():
            L += [f"--- {name}", (run / name).read_text("utf-8").rstrip(), ""]
    L.append("--- settles (zero request, 30 min, own weight)")
    for f in sorted((run / "settle").glob("*.json")):
        s = json.loads(f.read_text("utf-8"))
        w = s.get("weights", {})
        sm = s.get("settle_metrics", {})
        L.append(f"  {s['key']:22s} {s['status']:9s} g_q {w.get('g_q')} g_v0 {w.get('g_v0')} g_v {w.get('g_v')} "
                 f"lam_ibg(scaled g_v) {w.get('lambda_ibg_scaled_g_v', float('nan')):.4f} kappa {s.get('kappa', float('nan')):.6f} "
                 f"lam_ibg after {s.get('lambda_ibg', float('nan')):.4f}  e_q_end {sm.get('e_q_end', float('nan')):.3f} "
                 f"f_v {1e3 * sm.get('f_v', float('nan')):.3f} mpu  outcome {sm.get('outcome')}")
    L += ["", "--- pilot cases (taps enabled, 240 min); e_q = max over interfaces, e_j = at the requested transformer",
          f"{'case':24s} {'c':>4s} {'req':>7s} {'e60':>6s} {'e120':>6s} {'e240':>6s} {'ej240':>6s} {'slope':>7s} "
          f"{'off':>5s} {'n_act':>5s} {'f_v':>6s} {'df_v':>6s} {'vmarg':>6s} {'slack':>6s} {'taps':>4s} {'H1':>4s}  active / fit"]
    for r in rows:
        case = f"{r['variant']} {r['direction']} {r['fraction']}"
        if r.get("outcome") == "abort":
            L.append(f"{case:24s} {r['c']:4g} ABORT {r.get('error')}")
            continue
        fit = r.get("exp_fit")
        fit_s = ""
        if fit:
            if fit.get("identified"):
                fit_s = (f" | decay fit (last 120 min): e_inf {fit['e_inf']:.2f} Mvar, tau {fit['tau_min']:.0f} "
                         f"+/- {fit['tau_sd_min'] or float('nan'):.0f} min, rms {fit['rms_resid']:.2f}")
            else:
                fit_s = " | no identifiable decay over the last 120 min"
        L.append(f"{case:24s} {r['c']:4g} {r['requested']:7.2f} {r['e_q_60']:6.2f} {r['e_q_120']:6.2f} {r['e_q_240']:6.2f} "
                 f"{r['e_j_240']:6.2f} {r['slope_30_mvar_h']:7.3f} {r['off_axis_mvar']:5.2f} {r['n_active_240']:5d} "
                 f"{1e3 * r['f_v']:6.2f} {r['df_v_e3pu']:6.2f} {1e3 * r['v_margin_min']:6.1f} {r['slack_max']:6.3f} "
                 f"{r['tap_ops']:4d} {'pass' if r['h_gv1'] else 'FAIL':>4s}  {r['active_240'] or '-'}{fit_s}")
    L += ["", "units: Mvar, slope Mvar/h, f_v / df_v / v_margin_min in 1e-3 pu; df_v against the settle of the same (variant, c)",
          f"H-GV1: c = 0 passes if e_q(240) <= {H1_TRACK_MVAR} Mvar; c = 1 passes if |e_q(240) - e_q(60)| <= "
          f"{H1_STATIONARY_MVAR} Mvar; exponential fit over the last 120 min where H-GV1 fails or "
          f"|slope| > {MOVING_MVAR_PER_H} Mvar/h (identified if 0 < tau <= 1200 min and the residual decays)", ""]
    n0 = [r for r in rows if r["c"] == 0.0 and "h_gv1" in r]
    n1 = [r for r in rows if r["c"] == 1.0 and "h_gv1" in r]
    L.append(f"H-GV1 c = 0: {sum(r['h_gv1'] for r in n0)}/{len(n0)} cases tracked (e_q(240) <= 1 Mvar)")
    L.append(f"H-GV1 c = 1: {sum(r['h_gv1'] for r in n1)}/{len(n1)} cases stationary (|e_q(240) - e_q(60)| <= 0.3 Mvar)")
    return "\n".join(L) + "\n"


# =============================================================================
#  Stage G (handover sections 1, 8, 9)
# =============================================================================

H2_TOL_MVAR = 0.2            # dose-response: e_q_end may not fall by more than this as c grows
H2_MATCH_ABS = 0.5           # |e_sim - e_pred| <= max(0.5, 0.2 e_pred)
H2_MATCH_REL = 0.2
H3_REDUCTION_MVAR = 1.0
FAIL_OUTCOMES = ("solver_failure", "non_convergent", "abort")
TRADE_CASES = (("ref", "E1+", 0.9), ("dist_far", "E2T2-", 0.9), ("split_conc", "E2T3-", 0.9))


def _f(x) -> Optional[float]:
    try:
        return None if x in (None, "", "None") else float(x)
    except (TypeError, ValueError):
        return None


def load_grid(run: Path) -> List[Dict[str, Any]]:
    with open(run / "k3_gv.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("c", "fraction", "e_q_end", "requested", "f_v", "f_v_settle", "df_v", "v_margin_min",
                  "slack_max", "tap_ops", "n_active", "realised_fraction", "off_axis_mvar",
                  "line_loading_max", "winding_loading_max"):
            r[k] = _f(r[k])
        # slack of the output limits over the last 30 min, and the number of steps with slack
        # (large E1+ requests start with z = 1 for 1-10 steps, as in run 0012)
        p = run / "ts" / f"{r['key']}.csv"
        if p.exists():
            ts = _ts(run, r["key"])
            z = np.nan_to_num(ts["z_slack"], nan=0.0)
            r["slack_term"] = float(np.max(z[ts["t_s"] >= ts["t_s"][-1] - 1800.0]))
            r["n_slack_steps"] = int(np.sum(z > 1e-3))
        else:
            r["slack_term"], r["n_slack_steps"] = None, None
    return rows


def _case(r) -> tuple:
    return (r["variant"], r["direction"], r["fraction"], r["taps"])


def _spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    from scipy.stats import spearmanr
    if len(a) < 3:
        return None
    return float(spearmanr(a, b).statistic)


def grid_eval(run: Path, ref_run: Optional[Path]) -> Dict[str, Any]:
    rows = load_grid(run)
    by = {(_case(r), r["c"]): r for r in rows}
    out: Dict[str, Any] = dict(n_runs=len(rows))
    # --- run health (stop rule: solver failures in > 2 % of runs)
    oc: Dict[str, int] = {}
    for r in rows:
        oc[r["outcome"]] = oc.get(r["outcome"], 0) + 1
    n_fail = sum(oc.get(k, 0) for k in FAIL_OUTCOMES)
    out["outcomes"] = oc
    out["failures"] = dict(n=n_fail, share=n_fail / max(len(rows), 1),
                           stop=bool(n_fail / max(len(rows), 1) > 0.02))
    # --- reproduction of 0012 (c = 1, same keys)
    if ref_run is not None and (ref_run / "runs").is_dir():
        diffs = []
        for r in rows:
            if r["c"] != 1.0:
                continue
            f = ref_run / "runs" / f"{r['variant']}__{r['taps']}__{r['direction']}__{r['fraction']:.2f}.json"
            if f.exists():
                m = json.loads(f.read_text("utf-8"))["metrics"]
                if "e_q_end" in m and r["e_q_end"] is not None:
                    diffs.append(abs(r["e_q_end"] - m["e_q_end"]))
        out["repro_0012"] = dict(n=len(diffs), max_abs_diff=max(diffs, default=None),
                                 n_exact=sum(1 for d in diffs if d < 1e-9))
    cases = sorted({_case(r) for r in rows})
    cs = sorted({r["c"] for r in rows})
    # --- H-GV2 dose-response
    viol_pairs, viol_cases, n_pairs = [], set(), 0
    for cse in cases:
        seq = [by.get((cse, c)) for c in cs]
        for a, b in zip(seq, seq[1:]):
            if a is None or b is None or a["e_q_end"] is None or b["e_q_end"] is None:
                continue
            n_pairs += 1
            if b["e_q_end"] < a["e_q_end"] - H2_TOL_MVAR:
                viol_pairs.append(dict(case=list(cse), c_from=a["c"], c_to=b["c"], e_from=a["e_q_end"],
                                       e_to=b["e_q_end"], drop=a["e_q_end"] - b["e_q_end"]))
                viol_cases.add(cse)
    out["h_gv2_monotone"] = dict(n_pairs=n_pairs, n_violations=len(viol_pairs), n_cases=len(cases),
                                 n_cases_violating=len(viol_cases),
                                 by_taps={t: sum(1 for v in viol_pairs if v["case"][3] == t) for t in g.GRID_TAPS},
                                 violations=viol_pairs)
    # --- H-GV2 stationary point (taps held), if static.json exists
    st_path = run / "static.json"
    if st_path.exists():
        st = json.loads(st_path.read_text("utf-8"))
        pred = {x["key"]: x for x in st["rows"]}
        pairs = []
        for r in rows:
            p = pred.get(r["key"])
            if p is None or r["e_q_end"] is None:
                continue
            ok = abs(r["e_q_end"] - p["e_pred"]) <= max(H2_MATCH_ABS, H2_MATCH_REL * p["e_pred"])
            pairs.append(dict(key=r["key"], c=r["c"], e_sim=r["e_q_end"], e_pred=p["e_pred"], ok=ok,
                              fv_sim=r["f_v"], fv_pred=p["fv_pred"]))
        per_c = {}
        for c in cs:
            pc = [p for p in pairs if p["c"] == c]
            per_c[str(c)] = dict(n=len(pc), share_ok=(sum(p["ok"] for p in pc) / len(pc) if pc else None),
                                 spearman=_spearman([p["e_sim"] for p in pc], [p["e_pred"] for p in pc]))
        out["h_gv2_static"] = dict(validation_passed=st["passed"], n=len(pairs),
                                   share_ok=(sum(p["ok"] for p in pairs) / len(pairs) if pairs else None),
                                   spearman=_spearman([p["e_sim"] for p in pairs], [p["e_pred"] for p in pairs]),
                                   per_c=per_c, pairs=pairs)
    # --- H-GV3 limits: requests with a limit active at c = 1 (all grid fractions <= 0.9)
    h3 = {}
    for taps in g.GRID_TAPS:
        sel = [cse for cse in cases if cse[3] == taps and (cse, 1.0) in by and (cse, 0.0) in by
               and by[(cse, 1.0)]["n_active"] and by[(cse, 1.0)]["fraction"] <= 0.9]
        ch = [by[(cse, 0.0)]["e_q_end"] - by[(cse, 1.0)]["e_q_end"] for cse in sel]
        h3[taps] = dict(n=len(sel), median_change=(float(np.median(ch)) if ch else None),
                        n_reduced_gt_1=sum(1 for x in ch if x < -H3_REDUCTION_MVAR),
                        n_tracked_c0=sum(1 for cse in sel if by[(cse, 0.0)]["e_q_end"] <= TOL_TRACK),
                        n_short_c1=sum(1 for cse in sel if by[(cse, 1.0)]["e_q_end"] > TOL_TRACK),
                        n_short_c1_tracked_c0=sum(1 for cse in sel if by[(cse, 1.0)]["e_q_end"] > TOL_TRACK
                                                  and by[(cse, 0.0)]["e_q_end"] <= TOL_TRACK))
    out["h_gv3"] = h3
    # --- objective-class shortfalls at c = 1 and their fate at c = 0 (the H-GV1 question on the grid)
    h1g = {}
    for taps in g.GRID_TAPS:
        sel = [cse for cse in cases if cse[3] == taps and (cse, 1.0) in by
               and by[(cse, 1.0)]["shortfall_class"] == "objective"]
        h1g[taps] = dict(n_objective_c1=len(sel),
                         n_tracked_c0=sum(1 for cse in sel if (cse, 0.0) in by
                                          and by[(cse, 0.0)]["e_q_end"] <= TOL_TRACK),
                         e_c1=[by[(cse, 1.0)]["e_q_end"] for cse in sel],
                         e_c0=[by[(cse, 0.0)]["e_q_end"] if (cse, 0.0) in by else None for cse in sel],
                         cases=[list(cse) for cse in sel])
    out["objective_class"] = h1g
    # --- class counts per (c, taps)
    out["classes"] = {f"{c:g}|{t}": {k: sum(1 for r in rows if r["c"] == c and r["taps"] == t
                                         and (r["shortfall_class"] or "tracked/none") == k)
                                    for k in ("objective", "saturation", "tracked/none")}
                      for c in cs for t in g.GRID_TAPS}
    # --- H-GV4 price per c (and taps)
    h4 = {}
    for c in cs:
        for t in g.GRID_TAPS:
            sel = [r for r in rows if r["c"] == c and r["taps"] == t and r["df_v"] is not None]
            if not sel:
                continue
            dfv = np.array([1e3 * r["df_v"] for r in sel])
            vm = np.array([1e3 * r["v_margin_min"] for r in sel])
            h4[f"{c:g}|{t}"] = dict(n=len(sel), df_v_med_e3pu=float(np.median(dfv)),
                                    df_v_q25=float(np.percentile(dfv, 25)), df_v_q75=float(np.percentile(dfv, 75)),
                                    df_v_max=float(dfv.max()), v_margin_min_e3pu=float(vm.min()),
                                    v_margin_med_e3pu=float(np.median(vm)), n_margin_neg=int(np.sum(vm < 0)),
                                    slack_max=float(max(r["slack_max"] or 0.0 for r in sel)),
                                    slack_term_max=float(max(r["slack_term"] or 0.0 for r in sel)),
                                    n_runs_slack=int(sum(1 for r in sel if (r["n_slack_steps"] or 0) > 0)),
                                    n_slack_steps_max=int(max(r["n_slack_steps"] or 0 for r in sel)),
                                    tap_ops_sum=int(sum(r["tap_ops"] or 0 for r in sel)),
                                    tap_ops_max=int(max(r["tap_ops"] or 0 for r in sel)),
                                    e_med=float(np.median([r["e_q_end"] for r in sel])),
                                    line_max_pct=float(max(r["line_loading_max"] or 0.0 for r in sel)),
                                    n_line_over_100=int(sum(1 for r in sel if (r["line_loading_max"] or 0.0) > 100.0)),
                                    n_winding_over_100=int(sum(1 for r in sel
                                                               if (r["winding_loading_max"] or 0.0) > 100.0)),
                                    n_inadmissible=int(sum(1 for r in sel if "inadmissible" in (r["outcome"] or ""))))
    out["h_gv4"] = h4
    return out


TOL_TRACK = 1.0


def write_grid_dat(run: Path, ev: Dict[str, Any]) -> List[Path]:
    rows = load_grid(run)
    out = run / "tikz"
    out.mkdir(exist_ok=True)
    paths = []
    # gv_resid.dat
    p = out / "gv_resid.dat"
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("group c taps e_med e_q25 e_q75 n\n")
        for grp, variants, kind in (("E1", ("ref",), "E1"), ("E2", ("dist_far", "split_conc"), "E2")):
            for c in g.GRID_C:
                for t in ("held", "enabled"):
                    e = [r["e_q_end"] for r in rows if r["variant"] in variants and r["kind"] == kind
                         and r["c"] == c and r["taps"] == t and abs(r["fraction"] - 0.9) < 1e-9
                         and r["e_q_end"] is not None]
                    if e:
                        fh.write(f"{grp} {c:g} {t} {np.median(e):.4f} {np.percentile(e, 25):.4f} "
                                 f"{np.percentile(e, 75):.4f} {len(e)}\n")
    paths.append(p)
    # gv_trade_<case>.dat (wide: held and enabled columns)
    for v, d, f in TRADE_CASES:
        name = f"{v}_{d.replace('+', 'p').replace('-', 'm')}_{f:.1f}"
        p = out / f"gv_trade_{name}.dat"
        cols = ("e_q_end", "e_share", "df_v_e3pu", "v_margin_min_e3pu")
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("c " + " ".join(f"{k}_{t}" for t in ("held", "enabled") for k in cols) + "\n")
            for c in g.GRID_C:
                vals = []
                for t in ("held", "enabled"):
                    r = next((x for x in rows if x["variant"] == v and x["direction"] == d
                              and abs(x["fraction"] - f) < 1e-9 and x["taps"] == t and x["c"] == c), None)
                    if r is None or r["e_q_end"] is None:
                        vals += ["nan"] * 4
                    else:
                        vals += [f"{r['e_q_end']:.4f}", f"{r['e_q_end'] / abs(r['requested']):.4f}",
                                 f"{1e3 * r['df_v']:.4f}", f"{1e3 * r['v_margin_min']:.4f}"]
                fh.write(f"{c:g} " + " ".join(vals) + "\n")
        paths.append(p)
    # gv_pred.dat only if the static validation passed
    st = ev.get("h_gv2_static")
    if st and st["validation_passed"]:
        p = out / "gv_pred.dat"
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("case c e_sim e_pred\n")
            for x in st["pairs"]:
                case = x["key"].replace("__held", "").replace("+", "p").replace("-", "m")
                fh.write(f"{case} {x['c']:g} {x['e_sim']:.4f} {x['e_pred']:.4f}\n")
        paths.append(p)
    return paths


def grid_report(run: Path, ev: Dict[str, Any]) -> str:
    L = [f"K3-GV Stage G evaluation, run {run.name}", "",
         f"runs {ev['n_runs']}; outcomes {ev['outcomes']}",
         f"failures (solver/PF/abort): {ev['failures']['n']} = {100 * ev['failures']['share']:.2f} % "
         f"({'STOP: > 2 %' if ev['failures']['stop'] else 'below the 2 % stop rule'})"]
    if "repro_0012" in ev:
        r = ev["repro_0012"]
        L.append(f"reproduction of 0012 at c = 1 (same keys): {r['n']} requests, {r['n_exact']} exact, "
                 f"max |diff| {r['max_abs_diff']}")
    L += ["", "--- class counts per (c | taps)"]
    for k, v in ev["classes"].items():
        L.append(f"  {k:12s} {v}")
    L += ["", "--- objective-class shortfalls at c = 1 and their e_q_end at c = 0 (H-GV1 on the grid)"]
    for t, v in ev["objective_class"].items():
        L.append(f"  {t:8s} n {v['n_objective_c1']}, tracked at c = 0: {v['n_tracked_c0']}")
        for cse, a, b in zip(v["cases"], v["e_c1"], v["e_c0"]):
            L.append(f"      {cse[0]} {cse[1]} {cse[2]}: {a:.2f} -> {b if b is None else round(b, 2)}")
    m = ev["h_gv2_monotone"]
    L += ["", f"--- H-GV2 dose-response: e_q_end non-decreasing in c (tolerance {H2_TOL_MVAR} Mvar)",
          f"  {m['n_violations']} violations in {m['n_pairs']} adjacent pairs; {m['n_cases_violating']} of "
          f"{m['n_cases']} (request, taps) cases; by taps {m['by_taps']}"]
    for v in m["violations"]:
        L.append(f"    {v['case']}: c {v['c_from']:g} -> {v['c_to']:g}: {v['e_from']:.2f} -> {v['e_to']:.2f} "
                 f"(drop {v['drop']:.2f})")
    if "h_gv2_static" in ev:
        s = ev["h_gv2_static"]
        L += ["", "--- H-GV2 stationary point (taps held), |e_sim - e_pred| <= max(0.5, 0.2 e_pred)",
              f"  static validation {'PASSED' if s['validation_passed'] else 'FAILED (gv_pred.dat skipped)'}",
              f"  all: n {s['n']}, share ok {s['share_ok']:.3f}, Spearman {s['spearman']}"]
        for c, v in s["per_c"].items():
            L.append(f"  c {c}: n {v['n']}, share ok {v['share_ok']}, Spearman {v['spearman']}")
    L += ["", "--- H-GV3 limits: requests with a limit active at c = 1 (f <= 0.9): e_q_end(c=0) - e_q_end(c=1)"]
    for t, v in ev["h_gv3"].items():
        L.append(f"  {t:8s} n {v['n']}, median change {v['median_change']}, reductions > 1 Mvar "
                 f"{v['n_reduced_gt_1']}, tracked at c = 0 {v['n_tracked_c0']} (short at c = 1: "
                 f"{v['n_short_c1']}, of these tracked at c = 0: {v['n_short_c1_tracked_c0']})")
    L += ["", "--- H-GV4 price per (c | taps): df_v against the settle of the same (variant, c), mpu"]
    for k, v in ev["h_gv4"].items():
        L.append(f"  {k:12s} n {v['n']:3d} e_med {v['e_med']:6.2f}  df_v med {v['df_v_med_e3pu']:6.2f} "
                 f"[{v['df_v_q25']:6.2f}, {v['df_v_q75']:6.2f}] max {v['df_v_max']:6.2f}  v_margin min "
                 f"{v['v_margin_min_e3pu']:6.2f} med {v['v_margin_med_e3pu']:6.2f} (<0: {v['n_margin_neg']})  "
                 f"slack_max {v['slack_max']:.3g} (last 30 min: {v['slack_term_max']:.3g}; runs with slack "
                 f"{v['n_runs_slack']}, at most {v['n_slack_steps_max']} steps)  tap_ops sum {v['tap_ops_sum']} "
                 f"max {v['tap_ops_max']}  line max {v['line_max_pct']:.1f} % (>100: {v['n_line_over_100']}; "
                 f"windings >100: {v['n_winding_over_100']}; inadmissible {v['n_inadmissible']})")
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pilot", type=Path, help="pilot run folder")
    ap.add_argument("--grid", type=Path, help="Stage G run folder")
    ap.add_argument("--ref-run", type=Path, default=g.REF_RUN)
    a = ap.parse_args(argv)
    if a.grid is not None:
        root = Path(__file__).resolve().parents[2]
        ref = a.ref_run if a.ref_run.is_absolute() else root / a.ref_run
        ev = grid_eval(a.grid, ref)
        (a.grid / "k3_gv_eval.json").write_text(json.dumps(ev, indent=1, default=float), encoding="utf-8")
        paths = write_grid_dat(a.grid, ev)
        txt = grid_report(a.grid, ev)
        (a.grid / "k3_gv_eval.out").write_text(txt, encoding="utf-8")
        print(txt)
        print("wrote", a.grid / "k3_gv_eval.out", a.grid / "k3_gv_eval.json", *paths)
        return
    if a.pilot is None:
        ap.error("--pilot <run dir> or --grid <run dir>")
    rows = pilot_eval(a.pilot)
    with open(a.pilot / "pilot_eval.csv", "w", newline="", encoding="utf-8") as fh:
        flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows]
        keys = list(dict.fromkeys(k for r in flat for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    p = write_ts_dat(a.pilot)
    txt = report(a.pilot, rows)
    (a.pilot / "k3_gv_eval.out").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"wrote {a.pilot / 'pilot_eval.csv'}, {a.pilot / 'k3_gv_eval.out'}, {p}")


if __name__ == "__main__":
    main()
