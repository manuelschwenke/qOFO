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


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pilot", type=Path, help="pilot run folder")
    a = ap.parse_args(argv)
    if a.pilot is None:
        ap.error("--pilot <run dir> (the grid evaluation follows with Stage G)")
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
