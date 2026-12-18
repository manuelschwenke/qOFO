#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_12_case3_sts_support/k3_cap.py
=============================================

K3-CAP: request battery at a fixed boundary (thesis ``ch:case_sts:capability``,
``fig:case_sts:capability``; plan
``docs/architecture/2026-11-09_ch11_case_sts_experiment_plan.md`` § 3.1).

For every captured OP (``k3_ops.py`` -> ``ops.json``) and every request
direction r (``||r||_inf = 1``, one entry per coupling transformer):

* the zero request, once per OP (the reference of eq:case_sts:incremental_cost);
* amplitudes eta = fraction x declared edge, fractions ``FRACTIONS``.  The
  declared edge is the largest eta for which eta*r lies inside the CAIR
  intervals declared at the anchor, interface by interface (the marginal
  intervals; their product is not a joint feasibility certificate).  Where the
  declared edge is below ``MIN_EDGE_MVAR`` the absolute grid ``ABS_GRID_MVAR``
  is used, so a zero declaration never enters a ratio with a zero denominator;
* ``--refine``: a second pass adds ``N_REFINE`` evenly spaced amplitudes
  between the last ``tracked_admissible`` amplitude and the first one that is
  not, per (OP, direction).

Three references per (OP, direction) (``--table``, :func:`edges_table`;
author decision 2026-11-09): the **declared** edge (CAIR marginal intervals,
other interfaces free), the **joint** edge (:func:`joint_edge`, the same model
with the other interfaces held: an LP on the controller's sensitivity and IBG
ranges, no taps, no voltage limits) and the **delivered** edge
(:func:`request_edge`, measured in the closed loop), in two columns: over the
admissible requests only (the edge) and over all requests (diagnostic; it may
rest on a voltage-band violation; author decision 2026-11-10).

Each request is an independent test from the same captured plant and
controller state (:func:`sts_boundary.run_request`), held for ``HORIZON_S``;
the noise realisation is one per OP, shared by all its requests.  Results:
one JSON per request under ``runs/`` (metrics + compact trajectory), resumable
by the same call.

Variants of the battery (ADDED 2026-11-11, author: taps held, more noise
seeds, chi_OLTC = 1; each is its own run, the default reproduces run 0005):

* ``--freeze-taps``: coupler taps held at the anchor position, the controller
  told (as in K3-COST);
* ``--seed-reps 1,2``: further noise realisations per OP; rep k uses seed
  ``cfg seed + 1000 seed_k + 100000 k`` (rep 0 is the original) and its file
  key ends in ``__s<k>``.  Not combinable with the refinement, which brackets
  one realisation;
* ``--gamma-oltc-q 1``: the STS controller's tap weight in the interface-Q
  term (chi_OLTC; 0 as tuned) for this battery;
* ``--with-refine``: the refinement pass right after the first grid, in the
  same invocation.

Run:
    python -m experiments.ch_12_case3_sts_support.k3_cap --ops <dir>/ops.json --jobs 30
    python -m experiments.ch_12_case3_sts_support.k3_cap --ops ... --refine --run-dir <run>
    python -m experiments.ch_12_case3_sts_support.k3_cap --ops ... --dev-out <dir>   # no thesis run
    python -m experiments.ch_12_case3_sts_support.k3_cap --ops ... --table <run folder>  # edges.csv

Author: Manuel Schwenke / Claude Code (2026-11-09)
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUTF8", "1")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import socket
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

TARGET = "ch:case_sts:capability"
FEEDS = ["fig:case_sts:capability"]
FRACTIONS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
ABS_GRID_MVAR = (5.0, 10.0, 20.0, 30.0, 40.0, 50.0)
MIN_EDGE_MVAR = 1.0
N_REFINE = 4
HORIZON_S = 1800.0
ADMISSIBLE = ("tracked_admissible", "shortfall_admissible")


def directions(n: int) -> Dict[str, np.ndarray]:
    """D14 for n = 3: common +/-, single interface +/-, opposing pairs."""
    d: Dict[str, np.ndarray] = {"common+": np.ones(n), "common-": -np.ones(n)}
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        d[f"single{j}+"] = e.copy()
        d[f"single{j}-"] = -e
    for i in range(n):
        for j in range(i + 1, n):
            r = np.zeros(n)
            r[i], r[j] = 1.0, -1.0
            d[f"pair{i}{j}"] = r.copy()       # import at i, export at j
            d[f"pair{j}{i}"] = -r
    return d


def declared_edge(r: np.ndarray, dmin: Sequence[float], dmax: Sequence[float]) -> float:
    """Largest eta >= 0 with eta*r inside the declared marginal intervals."""
    lim = []
    for rj, lo, hi in zip(r, dmin, dmax):
        if rj > 0:
            lim.append(max(float(hi), 0.0) / rj)
        elif rj < 0:
            lim.append(max(-float(lo), 0.0) / -rj)
    return float(min(lim)) if lim else 0.0


def joint_edge(r: np.ndarray, ing: Dict[str, Any]) -> float:
    """Largest eta for which eta*r is reachable on the controller's own model.

    LP over the quantities the CAIR is computed from
    (:func:`sts_boundary.cair_ingredients`):
    ``max eta  s.t.  S du = eta r,  qmin - q0 <= du <= qmax - q0``
    (taps excluded and no voltage limits, as in CAIR).  The declared edge is
    the same bound with every other interface left free; the joint edge holds
    them at zero change, which is what a request with r_j = 0 asks.  Ranges
    that a noisy q0 puts on one side of zero are widened to contain zero.
    """
    from scipy.optimize import linprog
    S = np.asarray(ing["S"], float)
    q0 = np.asarray(ing["q0"], float)
    lo = np.minimum(np.asarray(ing["qmin"], float) - q0, 0.0)
    hi = np.maximum(np.asarray(ing["qmax"], float) - q0, 0.0)
    n = S.shape[1]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    res = linprog(c, A_eq=np.hstack([S, -np.asarray(r, float)[:, None]]),
                  b_eq=np.zeros(S.shape[0]),
                  bounds=[(float(a), float(b)) for a, b in zip(lo, hi)] + [(0.0, None)],
                  method="highs")
    if res.status != 0:
        raise RuntimeError(f"joint_edge LP: {res.message}")
    return float(res.x[-1])


def request_edge(rec: Dict[str, Any]) -> Dict[str, float]:
    """Amplitude a request realised along r: the binding component
    ``min_{j: r_j != 0} dQ_del,j / r_j``, capped at the requested eta (no credit
    for over-delivery), and the largest change at the interfaces with r_j = 0."""
    r = np.asarray(rec["r"], float)
    dq = np.asarray(rec["metrics"].get("dq_del", np.full(r.shape, np.nan)), float)
    on = r != 0
    ach = float(np.min(dq[on] / r[on])) if on.any() else 0.0
    off = float(np.max(np.abs(dq[~on]))) if (~on).any() else 0.0
    return dict(achieved=min(ach, float(rec["eta"])), off_axis=off)


def amplitudes(edge: float) -> Tuple[str, List[float]]:
    if edge < MIN_EDGE_MVAR:
        return "absolute", list(ABS_GRID_MVAR)
    return "declared", [round(f * edge, 3) for f in FRACTIONS]


def _seed_k(window: str) -> int:
    """Noise-seed offset of an OP: fixed per window, independent of --windows."""
    from experiments.ch_12_case3_sts_support.k3_ops import WINDOWS
    return WINDOWS.index(window) + 1 if window in WINDOWS else 0


def build_tasks(ops: Dict[str, Dict[str, Any]], *, freeze_taps: bool = False,
                seed_reps: Sequence[int] = (0,),
                gamma_oltc_q: Optional[float] = None) -> List[Dict[str, Any]]:
    """First grid.  The defaults give the tasks of run 0005; the options only
    add fields (and, for ``seed_rep`` > 0, a key suffix)."""
    opt = dict(taps="frozen" if freeze_taps else "enabled", gamma_oltc_q=gamma_oltc_q)
    tasks = []
    for rep in seed_reps:
        for w, op in sorted(ops.items()):
            if "error" in op:
                continue
            k = _seed_k(w)
            n = len(op["q_iface"])
            tasks.append(dict(op=w, path=op["path"], seed_k=k, seed_rep=int(rep),
                              direction="zero", r=[0.0] * n, eta=0.0, grid="zero", **opt))
            ing = op.get("cair_ingredients")
            for name, r in directions(n).items():
                edge = declared_edge(r, op["cair_dmin"], op["cair_dmax"])
                joint = joint_edge(r, ing) if ing else None
                grid, etas = amplitudes(edge)
                for eta in etas:
                    tasks.append(dict(op=w, path=op["path"], seed_k=k, seed_rep=int(rep),
                                      direction=name, r=r.tolist(), eta=float(eta), grid=grid,
                                      edge=edge, joint_edge=joint, **opt))
    return tasks


def edges_table(out: Path, ops: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per (OP, direction): declared, joint and delivered edge.

    The delivered edge is the largest :func:`request_edge` amplitude over the
    ``ADMISSIBLE`` requests of that direction (0 if there is none); the row
    also carries what limited it (off-axis change, tap operations, minimum
    voltage margin, outcome of that request).  ``delivered_all`` is the same
    maximum over all requests, with the outcome and voltage margin of its
    request.  Needs the CAIR ingredients in ``ops`` (``k3_ops --augment`` for
    older OPs).
    """
    by: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for d in _load_done(out):
        if d["direction"] != "zero" and d["op"] in ops:
            by.setdefault((d["op"], d["direction"]), []).append(d)
    rows = []
    for (w, name), recs in sorted(by.items()):
        op = ops[w]
        r = np.asarray(recs[0]["r"], float)
        declared = declared_edge(r, op["cair_dmin"], op["cair_dmax"])
        joint = joint_edge(r, op["cair_ingredients"])
        best_all = max(recs, key=lambda d: request_edge(d)["achieved"])
        e_all = request_edge(best_all)["achieved"]
        adm = [d for d in recs if d["metrics"]["outcome"] in ADMISSIBLE]
        best = max(adm, key=lambda d: request_edge(d)["achieved"]) if adm else None
        e = request_edge(best) if best else dict(achieved=0.0, off_axis=np.nan)
        m = best["metrics"] if best else {}
        rows.append(dict(op=w, direction=name, declared=declared, joint=joint,
                         delivered_adm=e["achieved"], delivered_all=e_all,
                         joint_over_declared=joint / declared if declared else np.nan,
                         adm_over_joint=e["achieved"] / joint if joint else np.nan,
                         all_over_joint=e_all / joint if joint else np.nan,
                         eta_at_delivered=best["eta"] if best else np.nan, off_axis=e["off_axis"],
                         tap_ops=m.get("tap_ops", -1), v_margin_min=m.get("v_margin_min", np.nan),
                         outcome=m.get("outcome", "none_admissible"),
                         outcome_all=best_all["metrics"]["outcome"],
                         v_margin_min_all=best_all["metrics"].get("v_margin_min"),
                         n_requests=len(recs), n_admissible=len(adm)))
    return rows


def refine_tasks(ops: Dict[str, Dict[str, Any]], done: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """N_REFINE amplitudes inside the first tracking/admissibility transition."""
    by: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for d in done:
        if d["direction"] != "zero":
            by.setdefault((d["op"], d["direction"]), []).append(d)
    if any(int(d.get("seed_rep", 0)) for d in done):
        raise ValueError("refinement brackets one noise realisation; not with --seed-reps")
    out = []
    for (w, name), rows in by.items():
        rows.sort(key=lambda d: d["eta"])
        lo = 0.0
        for d in rows:
            if d["metrics"]["outcome"] != "tracked_admissible":
                for eta in np.linspace(lo, d["eta"], N_REFINE + 2)[1:-1]:
                    out.append(dict(d, eta=round(float(eta), 3), grid="refine",
                                    metrics=None, traj=None))
                break
            lo = d["eta"]
    return out


def _key(t: Dict[str, Any]) -> str:
    rep = int(t.get("seed_rep", 0))
    return f"{t['op']}__{t['direction']}__{t['eta']:08.3f}" + (f"__s{rep}" if rep else "")


def _seed(cfg_seed: int, task: Dict[str, Any]) -> int:
    return int(cfg_seed) + 1000 * int(task["seed_k"]) + 100000 * int(task.get("seed_rep", 0))


_SNAP_CACHE: Dict[str, Any] = {}


def _one(task: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    snap = _SNAP_CACHE.get(task["path"])
    if snap is None:
        snap = _SNAP_CACHE[task["path"]] = sb.load_op(Path(task["path"]))
    seed = _seed(snap["config"].measurement_noise.seed, task)
    dq = float(task["eta"]) * np.asarray(task["r"], dtype=float)
    try:
        res = sb.run_request(snap, dq, horizon_s=HORIZON_S, noise_seed=seed,
                             freeze_taps=task.get("taps", "enabled") == "frozen",
                             gamma_oltc_q=task.get("gamma_oltc_q"))
        m = request_metrics(res)
        traj = dict(t=[r["time_s"] - res["rows"][0]["time_s"] for r in res["rows"]],
                    q=[r["q_iface"] for r in res["rows"]],
                    taps=[r["taps"] for r in res["rows"]],
                    vmin=[min(r["vm_mon"]) for r in res["rows"]],
                    vmax=[max(r["vm_mon"]) for r in res["rows"]],
                    q_base=res["q_base"], q_set=res["q_set"], caps=res["caps"])
    except Exception as exc:              # an aborted request is an outcome
        m = dict(outcome="abort", error=f"{type(exc).__name__}: {exc}")
        traj = None
    rec = dict(task, noise_seed=seed, metrics=m, traj=traj)
    p = Path(out_dir) / "runs" / f"{_key(task)}.json"
    p.write_text(json.dumps(rec, default=float), encoding="utf-8")
    return rec


def simulate(out: Path, tasks: List[Dict[str, Any]], jobs: int) -> Dict[str, int]:
    (out / "runs").mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (out / "runs" / f"{_key(t)}.json").exists()]
    print(f"tasks {len(tasks)}, to run {len(todo)}", flush=True)
    counts: Dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(_one, t, str(out)) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            o = f.result()["metrics"]["outcome"]
            counts[o] = counts.get(o, 0) + 1
            if i % 25 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} {counts}", flush=True)
    return counts


def _load_done(out: Path) -> List[Dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "runs").glob("*.json"))]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ops", type=Path, required=True, help="ops.json of k3_ops.py")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--windows", default="", help="subset, e.g. W1,W4")
    ap.add_argument("--dev-out", type=Path, default=None,
                    help="development folder; no thesis run is created")
    ap.add_argument("--run-dir", default=None, help="resume this thesis run")
    ap.add_argument("--note", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--table", type=Path, default=None,
                    help="write <dir>/edges.csv from the requests in <dir>/runs; no simulation")
    ap.add_argument("--freeze-taps", action="store_true",
                    help="coupler taps held at the anchor position (controller told)")
    ap.add_argument("--seed-reps", default="0",
                    help="noise realisations per OP, e.g. 1,2 (0 = the original seed)")
    ap.add_argument("--gamma-oltc-q", type=float, default=None,
                    help="STS tap weight in the interface-Q term (chi_OLTC); default: as tuned")
    ap.add_argument("--with-refine", action="store_true",
                    help="run the refinement pass right after the first grid")
    a = ap.parse_args(argv)
    seed_reps = [int(s) for s in a.seed_reps.split(",") if s.strip()]
    if (a.refine or a.with_refine) and any(seed_reps):
        ap.error("--refine/--with-refine bracket one noise realisation; not with --seed-reps > 0")
    ops = json.loads(a.ops.read_text(encoding="utf-8"))
    # OPs captured on another host (e5wimi) used on e5power: pickles next to ops.json.
    # Lazy import: k3_cost imports this module at load time.
    from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
    ops = resolve_paths(ops, a.ops)
    if a.windows:
        keep = {w.strip() for w in a.windows.split(",")}
        ops = {w: o for w, o in ops.items() if w in keep}

    if a.table is not None:
        import csv
        rows = edges_table(a.table, ops)
        with open(a.table / "edges.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"{'op':3s} {'direction':9s} {'decl':>6s} {'joint':>6s} {'d_adm':>6s} {'d_all':>6s} "
              f"{'j/d':>5s} {'adm/j':>5s} {'all/j':>5s} {'off':>5s} {'taps':>4s} {'vmarg':>6s} "
              f"outcome (adm edge) | outcome (all edge)")
        for r in rows:
            print(f"{r['op']:3s} {r['direction']:9s} {r['declared']:6.1f} {r['joint']:6.1f} "
                  f"{r['delivered_adm']:6.1f} {r['delivered_all']:6.1f} {r['joint_over_declared']:5.2f} "
                  f"{r['adm_over_joint']:5.2f} {r['all_over_joint']:5.2f} {r['off_axis']:5.1f} "
                  f"{r['tap_ops']:4d} {1e3 * r['v_margin_min']:6.1f} {r['outcome']} | {r['outcome_all']}")
        return

    def _go(out: Path) -> Dict[str, int]:
        (out / "ops.json").write_text(json.dumps(ops, indent=1), encoding="utf-8")
        if a.refine:
            return simulate(out, refine_tasks(ops, _load_done(out)), a.jobs)
        counts = simulate(out, build_tasks(ops, freeze_taps=a.freeze_taps, seed_reps=seed_reps,
                                           gamma_oltc_q=a.gamma_oltc_q), a.jobs)
        if a.with_refine:
            print("refinement pass", flush=True)
            for o, c in simulate(out, refine_tasks(ops, _load_done(out)), a.jobs).items():
                counts[o] = counts.get(o, 0) + c
        return counts

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        print("done:", _go(a.dev_out))
        return

    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.thesis_runs import start_thesis_run
    first = next(o for o in ops.values() if "error" not in o)
    snap = sb.load_op(Path(first["path"]))
    cfg = snap["config"]
    from experiments.ch_11_case2_multisystem import variants as _v
    with start_thesis_run(
            __file__, target=TARGET, feeds=FEEDS, config=cfg, paramset=_v.PARAMSET,
            parameters={
                "sts": first["sts_id"], "ops": {w: o.get("start") for w, o in ops.items()},
                "anchor": "O3, undisturbed, 30 min after window start (k3_ops.py)",
                "directions": list(directions(len(first["q_iface"]))),
                "fractions": list(FRACTIONS), "abs_grid_mvar": list(ABS_GRID_MVAR),
                "min_edge_mvar": MIN_EDGE_MVAR, "n_refine": N_REFINE,
                "horizon_s": HORIZON_S, "refine_pass": bool(a.refine),
                "with_refine": bool(a.with_refine),
                "taps": "frozen at the anchor position, controller told" if a.freeze_taps
                        else "enabled",
                "gamma_oltc_q": (a.gamma_oltc_q if a.gamma_oltc_q is not None
                                 else f"as tuned ({snap['controller'].config.gamma_oltc_q:g})"),
                "seed_reps": seed_reps,
                "references": "declared (CAIR marginal), joint (LP on the controller model, "
                              "other interfaces held, no taps), delivered (binding component)",
                "noise": (f"{cfg.measurement_noise.profile}, one seed per OP and rep "
                          "(cfg seed + 1000 seed_k + 100000 rep)"),
                "jobs": a.jobs, "host": socket.gethostname()},
            time_series="6 captured anchors W1--W6, profiles held (fixed boundary)",
            note=a.note, tag=a.tag, resume=a.run_dir) as run:
        counts = _go(run.root)
        run.describe_output("runs/", "<OP>__<direction>__<eta>.json: request, metrics, trajectory")
        run.describe_output("ops.json", "captured OPs (k3_ops.py): paths, interface P/Q, CAIR")
        print("done:", counts)


if __name__ == "__main__":
    main()
