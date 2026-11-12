#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_12_case3_sts_support/k3_swp.py
=============================================

K3-SWP: structural and operating-condition sweep of the selected STS at a fixed
boundary (thesis ``ch:case_sts:sweep``, ``tab:case_sts:sweep``,
``fig:case_sts:map``; design ``docs/architecture/2026-11-11_ch11_k3_swp_design.md``).

Two phases in one thesis run (resumable by the same call):

1. **Settle** -- per (variant, OP): ``sts_variants.prepare`` (edited STS at the
   reference boundary phasors, controller rebuilt as runner step 7) and
   ``sts_variants.settle`` (30-min zero request).  Writes
   ``settle/<variant>__<op>.json`` (outcome, settled flows and voltages, CAIR
   declared at the settled state, weight signature) and the settled snapshot
   ``settled/<variant>__<op>.pkl``.  A failed power flow or build is recorded
   as the variant's outcome; that (variant, OP) gets no battery.
2. **Battery** -- per settled (variant, OP): the zero request plus every
   direction of :func:`directions_for` at the amplitudes of :func:`amplitudes`:
   ``ABS_MVAR`` (common to all variants: cost at a matched request) and
   ``JOINT_FRACTIONS`` x the joint edge of the settled state (the LP on the
   variant controller's own model, ``k3_cap.joint_edge``), which brackets the
   delivered edge (K3-CAP 0005: transition near 1 x joint).  The declared edge
   is recorded for the reliability ratio, not requested.  Taps enabled for
   every variant; repeated with the taps held for ``sts_variants.TAPS_FROZEN_SET``.

   CHANGED 2026-11-12 after the development check ``_dev/2026-11-12_swp_dev1``:
   the first grid used 1x and 2x the DECLARED edge; 2x declared reached up to
   434 Mvar (single-interface directions, whose declared edge bounds one
   interface only), 3-8 x the delivered amount, and ended not settled with
   25-39 tap operations, so it measured no edge.

One noise realisation per OP, shared by all variants and both phases (seed
rule of K3-CAP: cfg seed + 1000 seed_k).  OPs W4, W5, W6 (author 2026-11-12).

Run:
    python -m experiments.ch_12_case3_sts_support.k3_swp --ops <0004>/ops.json --jobs 30
    python -m experiments.ch_12_case3_sts_support.k3_swp --ops ... --run-dir <run>      # resume
    python -m experiments.ch_12_case3_sts_support.k3_swp --ops ... --dev-out <dir> \
        --variants ref,Q0.5 --windows W6 --directions common+,single1- --amps 25,2x
    python -m experiments.ch_12_case3_sts_support.k3_swp --ops ... --table <run folder>

Author: Manuel Schwenke / Claude Code (2026-11-12)
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUTF8", "1")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import socket
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.ch_12_case3_sts_support import sts_variants as sv
from experiments.ch_12_case3_sts_support.k3_cap import (ADMISSIBLE, MIN_EDGE_MVAR, _seed_k,
                                                        declared_edge, joint_edge, request_edge)

TARGET = "ch:case_sts:sweep"
FEEDS = ["fig:case_sts:map", "tab:case_sts:sweep"]
WINDOWS = ("W4", "W5", "W6")
#: Common absolute amplitude [Mvar per unit of ||r||_inf].
ABS_MVAR = (25.0,)
#: Fractions of the joint edge at the settled variant OP.
JOINT_FRACTIONS = (0.75, 1.0, 1.5)
#: Grid where the joint edge is below MIN_EDGE_MVAR (no IBG capability).
ABS_FALLBACK_MVAR = (5.0, 10.0, 25.0, 50.0)
SETTLE_S = 1800.0
HORIZON_S = 1800.0


# =============================================================================
#  Design
# =============================================================================

def directions_for(positions: Sequence[int]) -> Dict[str, List[float]]:
    """Request directions for the kept couplers, named by their REFERENCE
    positions so that the same name means the same coupler in every variant.
    Three couplers: common +/-, single +/- each, the opposing pair 1/2 (as
    K3-COST) = 10; two: common, singles, their pair = 8; one: +/- = 2."""
    pos = [int(p) for p in positions]
    n = len(pos)
    d: Dict[str, List[float]] = {"common+": [1.0] * n, "common-": [-1.0] * n}
    if n == 1:
        return d
    for k, p in enumerate(pos):
        e = [0.0] * n
        e[k] = 1.0
        d[f"single{p}+"] = list(e)
        d[f"single{p}-"] = [-x for x in e]
    i, j = (pos.index(1), pos.index(2)) if n == 3 else (0, 1)
    r = [0.0] * n
    r[i], r[j] = 1.0, -1.0
    d[f"pair{pos[i]}{pos[j]}"] = list(r)
    d[f"pair{pos[j]}{pos[i]}"] = [-x for x in r]
    return d


#: Largest ratio between consecutive amplitudes from ABS_MVAR up to the
#: smallest joint fraction (gap fill, e.g. one coupler: joint edge 348 Mvar).
MAX_STEP_RATIO = 2.0


def amplitudes(joint: float) -> Tuple[str, List[float]]:
    """``ABS_MVAR`` and ``JOINT_FRACTIONS`` x joint; where the smallest joint
    fraction lies more than ``MAX_STEP_RATIO`` above the absolute amplitude,
    geometric points fill the gap (CHANGED 2026-11-12 after the second
    development check: cpl_1 at W6 jumped from 25 to 261 Mvar, the admissible
    edge in between was unresolved; +282 requests over the design)."""
    if joint < MIN_EDGE_MVAR:
        return "absolute_fallback", list(ABS_FALLBACK_MVAR)
    etas = {round(float(a), 3) for a in ABS_MVAR} | {round(f * joint, 3) for f in JOINT_FRACTIONS}
    lo, hi = max(ABS_MVAR), min(JOINT_FRACTIONS) * joint
    if hi > MAX_STEP_RATIO * lo:
        k = int(np.ceil(np.log(hi / lo) / np.log(MAX_STEP_RATIO))) - 1
        etas |= {round(lo * (hi / lo) ** ((i + 1) / (k + 1)), 3) for i in range(k)}
    return "abs+joint", sorted(etas)


def settle_tasks(ops: Dict[str, Dict[str, Any]], variants: Sequence[str],
                 windows: Sequence[str]) -> List[Dict[str, Any]]:
    out = []
    for name in variants:
        for w in windows:
            op = ops[w]
            out.append(dict(phase="settle", variant=name, group=sv.VARIANTS[name]["group"],
                            op=w, path=op["path"], seed_k=_seed_k(w)))
    return out


def battery_tasks(settles: List[Dict[str, Any]], *, directions: Optional[Sequence[str]] = None,
                  amps: Optional[Sequence[str]] = None,
                  frozen_set: Sequence[str] = sv.TAPS_FROZEN_SET) -> List[Dict[str, Any]]:
    """Requests of every settled (variant, OP).  ``directions`` / ``amps``
    filter for development only (``amps``: "25" absolute, "2x" fraction)."""
    out = []
    for s in settles:
        if s.get("status") != "settled":
            continue
        pos = s["positions"]
        taps_list = ["enabled"] + (["frozen"] if s["variant"] in frozen_set else [])
        for taps in taps_list:
            base = dict(phase="battery", variant=s["variant"], group=s["group"], op=s["op"],
                        seed_k=s["seed_k"], positions=pos, taps=taps)
            out.append(dict(base, direction="zero", r=[0.0] * len(pos), eta=0.0, grid="zero",
                            edge=None))
            for name, r in directions_for(pos).items():
                if directions and name not in directions:
                    continue
                edge = declared_edge(np.asarray(r), s["cair_dmin"], s["cair_dmax"])
                joint = joint_edge(np.asarray(r), s["cair_ingredients"])
                grid, etas = amplitudes(joint)
                for eta in etas:
                    if amps and not _amp_selected(eta, joint, amps):
                        continue
                    out.append(dict(base, direction=name, r=list(r), eta=float(eta), grid=grid,
                                    edge=edge, joint_edge=joint))
    return out


def _amp_selected(eta: float, edge: float, amps: Sequence[str]) -> bool:
    for a in amps:
        a = a.strip()
        if a.endswith("x") and abs(eta - round(float(a[:-1]) * edge, 3)) < 1e-9:
            return True
        if not a.endswith("x") and abs(eta - float(a)) < 1e-9:
            return True
    return False


def _skey(t: Dict[str, Any]) -> str:
    return f"{t['variant']}__{t['op']}"


def _bkey(t: Dict[str, Any]) -> str:
    return f"{t['variant']}__{t['op']}__{t['taps']}__{t['direction']}__{t['eta']:08.3f}"


# =============================================================================
#  Workers
# =============================================================================

_SNAPS: "OrderedDict[str, Any]" = OrderedDict()
_LRU = 6


def _cached(path: str):
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    if path in _SNAPS:
        _SNAPS.move_to_end(path)
        return _SNAPS[path]
    snap = sb.load_op(Path(path))
    _SNAPS[path] = snap
    while len(_SNAPS) > _LRU:
        _SNAPS.popitem(last=False)
    return snap


def _seed(snap, task) -> int:
    return int(snap["config"].measurement_noise.seed) + 1000 * int(task["seed_k"])


def _last_state(net, hv) -> Dict[str, Any]:
    t = [int(x) for x in hv.coupling_trafo_indices]
    b = [int(x) for x in hv.bus_indices]
    return dict(q_iface=net.res_trafo3w.loc[t, "q_hv_mvar"].astype(float).tolist(),
                p_iface=net.res_trafo3w.loc[t, "p_hv_mw"].astype(float).tolist(),
                taps=[int(net.trafo3w.at[x, "tap_pos"]) for x in t],
                v_min=float(net.res_bus.loc[b, "vm_pu"].min()),
                v_max=float(net.res_bus.loc[b, "vm_pu"].max()),
                line_loading_max=float(net.res_line.loc[[int(x) for x in hv.line_indices],
                                                        "loading_percent"].max()),
                winding_loading_max=float(net.res_trafo3w.loc[t, "loading_percent"].max()))


def _settle_one(task: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    snap = _cached(task["path"])
    seed = _seed(snap, task)
    rec = dict(task, noise_seed=seed, positions=list(sv.coupler_positions(task["variant"])))
    try:
        var = sv.prepare(snap, task["variant"], noise_seed=seed)
        rec.update(var["loop_gain"])
        rec["weights"] = sv.weights_signature(var["controller"], kappa=var["loop_gain"]["kappa"])
        rec["initial"] = _last_state(var["net"], var["hv"])
        settled, res = sv.settle(var, noise_seed=seed, horizon_s=SETTLE_S)
        m = request_metrics(res)
        rec["settle_metrics"] = m
        rec["q_base_initial"] = res["q_base"]
        if settled is None:
            rec.update(status="settle_pf_fail", error=res["pf_fail"])
        else:
            rec.update(status="settled", outcome=m["outcome"], **_last_state(settled["net"],
                                                                             settled["hv"]))
            rec.update(sv.declared_at(settled, noise_seed=seed))
            p = Path(out_dir) / "settled" / f"{_skey(task)}.pkl"
            sb.save_op(settled, p)
            rec["settled_path"] = str(p)
    except Exception as exc:            # a failed variant OP is an outcome
        rec.update(status="prepare_failed", error=f"{type(exc).__name__}: {exc}")
    (Path(out_dir) / "settle" / f"{_skey(task)}.json").write_text(
        json.dumps(rec, default=float), encoding="utf-8")
    return rec


def _battery_one(task: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    snap = _cached(str(Path(out_dir) / "settled" / f"{_skey(task)}.pkl"))
    seed = _seed(snap, task)
    dq = float(task["eta"]) * np.asarray(task["r"], dtype=float)
    try:
        res = sb.run_request(snap, dq, horizon_s=HORIZON_S, noise_seed=seed,
                             freeze_taps=task["taps"] == "frozen")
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
    (Path(out_dir) / "runs" / f"{_bkey(task)}.json").write_text(
        json.dumps(rec, default=float), encoding="utf-8")
    return rec


def _pool(out: Path, tasks: List[Dict[str, Any]], jobs: int, fn, key, sub: str,
          label: str) -> Dict[str, int]:
    (out / sub).mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (out / sub / f"{key(t)}.json").exists()]
    print(f"[{label}] tasks {len(tasks)}, to run {len(todo)}", flush=True)
    counts: Dict[str, int] = {}
    if not todo:
        return counts
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(fn, t, str(out)) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            o = r.get("outcome", r.get("status")) if label == "settle" else r["metrics"]["outcome"]
            counts[str(o)] = counts.get(str(o), 0) + 1
            if i % 25 == 0 or i == len(futs):
                print(f"  [{label}] {i}/{len(futs)} {counts}", flush=True)
    return counts


def load_dir(out: Path, sub: str) -> List[Dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / sub).glob("*.json"))]


def simulate(out: Path, ops, variants, windows, jobs: int, *, directions=None, amps=None,
             frozen_set=sv.TAPS_FROZEN_SET, phase: str = "all") -> Dict[str, Dict[str, int]]:
    (out / "settled").mkdir(parents=True, exist_ok=True)
    res = {}
    if phase in ("all", "settle"):
        res["settle"] = _pool(out, settle_tasks(ops, variants, windows), jobs, _settle_one,
                              _skey, "settle", "settle")
    if phase in ("all", "battery"):
        settles = [s for s in load_dir(out, "settle")
                   if s["variant"] in variants and s["op"] in windows]
        tasks = battery_tasks(settles, directions=directions, amps=amps, frozen_set=frozen_set)
        # group the tasks of one settled snapshot together (worker cache)
        tasks.sort(key=lambda t: (_skey(t), t["taps"], t["direction"], t["eta"]))
        res["battery"] = _pool(out, tasks, jobs, _battery_one, _bkey, "runs", "battery")
    return res


# =============================================================================
#  Tables
# =============================================================================

def tables(out: Path) -> Dict[str, List[Dict[str, Any]]]:
    """``swp_settle.csv`` (variant OPs), ``swp_requests.csv`` (one row per
    request, Delta f_V against the zero request of the same variant, OP and tap
    policy), ``swp_edges.csv`` (declared, joint, delivered edge per variant, OP,
    taps, direction, and the ratio to ``ref``, per binding coupler and as total
    Q over the requested couplers).  Inadmissible and failed points stay in,
    with their class."""
    settles = {(_skey(s)): s for s in load_dir(out, "settle")}
    s_rows = []
    for k, s in sorted(settles.items()):
        m = s.get("settle_metrics") or {}
        s_rows.append(dict(variant=s["variant"], group=s["group"], op=s["op"],
                           status=s["status"], outcome=s.get("outcome"),
                           error=s.get("error"), kappa=s.get("kappa"),
                           lambda_ibg_unscaled=s.get("lambda_ibg_unscaled"),
                           lambda_ibg=s.get("lambda_ibg"), lambda_all=s.get("lambda_all"),
                           e_q_end=m.get("e_q_end"),
                           tap_ops=m.get("tap_ops"), v_margin_min=m.get("v_margin_min"),
                           v_min=s.get("v_min"), v_max=s.get("v_max"),
                           line_loading_max=s.get("line_loading_max"),
                           winding_loading_max=s.get("winding_loading_max"),
                           positions=s.get("positions"), q_iface=s.get("q_iface"),
                           p_iface=s.get("p_iface"), taps=s.get("taps"),
                           cair_dmin=s.get("cair_dmin"), cair_dmax=s.get("cair_dmax")))
    reqs = load_dir(out, "runs")
    zero = {(d["variant"], d["op"], d["taps"]): d for d in reqs if d["direction"] == "zero"}
    r_rows = []
    by: Dict[Tuple, List[Dict[str, Any]]] = {}
    for d in reqs:
        m = d["metrics"]
        z = zero.get((d["variant"], d["op"], d["taps"]))
        fz = (z or {}).get("metrics", {}).get("f_v")
        e = request_edge(d) if d["direction"] != "zero" and "dq_del" in m else {}
        r_rows.append(dict(variant=d["variant"], group=d["group"], op=d["op"], taps=d["taps"],
                           direction=d["direction"], eta=d["eta"], grid=d["grid"],
                           edge_declared=d.get("edge"), outcome=m.get("outcome"),
                           e_q_end=m.get("e_q_end"), achieved=e.get("achieved"),
                           off_axis=e.get("off_axis"), f_v=m.get("f_v"),
                           d_f_v=(m["f_v"] - fz) if fz is not None and "f_v" in m else None,
                           v_margin_min=m.get("v_margin_min"), tap_ops=m.get("tap_ops"),
                           line_loading_max=m.get("line_loading_max"),
                           winding_loading_max=m.get("winding_loading_max"),
                           wall_s=m.get("wall_s")))
        if d["direction"] != "zero":
            by.setdefault((d["variant"], d["op"], d["taps"], d["direction"]), []).append(d)
    e_rows = []
    for (v, w, taps, name), recs in sorted(by.items()):
        s = settles.get(f"{v}__{w}", {})
        r = np.asarray(recs[0]["r"], float)
        declared = declared_edge(r, s["cair_dmin"], s["cair_dmax"])
        joint = joint_edge(r, s["cair_ingredients"])
        adm = [d for d in recs if d["metrics"].get("outcome") in ADMISSIBLE]
        best = max(adm, key=lambda d: request_edge(d)["achieved"]) if adm else None
        best_all = max(recs, key=lambda d: request_edge(d)["achieved"]
                       if "dq_del" in d["metrics"] else -1.0)
        fz = zero.get((v, w, taps), {}).get("metrics", {}).get("f_v")
        dfv = {}
        for a in ABS_MVAR:
            hit = [d for d in recs if abs(d["eta"] - a) < 1e-9 and "f_v" in d["metrics"]]
            dfv[f"d_f_v_{a:g}"] = (hit[0]["metrics"]["f_v"] - fz) if hit and fz is not None else None
            dfv[f"outcome_{a:g}"] = hit[0]["metrics"]["outcome"] if hit else None
        d_adm = request_edge(best)["achieved"] if best else 0.0
        e_rows.append(dict(variant=v, group=sv.VARIANTS[v]["group"], op=w, taps=taps,
                           direction=name, declared=declared, joint=joint,
                           delivered_adm=d_adm,
                           delivered_all=(request_edge(best_all)["achieved"]
                                          if "dq_del" in best_all["metrics"] else None),
                           n_active=int(np.count_nonzero(r)),
                           delivered_total_adm=d_adm * float(np.abs(r).sum()),
                           outcome_at_edge=best["metrics"]["outcome"] if best else "none_admissible",
                           n_requests=len(recs), n_admissible=len(adm), **dfv))
    ref = {(e["op"], e["taps"], e["direction"]): e for e in e_rows if e["variant"] == "ref"}
    for e in e_rows:
        r0 = ref.get((e["op"], e["taps"], e["direction"]))
        e["delivered_over_ref"] = (e["delivered_adm"] / r0["delivered_adm"]
                                   if r0 and r0["delivered_adm"] else None)
        # Total Q along the request: the binding amplitude times ||r||_1, i.e.
        # summed over the requested couplers.  Equal to delivered_over_ref
        # unless the variant keeps fewer couplers than ref (common directions).
        e["total_over_ref"] = (e["delivered_total_adm"] / r0["delivered_total_adm"]
                               if r0 and r0["delivered_total_adm"] else None)
        e["declared_over_ref"] = (e["declared"] / r0["declared"]
                                  if r0 and r0["declared"] else None)
        for a in ABS_MVAR:
            k = f"d_f_v_{a:g}"
            e[f"{k}_minus_ref"] = (e[k] - r0[k] if r0 and e[k] is not None
                                   and r0[k] is not None else None)
    return dict(settle=s_rows, requests=r_rows, edges=e_rows)


def write_tables(out: Path) -> None:
    for name, rows in tables(out).items():
        if not rows:
            continue
        with open(out / f"swp_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"wrote {out / f'swp_{name}.csv'} ({len(rows)} rows)")


# =============================================================================
#  CLI
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ops", type=Path, required=True, help="ops.json of k3_ops.py")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--windows", default=",".join(WINDOWS))
    ap.add_argument("--variants", default="", help="subset (development only)")
    ap.add_argument("--directions", default="", help="subset (development only)")
    ap.add_argument("--amps", default="", help="subset, e.g. 25,2x (development only)")
    ap.add_argument("--phase", default="all", choices=("all", "settle", "battery"))
    ap.add_argument("--dev-out", type=Path, default=None,
                    help="development folder; no thesis run is created")
    ap.add_argument("--run-dir", default=None, help="resume this thesis run")
    ap.add_argument("--note", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--table", type=Path, default=None,
                    help="write swp_*.csv from <dir>/settle and <dir>/runs; no simulation")
    a = ap.parse_args(argv)

    if a.table is not None:
        write_tables(a.table)
        return
    ops = json.loads(a.ops.read_text(encoding="utf-8"))
    from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
    ops = resolve_paths(ops, a.ops)
    windows = [w.strip() for w in a.windows.split(",") if w.strip()]
    variants = [v.strip() for v in a.variants.split(",") if v.strip()] or list(sv.VARIANTS)
    directions = [d.strip() for d in a.directions.split(",") if d.strip()] or None
    amps = [x.strip() for x in a.amps.split(",") if x.strip()] or None
    unknown = sorted(set(variants) - set(sv.VARIANTS))
    if unknown:
        ap.error(f"unknown variants {unknown}")
    if a.dev_out is None and (a.variants or a.directions or a.amps
                              or tuple(windows) != WINDOWS or a.phase != "all"):
        ap.error("--variants/--directions/--amps/--windows/--phase only with --dev-out")

    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    # Guard before anything is simulated: every variant on every OP.
    for w in windows:
        sv.assert_controlled(sb.load_op(Path(ops[w]["path"])), variants)
    print(f"guard: {len(variants)} variants x {len(windows)} OPs controlled", flush=True)

    def _go(out: Path) -> Dict[str, Dict[str, int]]:
        (out / "ops.json").write_text(json.dumps(ops, indent=1), encoding="utf-8")
        (out / "variants.json").write_text(json.dumps(
            {n: dict(v, edits=[[e, kw] for e, kw in v["edits"]],
                     fields=sorted(f"{t}.{c}" for t, c in sv.allowed_fields(n)))
             for n, v in sv.VARIANTS.items() if n in variants}, indent=1, default=list),
            encoding="utf-8")
        return simulate(out, ops, variants, windows, a.jobs, directions=directions, amps=amps,
                        phase=a.phase)

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        print("done:", _go(a.dev_out))
        return

    from experiments.ch_11_case2_multisystem import variants as _v
    from experiments.thesis_runs import start_thesis_run
    snap = sb.load_op(Path(ops[windows[0]]["path"]))
    cfg = snap["config"]
    with start_thesis_run(
            __file__, target=TARGET, feeds=FEEDS, config=cfg, paramset=_v.PARAMSET,
            parameters={
                "sts": snap["sts_id"], "ops": {w: ops[w].get("start") for w in windows},
                "anchor": "O3, undisturbed, 30 min after window start (k3_ops.py)",
                "route": "A: STS edited on the captured OP, isolated at the reference "
                         "boundary phasors, controller rebuilt as runner step 7 (weights "
                         "unchanged, local model at the variant OP), 30-min zero request",
                "loop_gain_rule": (f"if lambda_max over the IBG columns > {sv.lambda_cap():.4g} "
                                   "(design_lambda_max_B_sts), all STS g_w x kappa = "
                                   "lambda/cap (author 2026-11-12)"),
                "variants": {n: dict(group=v["group"], label=v["label"],
                                     edits=[[e, kw] for e, kw in v["edits"]])
                             for n, v in sv.VARIANTS.items()},
                "taps_frozen_set": list(sv.TAPS_FROZEN_SET),
                "directions": "common +/-, single +/- per kept coupler, pair 1/2 "
                              "(named by reference coupler position)",
                "abs_mvar": list(ABS_MVAR), "joint_fractions": list(JOINT_FRACTIONS),
                "max_step_ratio": MAX_STEP_RATIO,
                "amplitude_basis": "joint edge at the settled variant OP (k3_cap.joint_edge); "
                                   "declared edge recorded, not requested",
                "abs_fallback_mvar": list(ABS_FALLBACK_MVAR), "min_edge_mvar": MIN_EDGE_MVAR,
                "settle_s": SETTLE_S, "horizon_s": HORIZON_S,
                "noise": (f"{cfg.measurement_noise.profile}, one seed per OP shared by all "
                          "variants (cfg seed + 1000 seed_k)"),
                "jobs": a.jobs, "host": socket.gethostname()},
            time_series="3 captured anchors W4, W5, W6, profiles held (fixed boundary)",
            note=a.note, tag=a.tag, resume=a.run_dir) as run:
        counts = _go(run.root)
        run.describe_output("settle/", "<variant>__<OP>.json: variant OP after the 30-min "
                            "zero request, CAIR declared there, weight signature")
        run.describe_output("settled/", "<variant>__<OP>.pkl: settled snapshot (isolated net "
                            "and controller), start of every request")
        run.describe_output("runs/", "<variant>__<OP>__<taps>__<direction>__<eta>.json: "
                            "request, metrics, trajectory")
        run.describe_output("variants.json", "variant registry (sts_variants.VARIANTS)")
        print("done:", counts)


if __name__ == "__main__":
    main()
