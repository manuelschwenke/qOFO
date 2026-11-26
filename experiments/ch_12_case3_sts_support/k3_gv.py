"""K3-GV: does the STS voltage weight cause the residual of feasible requests?

Handover ``Z:\\Python_Projekte\\HANDOVER_k3_gv_2026-11-26.md`` (thesis
``ch:case_sts:controller``, planned ``fig:case_sts:tradeoff``).

The STS objective is ``g_q ||Q - Q_set||^2 + g_v ||V_mon - V_set||^2``.  A
settled OFO state is a stationary point of this weighted objective within the
limits, so the controller can stop short of a request the network could
deliver.  This paired ablation scales the voltage weight, ``g_v = c * g_v0``,
and repeats Layer B requests (``k3_swp2_real``, run 0012) from a zero request
settled WITH THE SAME WEIGHT.

Weight switch (handover section 3): in a copy of ``k3_swp2_real.prepare``,
after ``build_sts_controller`` and BEFORE the loop-gain cap,
``ctrl.config = dataclasses.replace(ctrl.config, g_v=c * g_v0)``; then
``cap_loop_gain(ctrl, lambda_cap())`` exactly as Layer B.  The controller reads
``config.g_v`` at every step (gradient), so the settled controller carries the
weight into every request started from it.  Noise seeds are Layer B's
(``_seed(snap, "W6")``), identical in all arms.

Stages:
  pilot  R0 gate (c = 1: settle ref, dist_far, split_conc; anchors ref E1+/-
         0.9 over 60 min, all against run 0012), then, if R0 passes, the six
         E2 cases of the handover at c in {1, 0}, taps enabled, 240 min.
  grid   ref, dist_far, split_conc; every E1 +/- and E2 j +/- of Layer A at
         f in {0.5, 0.9}; c in {0, 0.25, 1, 4}; taps enabled and held; 60 min.

Per request: ``metrics_sts.request_metrics`` and the classification of
``k3_swp2_real._request_one`` (realised fraction, off-axis flow, active
limits, class), the same metrics over the first 60 min (``m60``), e_q at 60,
120, 240 min, and a compact time series per STS step (``ts/<key>.csv``: t,
interface flows, e_q, spatial RMS of V_mon - V_set, taps, active limits); the
full rows go to ``rows/<key>.json.gz``.

  python -X utf8 -m experiments.ch_12_case3_sts_support.k3_gv --stage pilot --jobs 12 --tag k3_gv_pilot
  python -X utf8 -m experiments.ch_12_case3_sts_support.k3_gv --table <run dir>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import dataclasses
import gzip
import json
import socket
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.ch_12_case3_sts_support import k3_swp2_real as kr

TARGET = "ch:case_sts:controller"
FEEDS = ["fig:case_sts:tradeoff"]
WINDOW = "W6"
SETTLE_S = kr.SETTLE_S                      # 30 min zero request per (variant, c)
TOL_SHORT_MVAR = kr.TOL_SHORT_MVAR

CAP_RUN = Path("results/ch_12_case3_sts_support/0011_2026-11-12_230355_k3_swp2_k3_swp2_capA")
REF_RUN = Path("results/ch_12_case3_sts_support/0012_2026-11-12_231127_k3_swp2_real_k3_swp2_realB")

#: pilot (handover section 5): (variant, direction, fraction), taps enabled
PILOT_CASES: Tuple[Tuple[str, str, float], ...] = (
    ("dist_far", "E2T1+", 0.9), ("dist_far", "E2T2-", 0.9), ("dist_far", "E2T3+", 0.9),
    ("split_conc", "E2T1+", 0.9), ("split_conc", "E2T1-", 0.9), ("split_conc", "E2T3-", 0.9))
PILOT_C = (1.0, 0.0)
PILOT_HORIZON_S = 14400.0
ANCHORS: Tuple[Tuple[str, str, float], ...] = (("ref", "E1+", 0.9), ("ref", "E1-", 0.9))
ANCHOR_HORIZON_S = 3600.0
R0_VARIANTS = ("ref", "dist_far", "split_conc")

#: grid (handover section 6)
GRID_VARIANTS = ("ref", "dist_far", "split_conc")
GRID_FRACTIONS = (0.5, 0.9)
GRID_C = (0.0, 0.25, 1.0, 4.0)
GRID_TAPS = ("enabled", "held")
GRID_HORIZON_S = 3600.0

#: R0 tolerances (handover section 5)
R0_KAPPA_TOL = 1e-6
R0_Q_TOL_MVAR = 0.05
R0_FV_TOL_PU = 1e-4
R0_EQ_TOL_MVAR = 0.1

CHECKPOINTS_MIN = (60.0, 120.0, 240.0)


def ctag(c: float) -> str:
    return f"gv{float(c):g}"


def settle_key(variant: str, c: float) -> str:
    return f"{variant}__{ctag(c)}"


def req_key(t: Dict[str, Any]) -> str:
    return f"{t['variant']}__{ctag(t['c'])}__{t['taps']}__{t['direction']}__{t['fraction']:.2f}"


# -----------------------------------------------------------------------------
#  Controller with the scaled voltage weight
# -----------------------------------------------------------------------------

def prepare_gv(snapshot: Dict[str, Any], var: Dict[str, Any], *, noise_seed: int,
               c: float) -> Dict[str, Any]:
    """``k3_swp2_real.prepare`` with ``g_v = c * g_v0`` set before the cap."""
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    cfg = snapshot["config"]
    net_full, hv = var["net"], var["hv"]
    net_iso = sb.isolate(dict(snapshot, net=net_full, hv=hv))
    sb.make_plant(net_iso, cfg).advance()
    ctrl = sv.build_sts_controller(net_iso, net_full, hv, cfg, snapshot["controller"], noise_seed=noise_seed)
    g_v0 = float(ctrl.config.g_v)
    ctrl.config = dataclasses.replace(ctrl.config, g_v=float(c) * g_v0)
    lam_c = sv.loop_gain(ctrl)                       # at the scaled weight, before the cap
    gain = sv.cap_loop_gain(ctrl, sv.lambda_cap())
    weights = dict(g_q=float(ctrl.config.g_q), g_v0=g_v0, g_v=float(ctrl.config.g_v), c=float(c),
                   lambda_ibg_scaled_g_v=lam_c["lambda_ibg"], lambda_all_scaled_g_v=lam_c["lambda_all"],
                   signature=sv.weights_signature(ctrl, gain["kappa"]))
    ref_t = [int(t) for t in snapshot["hv"].coupling_trafo_indices]
    return dict(sts_id=snapshot["sts_id"], step=int(snapshot["step"]), time_s=float(snapshot["time_s"]),
                config=cfg, hv=hv, net=net_iso, controller=ctrl, isolated=True, variant=var["variant"],
                loop_gain=gain, weights=weights,
                coupler_positions=tuple(ref_t.index(int(t)) for t in hv.coupling_trafo_indices),
                q_set_coupled_mvar=snapshot.get("q_set_coupled_mvar"))


def _settle_gv(variant: str, c: float, window: str, ops_path: str, zones: Dict[int, int],
               out: str) -> Dict[str, Any]:
    import warnings
    warnings.filterwarnings("ignore")
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    t0 = time.perf_counter()
    snap = kr._load(ops_path)
    seed = kr._seed(snap, window)
    key = settle_key(variant, c)
    rec: Dict[str, Any] = dict(variant=variant, c=float(c), window=window, noise_seed=seed, key=key)
    try:
        var = prepare_gv(snap, v2.apply(snap, variant, zones), noise_seed=seed, c=c)
        rec.update(var["loop_gain"], weights=var["weights"], positions=list(var["coupler_positions"]))
        settled, res = sv.settle(var, noise_seed=seed, horizon_s=SETTLE_S)
        m = request_metrics(res)
        rec.update(settle_metrics=m, q_base_initial=res["q_base"])
        if settled is None:
            rec.update(status="settle_pf_fail", error=res["pf_fail"])
        else:
            p = Path(out) / "settled" / f"{key}.pkl"
            sb.save_op(settled, p)
            rec.update(status="settled", outcome=m["outcome"], settled_path=str(p),
                       q_settled=res["rows"][-1]["q_iface"])
    except Exception as exc:  # noqa: BLE001 -- a failed variant is an outcome
        rec.update(status="prepare_failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    rec["wall_s"] = time.perf_counter() - t0
    (Path(out) / "settle" / f"{key}.json").write_text(json.dumps(rec, default=float), encoding="utf-8")
    return rec


# -----------------------------------------------------------------------------
#  Requests
# -----------------------------------------------------------------------------

def layer_a_tasks(cap_run: Path, variant: str, window: str = WINDOW) -> Dict[str, Dict[str, Any]]:
    """Direction name -> request template of ``variant`` (``k3_swp2_real.request_tasks``)."""
    d = json.loads((cap_run / "cap" / f"{variant}__{window}.json").read_text("utf-8"))
    if d.get("status") != "done":
        raise RuntimeError(f"Layer A {variant} {window}: status {d.get('status')}")
    n = len(d["positions"])
    out = {}
    for r in d["rows"]:
        if r["kind"] not in ("E1", "E2") or r["value"] is None:
            continue
        if r["kind"] == "E1":
            vec = list(r["dq"])
            name = f"E1{'+' if r['sign'] > 0 else '-'}"
        else:
            vec = [0.0] * n
            vec[r["j"]] = r["value"]
            name = f"E2T{r['transformer']}{'+' if r['sign'] > 0 else '-'}"
        out[name] = dict(variant=variant, window=window, direction=name, kind=r["kind"], j=r["j"],
                         transformer=r["transformer"], sign=r["sign"], layer_a=r["value"],
                         layer_a_vec=vec, envelope=d["envelope"], band=d["band"])
    return out


def make_task(tmpl: Dict[str, Any], *, fraction: float, c: float, taps: str, horizon_s: float,
              role: str) -> Dict[str, Any]:
    t = dict(tmpl, fraction=float(fraction), c=float(c), taps=taps, horizon_s=float(horizon_s), role=role,
             dq=[float(fraction) * x for x in tmpl["layer_a_vec"]])
    t["key"] = req_key(t)
    return t


def pilot_tasks(cap_run: Path, phase: str) -> List[Dict[str, Any]]:
    out = []
    if phase == "r0":
        a = layer_a_tasks(cap_run, "ref")
        out += [make_task(a[d], fraction=f, c=1.0, taps="enabled", horizon_s=ANCHOR_HORIZON_S, role="anchor")
                for _, d, f in ANCHORS]
    else:
        for c in PILOT_C:
            for v, d, f in PILOT_CASES:
                out.append(make_task(layer_a_tasks(cap_run, v)[d], fraction=f, c=c, taps="enabled",
                                     horizon_s=PILOT_HORIZON_S, role="pilot"))
    return out


def grid_tasks(cap_run: Path) -> List[Dict[str, Any]]:
    out = []
    for v in GRID_VARIANTS:
        tm = layer_a_tasks(cap_run, v)
        for d in sorted(tm):
            for f in GRID_FRACTIONS:
                for c in GRID_C:
                    for taps in GRID_TAPS:
                        out.append(make_task(tm[d], fraction=f, c=c, taps=taps, horizon_s=GRID_HORIZON_S,
                                             role="grid"))
    return out


def _vrms(row: Dict[str, Any], v_set: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(row["vm_mon"], float) - v_set))))


def _cut(res: Dict[str, Any], horizon_s: float) -> Dict[str, Any]:
    """The result as if the request had ended at ``horizon_s``."""
    t0 = res["rows"][0]["time_s"]
    rows = [r for r in res["rows"] if r["time_s"] - t0 <= horizon_s + 1e-6]
    return dict(res, rows=rows)


def classify(task: Dict[str, Any], res: Dict[str, Any], m: Dict[str, Any]) -> Dict[str, Any]:
    """``k3_swp2_real._request_one``: realised fraction, off-axis flow, active limits, class."""
    req, dl = np.asarray(m["dq_req"]), np.asarray(m["dq_del"])
    if task["kind"] == "E1":
        realised = float(dl.sum() / req.sum()) if abs(req.sum()) > 1e-9 else None
        off = 0.0
    else:
        j = task["j"]
        realised = float(dl[j] / req[j]) if abs(req[j]) > 1e-9 else None
        off = float(max((abs(x) for k, x in enumerate(dl) if k != j), default=0.0))
    act = kr._active(res, task["envelope"], task["band"])
    short = m["e_q_end"] > TOL_SHORT_MVAR
    cls = (None if not short or not m["settled"] else ("saturation" if act else "objective"))
    return dict(realised_fraction=realised, off_axis_mvar=off, active=act, shortfall_class=cls,
                of_capability=(None if realised is None else realised * float(task["fraction"])),
                feasible=bool(float(task["fraction"]) <= 1.0),
                q_end=res["rows"][-1]["q_iface"], der_q_end=res["rows"][-1]["der_q"])


def time_series(task: Dict[str, Any], res: Dict[str, Any]) -> List[Dict[str, Any]]:
    q_set = np.asarray(res["q_set"], float)
    v_set = np.asarray(res["v_set"], float)
    t0 = res["rows"][0]["time_s"]
    out = []
    for r in res["rows"]:
        q = np.asarray(r["q_iface"], float)
        act = kr._active(dict(rows=[r], der_indices=res["der_indices"]), task["envelope"], task["band"])
        row = dict(t_s=r["time_s"] - t0)
        row.update({f"q{k + 1}": float(x) for k, x in enumerate(q)})
        row.update(e_q=float(np.max(np.abs(q - q_set))), v_rms=_vrms(r, v_set))
        row.update({f"tap{k + 1}": int(x) for k, x in enumerate(r["taps"])})
        row.update(n_active=len(act), z_slack=r.get("z_slack_max"))
        out.append(row)
    return out


def _request_gv(task: Dict[str, Any], out: str) -> Dict[str, Any]:
    import warnings
    warnings.filterwarnings("ignore")
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    o = Path(out)
    snap = kr._load(str(o / "settled" / f"{settle_key(task['variant'], task['c'])}.pkl"))
    seed = kr._seed(snap, task.get("window", WINDOW))
    extra: Dict[str, Any] = {}
    try:
        res = sb.run_request(snap, np.asarray(task["dq"], float), horizon_s=task["horizon_s"],
                             noise_seed=seed, freeze_taps=task["taps"] == "held")
        res["der_indices"] = [int(s) for s in snap["controller"].config.der_indices]
        m = request_metrics(res)
        m.update(classify(task, res, m))
        m["g_v"] = float(snap["controller"].config.g_v)
        for cp in CHECKPOINTS_MIN:
            m[f"e_q_{cp:g}min"] = sb.e_q(res, 60.0 * cp)
        if task["horizon_s"] > 3600.0 + 1e-6:
            r60 = _cut(res, 3600.0)
            m60 = request_metrics(r60)
            m60.update(classify(task, r60, m60))
            extra["m60"] = {k: m60[k] for k in ("outcome", "e_q_end", "shortfall_class", "settled", "f_v",
                                                 "v_margin_min", "tap_ops", "active", "realised_fraction")}
        ts = time_series(task, res)
        (o / "ts").mkdir(exist_ok=True)
        with open(o / "ts" / f"{task['key']}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ts[0]))
            w.writeheader()
            w.writerows(ts)
        (o / "rows").mkdir(exist_ok=True)
        with gzip.open(o / "rows" / f"{task['key']}.json.gz", "wt", encoding="utf-8") as fh:
            json.dump({k: v for k, v in res.items() if k != "state"}, fh, default=float)
    except Exception as exc:  # noqa: BLE001 -- an aborted request is an outcome
        m = dict(outcome="abort", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    rec = {k: v for k, v in task.items() if k not in ("envelope",)}
    rec.update(noise_seed=seed, metrics=m, **extra)
    (o / "runs" / f"{task['key']}.json").write_text(json.dumps(rec, default=float), encoding="utf-8")
    return rec


# -----------------------------------------------------------------------------
#  Scheduling: settles first, each request as soon as its settle is done
# -----------------------------------------------------------------------------

def run_jobs(out: Path, settles: Sequence[Tuple[str, float]], tasks: Sequence[Dict[str, Any]], jobs: int,
             ops_path: str, zones: Dict[int, int], window: str = WINDOW) -> Dict[str, Any]:
    for sub in ("settle", "settled", "runs", "ts", "rows"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    counts: Dict[str, Dict[str, int]] = {"settle": {}, "requests": {}}
    status: Dict[str, str] = {}
    for v, c in settles:
        f = out / "settle" / f"{settle_key(v, c)}.json"
        if f.exists():
            status[settle_key(v, c)] = json.loads(f.read_text("utf-8")).get("status")
    todo_settle = [(v, c) for v, c in settles if settle_key(v, c) not in status]
    todo = [t for t in tasks if not (out / "runs" / f"{t['key']}.json").exists()]
    # longest first among the ready requests
    todo.sort(key=lambda t: -t["horizon_s"])
    print(f"[jobs] {len(todo_settle)} settles, {len(todo)} requests, {jobs} workers", flush=True)
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        live: Dict[Any, Tuple[str, Any]] = {}
        for v, c in todo_settle:
            live[ex.submit(_settle_gv, v, c, window, ops_path, zones, str(out))] = ("settle", (v, c))
        pending = list(todo)

        def _submit_ready():
            for t in list(pending):
                k = settle_key(t["variant"], t["c"])
                if status.get(k) == "settled":
                    live[ex.submit(_request_gv, t, str(out))] = ("request", t)
                    pending.remove(t)
                elif k in status:            # settle failed: the request cannot run
                    pending.remove(t)
                    counts["requests"]["no_settle"] = counts["requests"].get("no_settle", 0) + 1

        _submit_ready()
        n_done = 0
        while live:
            done, _ = wait(list(live), return_when=FIRST_COMPLETED)
            for fu in done:
                kind, what = live.pop(fu)
                r = fu.result()
                if kind == "settle":
                    status[r["key"]] = r["status"]
                    k = r.get("outcome", r["status"])
                    counts["settle"][k] = counts["settle"].get(k, 0) + 1
                    print(f"  [settle] {r['key']}: {r['status']} {r.get('outcome', '')} kappa "
                          f"{r.get('kappa', float('nan')):.4f} g_v {r.get('weights', {}).get('g_v', float('nan')):g} "
                          f"{r['wall_s']:.0f} s {r.get('error', '')}", flush=True)
                    _submit_ready()
                else:
                    n_done += 1
                    o = r["metrics"]["outcome"]
                    counts["requests"][o] = counts["requests"].get(o, 0) + 1
                    m = r["metrics"]
                    print(f"  [request {n_done}/{len(todo)}] {r['key']}: {o} e_q_end "
                          f"{m.get('e_q_end', float('nan')):.2f} Mvar class {m.get('shortfall_class')} "
                          f"{m.get('wall_s', float('nan')):.0f} s  (t+{time.perf_counter() - t_start:.0f} s)",
                          flush=True)
    return counts


# -----------------------------------------------------------------------------
#  R0: reproduction of run 0012 at c = 1
# -----------------------------------------------------------------------------

def r0_check(out: Path, ref_run: Path, variants: Sequence[str], anchor_keys: Sequence[Tuple[str, str]]
             ) -> Dict[str, Any]:
    """Settles of ``variants`` at c = 1 and requests against run 0012.
    ``anchor_keys``: (key here, key in 0012) of the requests; a request whose
    horizon exceeds 60 min is compared through its first 60 min (``m60``)."""
    rows, ok = [], True
    for v in variants:
        a = json.loads((out / "settle" / f"{settle_key(v, 1.0)}.json").read_text("utf-8"))
        b = json.loads((ref_run / "settle" / f"{v}.json").read_text("utf-8"))
        if a.get("status") != "settled":
            rows.append(dict(item=f"settle {v}", ok=False, why=a.get("status")))
            ok = False
            continue
        dk = abs(float(a["kappa"]) - float(b["kappa"]))
        dq = float(np.max(np.abs(np.asarray(a["q_settled"]) - np.asarray(b["q_settled"]))))
        dfv = abs(float(a["settle_metrics"]["f_v"]) - float(b["settle_metrics"]["f_v"]))
        good = dk <= R0_KAPPA_TOL and dq <= R0_Q_TOL_MVAR and dfv <= R0_FV_TOL_PU
        ok &= good
        rows.append(dict(item=f"settle {v}", ok=good, kappa=a["kappa"], kappa_0012=b["kappa"], d_kappa=dk,
                         d_q_settled_mvar=dq, f_v=a["settle_metrics"]["f_v"],
                         f_v_0012=b["settle_metrics"]["f_v"], d_f_v_pu=dfv))
    for here, there in anchor_keys:
        fa = out / "runs" / f"{here}.json"
        if not fa.exists():
            rows.append(dict(item=f"request {here}", ok=None, why="not run"))
            continue
        a = json.loads(fa.read_text("utf-8"))
        b = json.loads((ref_run / "runs" / f"{there}.json").read_text("utf-8"))
        ma = a.get("m60") or a["metrics"]
        mb = b["metrics"]
        if "e_q_end" not in ma:
            rows.append(dict(item=f"request {here}", ok=False, why=a["metrics"].get("error")))
            ok = False
            continue
        de = abs(float(ma["e_q_end"]) - float(mb["e_q_end"]))
        same = ma.get("shortfall_class") == mb.get("shortfall_class") and ma.get("outcome") == mb.get("outcome")
        good = de <= R0_EQ_TOL_MVAR and same
        ok &= good
        rows.append(dict(item=f"request {here}", ok=good, e_q_60=ma["e_q_end"], e_q_0012=mb["e_q_end"],
                         d_e_q=de, outcome=ma.get("outcome"), outcome_0012=mb.get("outcome"),
                         cls=ma.get("shortfall_class"), cls_0012=mb.get("shortfall_class"),
                         tap_ops=ma.get("tap_ops"), tap_ops_0012=mb.get("tap_ops")))
    return dict(passed=bool(ok), rows=rows,
                tolerances=dict(kappa=R0_KAPPA_TOL, q_settled_mvar=R0_Q_TOL_MVAR, f_v_pu=R0_FV_TOL_PU,
                                e_q_mvar=R0_EQ_TOL_MVAR))


def key_0012(t: Dict[str, Any]) -> str:
    return f"{t['variant']}__{t['taps']}__{t['direction']}__{t['fraction']:.2f}"


def print_r0(r0: Dict[str, Any]) -> str:
    lines = [f"R0 {'PASSED' if r0['passed'] else 'FAILED'}"]
    for r in r0["rows"]:
        lines.append("  " + json.dumps(r, default=float))
    s = "\n".join(lines)
    print(s, flush=True)
    return s


# -----------------------------------------------------------------------------
#  Table
# -----------------------------------------------------------------------------

def write_table(out: Path) -> Path:
    settle = {}
    for f in (out / "settle").glob("*.json"):
        d = json.loads(f.read_text("utf-8"))
        settle[d["key"]] = d
    rows = []
    for f in sorted((out / "runs").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        m = d["metrics"]
        s = settle.get(settle_key(d["variant"], d["c"]), {})
        fv0 = (s.get("settle_metrics") or {}).get("f_v")
        rows.append(dict(
            key=d["key"], role=d.get("role"), variant=d["variant"], c=d["c"], g_v=m.get("g_v"),
            kappa=s.get("kappa"), taps=d["taps"], direction=d["direction"], kind=d["kind"],
            transformer=d["transformer"], sign=d["sign"], fraction=d["fraction"], horizon_s=d["horizon_s"],
            layer_a=d["layer_a"], requested=(sum(d["dq"]) if d["kind"] == "E1" else d["dq"][d["j"]]),
            outcome=m.get("outcome"), realised_fraction=m.get("realised_fraction"),
            of_capability=m.get("of_capability"), e_q_end=m.get("e_q_end"),
            e_q_60=m.get("e_q_60min"), e_q_120=m.get("e_q_120min"), e_q_240=m.get("e_q_240min"),
            off_axis_mvar=m.get("off_axis_mvar"), shortfall_class=m.get("shortfall_class"),
            active=";".join(m.get("active") or []), n_active=len(m.get("active") or []),
            v_margin_min=m.get("v_margin_min"), line_loading_max=m.get("line_loading_max"),
            winding_loading_max=m.get("winding_loading_max"), tap_ops=m.get("tap_ops"),
            slack_max=m.get("slack_max"), f_v=m.get("f_v"), f_v_settle=fv0,
            df_v=(None if fv0 is None or m.get("f_v") is None else m["f_v"] - fv0),
            settled=m.get("settled"), wall_s=m.get("wall_s"),
            m60_outcome=(d.get("m60") or {}).get("outcome"), m60_e_q=(d.get("m60") or {}).get("e_q_end"),
            m60_class=(d.get("m60") or {}).get("shortfall_class")))
    f = out / "k3_gv.csv"
    if rows:
        with open(f, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {f} ({len(rows)} rows)")
    return f


# -----------------------------------------------------------------------------
#  Stages
# -----------------------------------------------------------------------------

def stage_pilot(out: Path, cap_run: Path, ref_run: Path, ops_path: str, zones: Dict[int, int],
                jobs: int) -> Dict[str, Any]:
    r0_tasks = pilot_tasks(cap_run, "r0")
    c1 = run_jobs(out, [(v, 1.0) for v in R0_VARIANTS], r0_tasks, jobs, ops_path, zones)
    r0 = r0_check(out, ref_run, R0_VARIANTS, [(t["key"], key_0012(t)) for t in r0_tasks])
    (out / "r0.json").write_text(json.dumps(r0, indent=1, default=float), encoding="utf-8")
    (out / "r0.out").write_text(print_r0(r0) + "\n", encoding="utf-8")
    if not r0["passed"]:
        raise SystemExit("R0 failed: nothing else is run (handover section 5)")
    p_tasks = pilot_tasks(cap_run, "pilot")
    settles = sorted({(t["variant"], t["c"]) for t in p_tasks})
    c2 = run_jobs(out, settles, p_tasks, jobs, ops_path, zones)
    # reproduction through the first 60 min of the c = 1 pilot cases (reported with R0)
    r0b = r0_check(out, ref_run, (), [(t["key"], key_0012(t)) for t in p_tasks if t["c"] == 1.0])
    (out / "r0_pilot60.json").write_text(json.dumps(r0b, indent=1, default=float), encoding="utf-8")
    (out / "r0_pilot60.out").write_text(print_r0(r0b) + "\n", encoding="utf-8")
    return dict(r0=c1, pilot=c2, r0_passed=r0["passed"], r0_pilot60_passed=r0b["passed"])


def stage_grid(out: Path, cap_run: Path, ops_path: str, zones: Dict[int, int], jobs: int) -> Dict[str, Any]:
    tasks = grid_tasks(cap_run)
    settles = sorted({(t["variant"], t["c"]) for t in tasks})
    return run_jobs(out, settles, tasks, jobs, ops_path, zones)


def _resolve_op(cap_run: Path, root: Path, window: str) -> str:
    """The OP pickle of ``window`` by its run-folder name below this checkout's
    results/ (ops.json holds an absolute path of another checkout)."""
    p = Path(json.loads((cap_run / "ops.json").read_text("utf-8"))[window]["path"])
    run_name, fname = p.parent.name, p.name
    local = root / "results" / "ch_12_case3_sts_support" / run_name / fname
    if not local.exists():
        raise FileNotFoundError(f"{local} (copy {run_name}\\{fname} from Z: first)")
    return str(local)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=("pilot", "grid"))
    ap.add_argument("--cap-run", type=Path, default=CAP_RUN)
    ap.add_argument("--ref-run", type=Path, default=REF_RUN)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--dev-out", type=Path, default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--table", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.table is not None:
        write_table(a.table)
        return
    if a.stage is None:
        ap.error("--stage is required")
    root = Path(__file__).resolve().parents[2]
    cap_run = a.cap_run if a.cap_run.is_absolute() else root / a.cap_run
    ref_run = a.ref_run if a.ref_run.is_absolute() else root / a.ref_run
    ops_path = _resolve_op(cap_run, root, WINDOW)
    zones = {int(k): int(v) for k, v in json.loads((cap_run / "zones.json").read_text("utf-8")).items()}

    def _go(out: Path):
        if a.stage == "pilot":
            counts = stage_pilot(out, cap_run, ref_run, ops_path, zones, a.jobs)
        else:
            counts = stage_grid(out, cap_run, ops_path, zones, a.jobs)
        write_table(out)
        return counts

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        print("done:", _go(a.dev_out))
        return
    from experiments.ch_11_case2_multisystem import variants as _v
    from experiments.thesis_runs import start_thesis_run
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    snap = kr._load(ops_path)
    if a.stage == "pilot":
        design = dict(cases=[list(x) for x in PILOT_CASES], c=list(PILOT_C), horizon_s=PILOT_HORIZON_S,
                      taps="enabled", anchors=[list(x) for x in ANCHORS], anchor_horizon_s=ANCHOR_HORIZON_S,
                      r0_variants=list(R0_VARIANTS),
                      r0_tolerances=dict(kappa=R0_KAPPA_TOL, q_settled_mvar=R0_Q_TOL_MVAR,
                                         f_v_pu=R0_FV_TOL_PU, e_q_mvar=R0_EQ_TOL_MVAR))
    else:
        design = dict(variants=list(GRID_VARIANTS), fractions=list(GRID_FRACTIONS), c=list(GRID_C),
                      taps=list(GRID_TAPS), horizon_s=GRID_HORIZON_S,
                      requests="every E1 +/- and E2 j +/- of Layer A")
    with start_thesis_run(
            __file__, target=TARGET, feeds=FEEDS, config=snap["config"], paramset=_v.PARAMSET,
            parameters={
                "stage": a.stage, "sts": snap["sts_id"], "window": WINDOW,
                "layer": "B ablation: OFO+ realisation of Layer A with the STS voltage weight scaled",
                "layer_a_run": str(a.cap_run), "reference_run": str(a.ref_run), "op": ops_path,
                "weight_switch": "g_v = c * g_v0 (dataclasses.replace of the rebuilt controller's config) "
                                 "after build_sts_controller, before cap_loop_gain",
                "loop_gain_cap": f"sts_variants.cap_loop_gain at lambda_cap {sv.lambda_cap():.4g} "
                                 "(kappa >= 1 on all STS g_w)",
                "settle": f"{SETTLE_S:g} s zero request per (variant, c) with its own weight",
                "design": design, "short_tol_mvar": TOL_SHORT_MVAR,
                "noise": f"Layer B seeds: cfg seed + 1000 seed_k ({WINDOW}), identical in all arms",
                "jobs": a.jobs, "host": socket.gethostname(),
                "handover": r"Z:\Python_Projekte\HANDOVER_k3_gv_2026-11-26.md"},
            time_series=f"1 captured anchor {WINDOW} (run 0004), profiles held (fixed boundary)",
            note=a.note, tag=a.tag, resume=a.run_dir) as run:
        counts = _go(run.root)
        run.describe_output("settle/", "<variant>__gv<c>.json: rebuild, weight, loop-gain cap, 30-min zero request")
        run.describe_output("settled/", "<variant>__gv<c>.pkl: settled snapshot, start of every request")
        run.describe_output("runs/", "<variant>__gv<c>__<taps>__<direction>__<fraction>.json: request, metrics")
        run.describe_output("ts/", "<key>.csv: per STS step t, interface Q, e_q, RMS(V_mon - V_set), taps, "
                                   "active limits")
        run.describe_output("rows/", "<key>.json.gz: the full run_request result rows")
        run.describe_output("k3_gv.csv", "one row per request")
        if a.stage == "pilot":
            run.describe_output("r0.json", "R0 reproduction of run 0012 (settles, anchors)")
            run.describe_output("r0_pilot60.json", "reproduction of 0012 through the first 60 min of the "
                                                   "c = 1 pilot cases")
        print("done:", counts)


if __name__ == "__main__":
    main()
