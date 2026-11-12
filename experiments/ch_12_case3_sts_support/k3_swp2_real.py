"""K3-SWP2 Layer B: what the OFO+ STS controller realises of the network
capability that Layer A (``k3_swp2``) found, per variant at W6.

Design: docs/architecture/2026-11-12_ch11_k3_swp2_redesign.md, section 3.2.
Defaults are the recommendations of section 7 (not yet confirmed by the
author): the E1 request vector is the Layer A optimal split (D-f), the
transformer factor in Layer B removes transformer 1 at constant total rating
(D-d, variant T23_S), taps enabled with a taps-held repeat for ref and T23_S.

Per variant: the SWP2 edit (``swp2_variants.apply``), the controller rebuilt as
in runner step 7 with the loop-gain cap of K3-SWP (``sts_variants``), a 30-min
zero request (settle), then requests at FRACTIONS of the Layer A extremes:
  E1 +/-   f x the Layer A optimal change vector (split between transformers)
  E2 j+/-  f x the Layer A single-transformer extreme, the others held
Horizon HORIZON_S (60 min instead of K3's 30 min: the cap slows the capped
variants).  Each request is classified by ``metrics_sts``.  A request at
f <= 1 is physically feasible (Layer A reaches f = 1 along the same vector),
so every shortfall there is the controller's; its class names what is active
at the end: ``saturation`` (an IBG at its envelope, a monitored bus at the
band, or a line or winding at 100 % -- the controller ran into a limit with
the request still reachable by another allocation) or ``objective`` (nothing
active: the tracking/voltage trade-off of the weights).  At f = 1.1 the
request exceeds the network capability.  ``of_capability`` = realised
fraction x f, the share of the Layer A extreme the controller achieves
(development check 2026-11-12 23:05, ref W6, f = 0.9: 0.84-0.87 for E1).

  python -m experiments.ch_12_case3_sts_support.k3_swp2_real --cap-run <Layer A run> --jobs 20 --tag T
  python -m experiments.ch_12_case3_sts_support.k3_swp2_real --table <run dir>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import socket
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

TARGET = "ch:case_sts:sweep"
FEEDS = ["fig:case_sts:map", "tab:case_sts:sweep"]
WINDOW = "W6"
VARIANTS = ("ref", "Q0.5", "Q2", "Z0.5", "Z2", "split_bal", "split_conc", "T23_S", "dist_near", "dist_far")
TAPS_HELD = ("ref", "T23_S")
FRACTIONS = (0.5, 0.9, 1.1)
SETTLE_S = 1800.0
HORIZON_S = 3600.0
BIND_Q_MVAR = 0.1
BIND_V_PU = 5e-4
BIND_LOAD_PCT = 99.5
TOL_SHORT_MVAR = 1.0

_CACHE: Dict[str, Any] = {}


def _load(path: str):
    from experiments.ch_12_case3_sts_support.sts_boundary import load_op
    if path not in _CACHE:
        _CACHE[path] = load_op(Path(path))
    return _CACHE[path]


def _seed(snap, window: str) -> int:
    from experiments.ch_12_case3_sts_support.k3_cap import _seed_k
    return int(snap["config"].measurement_noise.seed) + 1000 * int(_seed_k(window))


def prepare(snapshot: Dict[str, Any], var: Dict[str, Any], *, noise_seed: int) -> Dict[str, Any]:
    """``sts_variants.prepare`` for an already edited SWP2 variant snapshot."""
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    cfg = snapshot["config"]
    net_full, hv = var["net"], var["hv"]
    net_iso = sb.isolate(dict(snapshot, net=net_full, hv=hv))
    sb.make_plant(net_iso, cfg).advance()
    ctrl = sv.build_sts_controller(net_iso, net_full, hv, cfg, snapshot["controller"], noise_seed=noise_seed)
    gain = sv.cap_loop_gain(ctrl, sv.lambda_cap())
    ref_t = [int(t) for t in snapshot["hv"].coupling_trafo_indices]
    return dict(sts_id=snapshot["sts_id"], step=int(snapshot["step"]), time_s=float(snapshot["time_s"]),
                config=cfg, hv=hv, net=net_iso, controller=ctrl, isolated=True, variant=var["variant"],
                loop_gain=gain, coupler_positions=tuple(ref_t.index(int(t)) for t in hv.coupling_trafo_indices),
                q_set_coupled_mvar=snapshot.get("q_set_coupled_mvar"))


def _settle_one(variant: str, window: str, ops_path: str, zones: Dict[int, int], out: str) -> Dict[str, Any]:
    import warnings
    warnings.filterwarnings("ignore")
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    t0 = time.perf_counter()
    snap = _load(ops_path)
    seed = _seed(snap, window)
    rec = dict(variant=variant, window=window, noise_seed=seed)
    try:
        var = prepare(snap, v2.apply(snap, variant, zones), noise_seed=seed)
        rec.update(var["loop_gain"], positions=list(var["coupler_positions"]))
        settled, res = sv.settle(var, noise_seed=seed, horizon_s=SETTLE_S)
        m = request_metrics(res)
        rec.update(settle_metrics=m, q_base_initial=res["q_base"])
        if settled is None:
            rec.update(status="settle_pf_fail", error=res["pf_fail"])
        else:
            p = Path(out) / "settled" / f"{variant}.pkl"
            sb.save_op(settled, p)
            rec.update(status="settled", outcome=m["outcome"], settled_path=str(p),
                       q_settled=res["rows"][-1]["q_iface"])
    except Exception as exc:  # noqa: BLE001 -- a failed variant is an outcome
        rec.update(status="prepare_failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    rec["wall_s"] = time.perf_counter() - t0
    (Path(out) / "settle" / f"{variant}.json").write_text(json.dumps(rec, default=float), encoding="utf-8")
    return rec


def request_tasks(cap_run: Path, variants: Sequence[str], window: str = WINDOW) -> List[Dict[str, Any]]:
    """Requests from the Layer A table of each variant at ``window``."""
    tasks = []
    for v in variants:
        f = cap_run / "cap" / f"{v}__{window}.json"
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            continue
        n = len(d["positions"])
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
            for taps in (("enabled", "held") if v in TAPS_HELD else ("enabled",)):
                for frac in FRACTIONS:
                    tasks.append(dict(variant=v, window=window, direction=name, kind=r["kind"], j=r["j"],
                                      transformer=r["transformer"], sign=r["sign"], fraction=frac,
                                      taps=taps, layer_a=r["value"], layer_a_vec=vec,
                                      dq=[frac * x for x in vec],
                                      envelope=d["envelope"], band=d["band"]))
    return tasks


def _key(t: Dict[str, Any]) -> str:
    return f"{t['variant']}__{t['taps']}__{t['direction']}__{t['fraction']:.2f}"


def _active(res: Dict[str, Any], envelope: Dict[str, Any], band: Sequence[float]) -> List[str]:
    """Limits active at the end of a request (the plant's last state)."""
    r = res["rows"][-1]
    out = []
    lo, hi = band
    der = res.get("der_indices") or list(envelope)
    for s, q in zip(der, r["der_q"]):
        qmin, qmax = envelope[str(s)] if str(s) in envelope else envelope[s]
        if qmax - qmin > 1e-6 and (q >= qmax - BIND_Q_MVAR or q <= qmin + BIND_Q_MVAR):
            out.append(f"ibg{s}:{'max' if q >= qmax - BIND_Q_MVAR else 'min'}")
    for k, v in enumerate(r["vm_mon"]):
        if v >= hi - BIND_V_PU or v <= lo + BIND_V_PU:
            out.append(f"vmon{k}")
    for k, x in enumerate(r["line_loading"]):
        if x >= BIND_LOAD_PCT:
            out.append(f"line{k}")
    for k, x in enumerate(r["trafo3w_loading"]):
        if x >= BIND_LOAD_PCT:
            out.append(f"winding{k}")
    return out


def _request_one(task: Dict[str, Any], out: str) -> Dict[str, Any]:
    import warnings
    warnings.filterwarnings("ignore")
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    snap = _load(str(Path(out) / "settled" / f"{task['variant']}.pkl"))
    seed = _seed(snap, task.get("window", WINDOW))
    try:
        res = sb.run_request(snap, np.asarray(task["dq"], float), horizon_s=HORIZON_S, noise_seed=seed,
                             freeze_taps=task["taps"] == "held")
        res["der_indices"] = [int(s) for s in snap["controller"].config.der_indices]
        m = request_metrics(res)
        req, dl = np.asarray(m["dq_req"]), np.asarray(m["dq_del"])
        if task["kind"] == "E1":
            realised = float(dl.sum() / req.sum()) if abs(req.sum()) > 1e-9 else None
            off = 0.0
        else:
            j = task["j"]
            realised = float(dl[j] / req[j]) if abs(req[j]) > 1e-9 else None
            off = float(max((abs(x) for k, x in enumerate(dl) if k != j), default=0.0))
        act = _active(res, task["envelope"], task["band"])
        short = m["e_q_end"] > TOL_SHORT_MVAR
        cls = (None if not short or not m["settled"] else ("saturation" if act else "objective"))
        m.update(realised_fraction=realised, off_axis_mvar=off, active=act, shortfall_class=cls,
                 of_capability=(None if realised is None else realised * float(task["fraction"])),
                 feasible=bool(float(task["fraction"]) <= 1.0),
                 q_end=res["rows"][-1]["q_iface"], der_q_end=res["rows"][-1]["der_q"])
    except Exception as exc:  # noqa: BLE001 -- an aborted request is an outcome
        m = dict(outcome="abort", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    rec = {k: v for k, v in task.items() if k not in ("envelope",)}
    rec.update(noise_seed=seed, metrics=m)
    (Path(out) / "runs" / f"{_key(task)}.json").write_text(json.dumps(rec, default=float), encoding="utf-8")
    return rec


def simulate(out: Path, cap_run: Path, ops_path: str, variants: Sequence[str], jobs: int,
             window: str = WINDOW) -> Dict[str, Any]:
    zones = {int(k): int(v) for k, v in json.loads((cap_run / "zones.json").read_text("utf-8")).items()}
    for sub in ("settle", "settled", "runs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    counts: Dict[str, Any] = {"settle": {}, "requests": {}}
    todo = [v for v in variants if not (out / "settle" / f"{v}.json").exists()]
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(todo) or 1))) as ex:
        futs = [ex.submit(_settle_one, v, window, ops_path, zones, str(out)) for v in todo]
        for fu in as_completed(futs):
            r = fu.result()
            k = r.get("outcome", r["status"])
            counts["settle"][k] = counts["settle"].get(k, 0) + 1
            print(f"  [settle] {r['variant']}: {r['status']} {r.get('outcome', '')} kappa "
                  f"{r.get('kappa', float('nan')):.2f} {r['wall_s']:.0f} s {r.get('error', '')}", flush=True)
    settled = [v for v in variants
               if json.loads((out / "settle" / f"{v}.json").read_text("utf-8")).get("status") == "settled"]
    tasks = [t for t in request_tasks(cap_run, settled, window) if not (out / "runs" / f"{_key(t)}.json").exists()]
    print(f"[requests] {len(tasks)} to run, {jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(_request_one, t, str(out)) for t in tasks]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            o = r["metrics"]["outcome"]
            counts["requests"][o] = counts["requests"].get(o, 0) + 1
            if i % 20 == 0 or i == len(futs):
                print(f"  [requests] {i}/{len(futs)} {counts['requests']}", flush=True)
    return counts


def write_table(out: Path) -> Path:
    rows = []
    for f in sorted((out / "runs").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        m = d["metrics"]
        rows.append(dict(variant=d["variant"], window=d.get("window", WINDOW), taps=d["taps"],
                         direction=d["direction"], kind=d["kind"],
                         transformer=d["transformer"], sign=d["sign"], fraction=d["fraction"],
                         layer_a=d["layer_a"], requested=(sum(d["dq"]) if d["kind"] == "E1" else d["dq"][d["j"]]),
                         outcome=m.get("outcome"), realised_fraction=m.get("realised_fraction"),
                         of_capability=m.get("of_capability"),
                         e_q_end=m.get("e_q_end"), off_axis_mvar=m.get("off_axis_mvar"),
                         shortfall_class=m.get("shortfall_class"), active=";".join(m.get("active") or []),
                         v_margin_min=m.get("v_margin_min"), line_loading_max=m.get("line_loading_max"),
                         winding_loading_max=m.get("winding_loading_max"), tap_ops=m.get("tap_ops"),
                         f_v=m.get("f_v"), settled=m.get("settled"), wall_s=m.get("wall_s")))
    f = out / "swp2_real.csv"
    if rows:
        with open(f, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {f} ({len(rows)} rows)")
    return f


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cap-run", type=Path, help="Layer A run (k3_swp2) with cap/ and zones.json")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--window", default=WINDOW, help="W6 (default) or W2")
    ap.add_argument("--variants", default="", help="subset (development only)")
    ap.add_argument("--fractions", default="", help="subset, e.g. 0.9 (development only)")
    ap.add_argument("--dev-out", type=Path, default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--table", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.table is not None:
        write_table(a.table)
        return
    if a.cap_run is None:
        ap.error("--cap-run is required")
    global FRACTIONS
    if a.fractions:
        if a.dev_out is None:
            ap.error("--fractions only with --dev-out")
        FRACTIONS = tuple(float(x) for x in a.fractions.split(","))
    variants = [v.strip() for v in a.variants.split(",") if v.strip()] or list(VARIANTS)
    if a.dev_out is None and a.variants:
        ap.error("--variants only with --dev-out")
    ops = json.loads((a.cap_run / "ops.json").read_text("utf-8"))
    ops_path = ops[a.window]["path"]

    def _go(out: Path):
        counts = simulate(out, a.cap_run, ops_path, variants, a.jobs, a.window)
        write_table(out)
        return counts

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        print("done:", _go(a.dev_out))
        return
    from experiments.ch_11_case2_multisystem import variants as _v
    from experiments.thesis_runs import start_thesis_run
    from experiments.ch_12_case3_sts_support import sts_variants as sv
    snap = _load(ops_path)
    with start_thesis_run(
            __file__, target=TARGET, feeds=FEEDS, config=snap["config"], paramset=_v.PARAMSET,
            parameters={
                "sts": snap["sts_id"], "window": a.window, "layer": "B: OFO+ realisation of Layer A",
                "layer_a_run": str(a.cap_run), "variants": list(variants), "taps_held": list(TAPS_HELD),
                "fractions": list(FRACTIONS), "settle_s": SETTLE_S, "horizon_s": HORIZON_S,
                "requests": "E1 +/- f x Layer A optimal change vector; E2 j+/- f x Layer A single "
                            "extreme, others held",
                "route": "SWP2 edit, isolated at the W6 boundary, controller rebuilt as runner step 7, "
                         f"loop-gain cap {sv.lambda_cap():.4g}, 30-min zero request",
                "classification": f"shortfall > {TOL_SHORT_MVAR} Mvar and settled: saturation if an IBG is "
                                  "at its envelope, a monitored bus at the band or a line/winding at "
                                  f"{BIND_LOAD_PCT} %, else objective; requests at f <= 1 are feasible "
                                  "(Layer A), so their shortfalls are the controller's",
                "noise": f"minimum, cfg seed + 1000 seed_k ({a.window})", "jobs": a.jobs,
                "host": socket.gethostname()},
            time_series=f"1 captured anchor {a.window} (run 0004), profiles held (fixed boundary)",
            note=a.note, tag=a.tag, resume=a.run_dir) as run:
        counts = _go(run.root)
        run.describe_output("settle/", "<variant>.json: rebuild, loop-gain cap, 30-min zero request")
        run.describe_output("settled/", "<variant>.pkl: settled snapshot, start of every request")
        run.describe_output("runs/", "<variant>__<taps>__<direction>__<fraction>.json: request and metrics")
        run.describe_output("swp2_real.csv", "one row per request")
        print("done:", counts)


if __name__ == "__main__":
    main()
