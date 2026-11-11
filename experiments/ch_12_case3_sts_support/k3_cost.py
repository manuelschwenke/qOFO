#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_12_case3_sts_support/k3_cost.py
==============================================

K3-COST: internal voltage cost of interface support at a fixed boundary
(thesis ``ch:case_sts:cost``, eq:case_sts:incremental_cost; plan
``docs/architecture/2026-11-09_ch11_case_sts_experiment_plan.md`` § 0 Tier 1c
and § 3.2).  Sibling of :mod:`k3_cap`: same captured OPs (``k3_ops.py`` ->
``ops.json``), same request harness (:func:`sts_boundary.run_request`), same
amplitude grid and noise seeds, so the requests at shift 0 with taps enabled
are the K3-CAP requests of the same (OP, direction, amplitude).

Design (author 2026-11-11):

* OPs ``WINDOWS`` = W6 (exporting, -221 MW, all 10 IBG active) and W5
  (importing, +176 MW, only the three STATCOM units active);
* directions ``DIRECTIONS`` = common+, common-, pair12 (import at interface 1,
  export at interface 2; :func:`k3_cap.directions`);
* amplitudes: 0 and ``k3_cap.FRACTIONS`` (1/4 ... 3/2) of the edge declared at
  the anchor (CAIR at shift 0; :func:`k3_cap.amplitudes`, absolute grid below
  ``k3_cap.MIN_EDGE_MVAR``).  The same absolute amplitudes are used under every
  boundary shift, so the curves of one direction share their eta;
* boundary: common shift {-0.02, 0, +0.02} pu of the three 345 kV source
  magnitudes (angles kept), each with the coupler taps enabled and frozen;
  plus the unequal patterns ``UNEQUAL_SHIFTS_PU`` with taps enabled only.
  Entry j of a shift vector belongs to interface j (the sources are created in
  the order of ``hv.coupling_trafo_indices``);
* the zero request once per (OP, shift, tap policy): the reference of
  Delta f_V (eq:case_sts:incremental_cost).

That is 2 OPs x (3 common shifts x 2 tap policies + 2 unequal patterns) x
(1 zero + 3 directions x 6 amplitudes) = 2 x 8 x 19 = 304 requests (the plan's
252 + 84 count the zero request once per direction).  The 38 at shift 0 with
taps enabled repeat K3-CAP requests; they are rerun here so the campaign is
self-contained (one host, one code state), and ``--check-cap`` compares them
with a K3-CAP run.  No weight diagnostic (Tier 1c).

Each request is an independent test from the captured state, held for
``k3_cap.HORIZON_S``; one noise realisation per OP, shared by all its
requests (common random numbers across shifts and tap policies).  One JSON per
request under ``runs/``; resumable by the same call.

Run (``python -X utf8``):
    python -m experiments.ch_12_case3_sts_support.k3_cost --ops <0004>/ops.json --jobs 30
    python -m experiments.ch_12_case3_sts_support.k3_cost --ops ... --dev-out <dir> \
        --blocks c+0.00:enabled,u1:enabled --directions common+ --fractions 1.0
    python -m experiments.ch_12_case3_sts_support.k3_cost --ops ... --table <run folder>
    python -m experiments.ch_12_case3_sts_support.k3_cost --ops ... --table <run> --check-cap <K3-CAP run>

``--ops`` may come from another host: a pickle path in ``ops.json`` that does
not exist here is looked up next to ``ops.json``.

Author: Manuel Schwenke / Claude Code (2026-11-11)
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.ch_12_case3_sts_support import k3_cap as cap

TARGET = "ch:case_sts:cost"
FEEDS = ["fig:case_sts:capability", "fig:case_sts:cost", "eq:case_sts:incremental_cost"]

#: Author 2026-11-11: W6 exporting + W5 importing (W4 was the alternative).
WINDOWS = ("W6", "W5")
#: Author 2026-11-11: common +/- and the opposing pair 1+/2-.
DIRECTIONS = ("common+", "common-", "pair12")
#: Common shift of the three source magnitudes [pu].
COMMON_SHIFTS_PU = (-0.02, 0.0, 0.02)
#: Author 2026-11-11 (the handover's proposal), taps enabled only.
UNEQUAL_SHIFTS_PU = {"u1": (0.02, 0.0, -0.02), "u2": (-0.02, 0.02, 0.0)}
TAP_POLICIES = ("enabled", "frozen")


def shift_name(dv: float) -> str:
    return f"c{dv:+.2f}"


def blocks(n: int) -> List[Tuple[str, List[float], str]]:
    """(shift name, shift vector, tap policy) of the design, ``n`` interfaces."""
    out = [(shift_name(dv), [float(dv)] * n, taps)
           for dv in COMMON_SHIFTS_PU for taps in TAP_POLICIES]
    for name, vec in UNEQUAL_SHIFTS_PU.items():
        if len(vec) != n:
            raise ValueError(f"unequal shift {name} has {len(vec)} entries, the STS {n}")
        out.append((name, [float(v) for v in vec], "enabled"))
    return out


def resolve_paths(ops: Dict[str, Dict[str, Any]], ops_path: Path) -> Dict[str, Dict[str, Any]]:
    """Pickle paths valid on this host: a recorded path that does not exist
    here (OPs captured on another host) is replaced by the file of the same
    name next to ``ops.json``; the recorded one is kept as ``path_captured``."""
    out = {}
    for w, op in ops.items():
        op = dict(op)
        if "path" in op and not Path(op["path"]).exists():
            local = Path(ops_path).resolve().parent / PureWindowsPath(op["path"]).name
            if local.exists():
                op.setdefault("path_captured", op["path"])
                op["path"] = str(local)
        out[w] = op
    return out


def build_tasks(ops: Dict[str, Dict[str, Any]], *,
                windows: Sequence[str] = WINDOWS,
                directions: Sequence[str] = DIRECTIONS,
                only_blocks: Optional[Sequence[str]] = None,
                fractions: Optional[Sequence[float]] = None) -> List[Dict[str, Any]]:
    """The requests of the design (or the subset the filters keep).

    ``only_blocks``: ``"<shift>:<taps>"`` names, e.g. ``c+0.00:enabled``.
    ``fractions``: keep only these multiples of the declared edge (the zero
    request is always kept); for development checks.
    """
    tasks: List[Dict[str, Any]] = []
    for w in windows:
        op = ops[w]
        if "error" in op:
            raise RuntimeError(f"{w}: the OP capture failed ({op['error']})")
        n = len(op["q_iface"])
        dirs = cap.directions(n)
        k = cap._seed_k(w)
        for sname, svec, taps in blocks(n):
            if only_blocks is not None and f"{sname}:{taps}" not in only_blocks:
                continue
            common = dict(op=w, path=op["path"], seed_k=k, shift=sname, shift_pu=svec,
                          taps=taps)
            tasks.append(dict(common, direction="zero", r=[0.0] * n, eta=0.0, grid="zero",
                              fraction=0.0))
            for name in directions:
                r = dirs[name]
                edge = cap.declared_edge(r, op["cair_dmin"], op["cair_dmax"])
                grid, etas = cap.amplitudes(edge)
                for i, eta in enumerate(etas):
                    frac = cap.FRACTIONS[i] if grid == "declared" else float("nan")
                    if fractions is not None and not any(
                            np.isclose(frac, f) for f in fractions):
                        continue
                    tasks.append(dict(common, direction=name, r=r.tolist(), eta=float(eta),
                                      grid=grid, edge=edge, fraction=frac))
    return tasks


def _key(t: Dict[str, Any]) -> str:
    return f"{t['op']}__{t['shift']}__{t['taps']}__{t['direction']}__{t['eta']:08.3f}"


_SNAP_CACHE: Dict[str, Any] = {}


def _one(task: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.ch_12_case3_sts_support.metrics_sts import request_metrics
    snap = _SNAP_CACHE.get(task["path"])
    if snap is None:
        snap = _SNAP_CACHE[task["path"]] = sb.load_op(Path(task["path"]))
    seed = int(snap["config"].measurement_noise.seed) + 1000 * int(task["seed_k"])
    dq = float(task["eta"]) * np.asarray(task["r"], dtype=float)
    try:
        res = sb.run_request(snap, dq, horizon_s=cap.HORIZON_S, noise_seed=seed,
                             freeze_taps=task["taps"] == "frozen",
                             boundary_shift_pu=task["shift_pu"])
        m = request_metrics(res)
        traj = dict(t=[r["time_s"] - res["rows"][0]["time_s"] for r in res["rows"]],
                    q=[r["q_iface"] for r in res["rows"]],
                    taps=[r["taps"] for r in res["rows"]],
                    vmin=[min(r["vm_mon"]) for r in res["rows"]],
                    vmax=[max(r["vm_mon"]) for r in res["rows"]],
                    p_loss=[r["p_loss_mw"] for r in res["rows"]],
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
    keys = [_key(t) for t in tasks]
    if len(set(keys)) != len(keys):
        raise RuntimeError("k3_cost: two tasks share a key")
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


# -----------------------------------------------------------------------------
#  Tables
# -----------------------------------------------------------------------------

def cost_table(out: Path) -> List[Dict[str, Any]]:
    """One row per request: absolute cost, its increment against the zero
    request of the same (OP, shift, tap policy), voltage margin, taps, losses
    and the outcome class (inadmissible and not settled points stay in the
    table, marked; the figure distinguishes them)."""
    done = cap._load_done(out)
    zero = {(d["op"], d["shift"], d["taps"]): d for d in done if d["direction"] == "zero"}
    rows = []
    for d in sorted(done, key=lambda d: (d["op"], d["shift"], d["taps"], d["direction"], d["eta"])):
        m = d["metrics"]
        z = zero.get((d["op"], d["shift"], d["taps"]))
        zm = z["metrics"] if z else {}
        ok = "f_v" in m and "f_v" in zm
        dq_del = m.get("dq_del") or [np.nan] * len(d["r"])
        rows.append(dict(
            op=d["op"], shift=d["shift"], shift_pu=" ".join(f"{v:+.2f}" for v in d["shift_pu"]),
            taps=d["taps"], direction=d["direction"], grid=d["grid"],
            fraction=d.get("fraction", np.nan), eta=d["eta"],
            outcome=m["outcome"], admissible=m.get("admissible"), settled=m.get("settled"),
            f_v=m.get("f_v", np.nan),
            df_v=(m["f_v"] - zm["f_v"]) if ok else np.nan,
            v_margin_min=m.get("v_margin_min", np.nan),
            dv_margin_min=(m["v_margin_min"] - zm["v_margin_min"]) if ok else np.nan,
            tap_ops=m.get("tap_ops", -1),
            p_loss_mw=m.get("p_loss_mw_terminal", np.nan),
            dp_loss_mw=(m["p_loss_mw_terminal"] - zm["p_loss_mw_terminal"]) if ok else np.nan,
            e_q_end=m.get("e_q_end", np.nan),
            achieved=cap.request_edge(d)["achieved"] if "dq_del" in m else np.nan,
            **{f"dq_del_{j}": float(v) for j, v in enumerate(dq_del)},
            slack_max=m.get("slack_max", np.nan),
            winding_loading_max=m.get("winding_loading_max", np.nan),
            noise_seed=d["noise_seed"], error=m.get("error", "")))
    return rows


def check_against_cap(out: Path, cap_run: Path) -> List[Dict[str, Any]]:
    """The shift-0 / taps-enabled requests of this run against the K3-CAP
    requests of the same (OP, direction, amplitude): same code path, seed and
    captured state, so the values should agree to solver precision."""
    mine = {(d["op"], d["direction"], round(d["eta"], 3)): d for d in cap._load_done(out)
            if d["shift"] == shift_name(0.0) and d["taps"] == "enabled"}
    theirs = {(d["op"], d["direction"], round(d["eta"], 3)): d for d in cap._load_done(cap_run)}
    rows = []
    for k, d in sorted(mine.items()):
        c = theirs.get(k)
        if c is None:
            rows.append(dict(op=k[0], direction=k[1], eta=k[2], in_cap=False))
            continue
        a, b = d["metrics"], c["metrics"]
        num = "f_v" in a and "f_v" in b
        rows.append(dict(
            op=k[0], direction=k[1], eta=k[2], in_cap=True,
            same_seed=d["noise_seed"] == c["noise_seed"],
            outcome=a["outcome"], outcome_cap=b["outcome"],
            d_f_v=abs(a["f_v"] - b["f_v"]) if num else np.nan,
            d_dq_del=float(np.max(np.abs(np.subtract(a["dq_del"], b["dq_del"])))) if num else np.nan,
            d_e_q_end=abs(a["e_q_end"] - b["e_q_end"]) if num else np.nan,
            d_tap_ops=(a["tap_ops"] - b["tap_ops"]) if num else np.nan))
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print(f"{path.name}: no rows")
        return
    fields: List[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


# -----------------------------------------------------------------------------
#  Entry point
# -----------------------------------------------------------------------------

def _csv_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ops", type=Path, required=True, help="ops.json of k3_ops.py")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--windows", default=",".join(WINDOWS))
    ap.add_argument("--directions", default=",".join(DIRECTIONS))
    ap.add_argument("--blocks", default="",
                    help="development subset of <shift>:<taps>, e.g. c+0.00:enabled,u1:enabled")
    ap.add_argument("--fractions", default="",
                    help="development subset of the edge fractions, e.g. 1.0")
    ap.add_argument("--dev-out", type=Path, default=None,
                    help="development folder; no thesis run is created")
    ap.add_argument("--run-dir", default=None, help="resume this thesis run")
    ap.add_argument("--note", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--table", type=Path, default=None,
                    help="write <dir>/cost.csv from the requests in <dir>/runs; no simulation")
    ap.add_argument("--check-cap", type=Path, default=None,
                    help="with --table: compare shift 0 / taps enabled with this K3-CAP run "
                         "(<dir>/check_cap.csv)")
    a = ap.parse_args(argv)
    ops = resolve_paths(json.loads(a.ops.read_text(encoding="utf-8")), a.ops)

    if a.table is not None:
        _write_csv(a.table / "cost.csv", cost_table(a.table))
        if a.check_cap is not None:
            rows = check_against_cap(a.table, a.check_cap)
            _write_csv(a.table / "check_cap.csv", rows)
            both = [r for r in rows if r["in_cap"]]
            if both:
                print(f"against {a.check_cap.name}: {len(both)} of {len(rows)} requests found; "
                      f"seeds equal {sum(r['same_seed'] for r in both)}, outcomes equal "
                      f"{sum(r['outcome'] == r['outcome_cap'] for r in both)}, max |d f_V| "
                      f"{np.nanmax([r['d_f_v'] for r in both]):.2e} pu, max |d dQ_del| "
                      f"{np.nanmax([r['d_dq_del'] for r in both]):.2e} Mvar")
        return

    windows = _csv_list(a.windows)
    dirs = _csv_list(a.directions)
    only = _csv_list(a.blocks) or None
    fracs = [float(f) for f in _csv_list(a.fractions)] or None
    tasks = build_tasks(ops, windows=windows, directions=dirs, only_blocks=only, fractions=fracs)

    def _go(out: Path) -> Dict[str, int]:
        (out / "ops.json").write_text(json.dumps(ops, indent=1), encoding="utf-8")
        return simulate(out, tasks, a.jobs)

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        print("done:", _go(a.dev_out))
        return

    if only is not None or fracs is not None:
        ap.error("--blocks / --fractions are for --dev-out only; a run of record has the full design")
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    from experiments.thesis_runs import start_thesis_run
    from experiments.ch_11_case2_multisystem import variants as _v
    first = ops[windows[0]]
    cfg = sb.load_op(Path(first["path"]))["config"]
    n = len(first["q_iface"])
    with start_thesis_run(
            __file__, target=TARGET, feeds=FEEDS, config=cfg, paramset=_v.PARAMSET,
            parameters={
                "sts": first["sts_id"], "ops": {w: ops[w].get("start") for w in windows},
                "anchor": "O3, undisturbed, 30 min after window start (k3_ops.py)",
                "directions": dirs, "fractions": list(cap.FRACTIONS),
                "abs_grid_mvar": list(cap.ABS_GRID_MVAR), "min_edge_mvar": cap.MIN_EDGE_MVAR,
                "edge": "declared at the anchor (CAIR at shift 0), same eta under every shift",
                "blocks": [f"{s}:{t} {v}" for s, v, t in blocks(n)],
                "shift": "source |V| at the three 345 kV coupler primaries, angles kept; "
                         "entry j = interface j",
                "frozen_taps": "coupler taps held at the captured position, the controller's "
                               "tap range pinned to it (it knows)",
                "horizon_s": cap.HORIZON_S, "n_requests": len(tasks),
                "cap_overlap": "shift 0 / taps enabled repeats K3-CAP requests; rerun here, "
                               "compared with --check-cap",
                "noise": f"{cfg.measurement_noise.profile}, one seed per OP (as K3-CAP)",
                "weight_diagnostic": "none (Tier 1c)",
                "jobs": a.jobs, "host": socket.gethostname()},
            time_series="captured anchors W6 (export) and W5 (import), profiles held "
                        "(fixed boundary)",
            note=a.note, tag=a.tag, resume=a.run_dir) as run:
        counts = _go(run.root)
        run.describe_output("runs/", "<OP>__<shift>__<taps>__<direction>__<eta>.json: request, "
                                     "metrics, trajectory")
        run.describe_output("ops.json", "captured OPs (k3_ops.py) with the pickle paths used")
        print("done:", counts)


if __name__ == "__main__":
    main()
