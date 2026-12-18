"""K3-SWP2-T: a sequence of tap steps at one coupler, the region it opens and how the CAIR box moves.

For fig:case_sts:tapstep (author 2026-11-17: show in 2-D how the declared CAIR box moves with the taps, with
example requests that are declared but not deliverable and one that becomes deliverable after tap steps).
From the captured taps of the reference at W6 one coupler steps towards a target tap vector, every OLTC at
most one step per controller step (the path of ``k3_swp2_reach``). Four things are computed:

  flows    the interface flows at every tap vector of the path with the IBG setpoints held (power flow): the
           shift of the measured flows, by which the declared CAIR box moves (the controller keeps its model,
           so the size of the box does not change);
  path     at every tap vector of the path an admissible state with the third interface held at its pre-tap
           flow (as along a 2-D region; the reach check of ``k3_swp2_reach``);
  region   at the target tap vector, the 2-D region of the transformer pair (third interface held at its
           pre-tap flow), REGION_ANGLES directions, as ``k3_swp2_cap.region`` at the captured taps (run 0018);
  points   the example requests (dQ_a, dQ_b) with the third interface held, at the captured taps and at the
           target: an AC-OPF with all three interfaces held (no objective); converged and accepted = deliverable.

All changes are measured against the pre-tap base flows (captured taps), as in runs 0018, 0036 and 0053.

  python -m experiments.ch_12_case3_sts_support.k3_swp2_tapstep --ops <0004>/ops.json --zones-from <0036> \\
      --taps 0,-4,0 --points=-120,-80;150,0;100,-30 --jobs 8 --tag k3_swp2_tapstep

Author: Manuel Schwenke / Claude Code (2026-11-17)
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

TARGET = "ch:case_sts:taps"
FEEDS = ["fig:case_sts:tapstep"]
VARIANT = "ref"


def _solve(ops_path: str, zones: Dict[int, int], job: Dict[str, Any]) -> Dict[str, Any]:
    """One OPF of the job: a region direction (cost), an admissibility check or a held point."""
    import warnings
    warnings.filterwarnings("ignore")
    import logging
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    import numpy as np
    from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, k3_swp2_reach as R
    from experiments.ch_12_case3_sts_support import opf_rect as orc
    t0 = time.perf_counter()
    net, sets, env, positions = R._setup(VARIANT, ops_path, zones)
    n_t = len(sets.trafos)
    taps = tuple(job["taps"])
    n_i = ka.net_at_taps(net, sets, {j: float(s) for j, s in enumerate(taps)})
    out = dict(job, wall_s=None)
    if n_i is None:
        out.update(converged=False, reason="power flow at the taps failed", wall_s=time.perf_counter() - t0)
        return out
    g = orc.grid_from_net(n_i, sets.ibg)
    sp = ka.starts(n_i, sets, env, g)
    q0 = sets.q_base
    hold = {int(k): float(q0[int(k)] + float(v)) for k, v in job["hold"].items()}
    cost = [0.0] * n_t
    for k, c in job.get("cost", {}).items():
        cost[int(k)] = float(c)
    r = ka.solve(n_i, sets, env, cost, hold=hold, grid=g, start_points=sp)
    dq = (np.asarray(r["q_iface"]) - q0).tolist() if r.get("converged") else None
    acc = r.get("accept") or {}
    out.update(converged=bool(r.get("converged")), dq=dq, binding=";".join(r.get("binding") or []),
               binding_class=K._bind_class(r.get("binding")) if r.get("converged") else "none",
               n_accepted=sum(1 for t in r["starts"] if t.get("accepted")), n_starts=len(r["starts"]),
               v_margin=acc.get("v_margin_min"), winding_max=acc.get("winding_loading_max"),
               line_max=acc.get("line_loading_max"), reason=(r.get("reason") or "")[:300],
               wall_s=time.perf_counter() - t0)
    return out


def flows(ops_path: str, zones: Dict[int, int], path: Sequence[Tuple[int, ...]]) -> List[Dict[str, Any]]:
    """Interface flows along the path, IBG setpoints held (power flow), against the pre-tap base."""
    from experiments.ch_12_case3_sts_support import k3_swp2_cap as ka, k3_swp2_reach as R
    net, sets, env, positions = R._setup(VARIANT, ops_path, zones)
    rows = []
    for taps in [tuple(0 for _ in sets.trafos)] + list(path):
        n_i = ka.net_at_taps(net, sets, {j: float(s) for j, s in enumerate(taps)})
        q = [float(n_i.res_trafo3w.at[t, "q_hv_mvar"]) for t in sets.trafos] if n_i is not None else None
        vm = n_i.res_bus.loc[sets.v_buses, "vm_pu"].astype(float) if n_i is not None else None
        rows.append(dict(taps=list(taps), tap_pos=[int(round(float(net.trafo3w.at[t, "tap_pos"]) + s))
                                                    for t, s in zip(sets.trafos, taps)],
                         q=q, dq=None if q is None else [a - b for a, b in zip(q, sets.q_base)],
                         vm_min=None if vm is None else float(vm.min()), vm_max=None if vm is None else float(vm.max())))
    return rows


def jobs_for(target: Tuple[int, ...], pair: Tuple[int, int], points: List[Tuple[float, float]],
             n_angles: int) -> List[Dict[str, Any]]:
    import numpy as np
    from experiments.ch_12_case3_sts_support import k3_swp2_reach as R
    a, b = pair
    held = [k for k in range(3) if k not in (a, b)][0]
    zero = tuple(0 for _ in target)
    out = []
    for p in R.path(target) + [target]:                       # admissible state at every tap vector of the path
        out.append(dict(kind="path", taps=list(p), hold={held: 0.0}))
    for i in range(n_angles):
        th = 2.0 * np.pi * i / n_angles
        out.append(dict(kind="region", taps=list(target), angle_deg=360.0 * i / n_angles, hold={held: 0.0},
                        cost={a: -float(np.cos(th)), b: -float(np.sin(th))}))
    for n, (x, y) in enumerate(points, 1):
        for taps in (zero, target):
            out.append(dict(kind="point", point=f"P{n}", taps=list(taps), hold={held: 0.0, a: x, b: y}))
    return out


def simulate(out: Path, ops_path: str, zones: Dict[int, int], target, pair, points, jobs: int,
             n_angles: int) -> None:
    from experiments.ch_12_case3_sts_support import k3_swp2_reach as R
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    path = R.path(target) + [tuple(target)]
    fl = flows(ops_path, zones, path)
    (out / "flows.json").write_text(json.dumps(fl, indent=1, default=float), "utf-8")
    for r in fl:
        print(f"  flows at taps {r['taps']}: dq {[round(x, 2) for x in r['dq']] if r['dq'] else None}", flush=True)
    js = jobs_for(tuple(target), pair, points, n_angles)
    todo = [(k, j) for k, j in enumerate(js) if not (out / "jobs" / f"j{k:03d}.json").exists()]
    print(f"{len(js)} OPF jobs ({len(todo)} to do), {jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(_solve, ops_path, zones, j): k for k, j in todo}
        for n, fu in enumerate(as_completed(futs), 1):
            k = futs[fu]
            r = fu.result()
            (out / "jobs" / f"j{k:03d}.json").write_text(json.dumps(r, indent=1, default=float), "utf-8")
            print(f"  [{n}/{len(todo)}] {r['kind']} taps {r['taps']} {r.get('point') or r.get('angle_deg', '')}: "
                  f"{'ok' if r['converged'] else 'no'} {r['binding_class']} {r['wall_s']:.0f} s", flush=True)


def table(out: Path, pair: Tuple[int, int]) -> None:
    a, b = pair
    rows = [json.loads(f.read_text("utf-8")) for f in sorted((out / "jobs").glob("j*.json"))]
    tag = lambda t: " ".join(f"{int(x):+d}" for x in t)
    with open(out / "tapstep_region.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["taps", "angle_deg", "dq1", "dq2", "dq3", "binding_class", "binding", "n_accepted", "n_starts",
                    "reason"])
        for r in sorted((r for r in rows if r["kind"] == "region"), key=lambda r: r["angle_deg"]):
            d = r["dq"] or [None] * 3
            w.writerow([tag(r["taps"]), r["angle_deg"], *d, r["binding_class"], r["binding"], r["n_accepted"],
                        r["n_starts"], r["reason"]])
    with open(out / "tapstep_path.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["taps", "admissible", "v_margin", "winding_max", "line_max", "reason"])
        for r in sorted((r for r in rows if r["kind"] == "path"), key=lambda r: [abs(x) for x in r["taps"]]):
            w.writerow([tag(r["taps"]), r["converged"], r["v_margin"], r["winding_max"], r["line_max"], r["reason"]])
    with open(out / "tapstep_points.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["point", f"dq{a + 1}", f"dq{b + 1}", "taps", "deliverable", "binding_class", "binding", "reason"])
        for r in sorted((r for r in rows if r["kind"] == "point"), key=lambda r: (r["point"], [abs(x) for x in r["taps"]])):
            w.writerow([r["point"], r["hold"][str(a)] if str(a) in r["hold"] else r["hold"][a],
                        r["hold"][str(b)] if str(b) in r["hold"] else r["hold"][b], tag(r["taps"]), r["converged"],
                        r["binding_class"], r["binding"], r["reason"]])
    fl = json.loads((out / "flows.json").read_text("utf-8"))
    with open(out / "tapstep_flows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["taps", "tap_pos", "dq1", "dq2", "dq3", "vm_min", "vm_max"])
        for r in fl:
            w.writerow([tag(r["taps"]), " ".join(str(x) for x in r["tap_pos"]), *(r["dq"] or [None] * 3),
                        r["vm_min"], r["vm_max"]])
    n = {k: sum(1 for r in rows if r["kind"] == k) for k in ("path", "region", "point")}
    ok = {k: sum(1 for r in rows if r["kind"] == k and r["converged"]) for k in n}
    summ = dict(n=n, converged=ok, points={f"{r['point']}@{tag(r['taps'])}": r["converged"]
                                           for r in rows if r["kind"] == "point"})
    (out / "tapstep_summary.json").write_text(json.dumps(summ, indent=1), "utf-8")
    print(json.dumps(summ, indent=1))


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ops", type=Path, required=True)
    ap.add_argument("--zones-from", type=Path, required=True, help="run folder with zones.json (e.g. run 0036)")
    ap.add_argument("--window", default="W6")
    ap.add_argument("--taps", default="0,-4,0", help="target tap offsets of transformers 1, 2, 3 (steps)")
    ap.add_argument("--pair", default="2,3", help="transformers of the 2-D region; the third is held")
    ap.add_argument("--points", default="-120,-80;150,0;100,-30",
                    help="example requests (dQ_a, dQ_b) in Mvar, ';'-separated")
    ap.add_argument("--angles", type=int, default=0, help="region directions (default k3_swp2_cap.REGION_ANGLES)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dev-out", type=Path, default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka
    from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
    ops = resolve_paths(json.loads(a.ops.read_text(encoding="utf-8")), a.ops)
    ops_path = ops[a.window]["path"]
    zones = {int(k): int(v) for k, v in json.loads((a.zones_from / "zones.json").read_text("utf-8")).items()}
    target = tuple(int(x) for x in a.taps.split(","))
    pair = tuple(int(x) - 1 for x in a.pair.split(","))
    points = [tuple(float(v) for v in p.split(",")) for p in a.points.split(";") if p.strip()]
    n_angles = a.angles or ka.REGION_ANGLES

    def _go(out: Path) -> None:
        (out / "zones.json").write_text(json.dumps(zones, indent=1), "utf-8")
        simulate(out, ops_path, zones, target, pair, points, a.jobs, n_angles)
        table(out, pair)

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        _go(a.dev_out)
        return
    from experiments.ch_11_case2_multisystem import variants as _v
    from experiments.thesis_runs import start_thesis_run
    snap = K._snapshot(ops_path)
    with start_thesis_run(
            __file__, target=TARGET, feeds=FEEDS, config=snap["config"], paramset=_v.PARAMSET,
            parameters={"sts": snap["sts_id"], "window": a.window, "variant": VARIANT, "target_taps": list(target),
                        "pair": [p + 1 for p in pair], "points": [list(p) for p in points], "angles": n_angles,
                        "path": "every OLTC at most one step per controller step towards the target: "
                                "p_m = clip(k, -m, m), m = 1 .. max|k| (k3_swp2_reach.path, target appended)",
                        "boundary": "c+0.00:held (k3_swp2_reach.BLOCK), ideal sources at the coupler primaries",
                        "reference": "changes against the pre-tap base flows (captured taps); third interface "
                                     "held at its pre-tap flow",
                        "jobs": a.jobs, "host": socket.gethostname()},
            time_series="captured anchor (run 0004), profiles held", note=a.note, tag=a.tag,
            resume=a.run_dir) as run:
        _go(run.root)
        run.describe_output("flows.json", "interface flows along the tap path, IBG setpoints held (power flow)")
        run.describe_output("tapstep_flows.csv", "shift of the measured flows per tap vector = shift of the CAIR box")
        run.describe_output("jobs/", "j<k>.json: one OPF each (path check, region direction, held point)")
        run.describe_output("tapstep_region.csv", "2-D region at the target taps, third interface held")
        run.describe_output("tapstep_path.csv", "admissible state at every tap vector of the path")
        run.describe_output("tapstep_points.csv", "example requests at the captured and the target taps")
        run.describe_output("tapstep_summary.json", "counts")


if __name__ == "__main__":
    main()
