"""K3-SWP2-T: reachability of the maximum deliverable shape by a trajectory of tap steps.

The maximum deliverable shape (``k3_swp2 --problem maxbody / maxregion``, runs 0031 and 0036) is the
union over coupler tap positions: each support point is admissible at its own whole-step tap vector k.
That a point is *reachable* also needs a path of admissible states from the captured taps to k.  The
path used here is the one an OFO controller takes when every OLTC moves at most one step per step,
towards its target: p_m = clip(k, -m, m), m = 1 .. max|k| - 1 (the end k is admissible by construction).
At every intermediate tap vector the check asks whether an admissible state exists (AC-OPF without an
objective, IBGs inside their envelopes, band, line and winding limits; acceptance by an independent
power flow), for a 2-D region target also with the third interface held at its pre-tap flow, as it is
along the region.  Each tap vector and hold is checked once.

  python -m experiments.ch_12_case3_sts_support.k3_swp2_reach --ops <0004>/ops.json \\
      --source <run 0031> --source <run 0036> --variants ref,split_conc_T1 --jobs 6 --tag T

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

TARGET = "ch:case_sts:bshift"
FEEDS = ["fig:case_sts:body (maximum reachable shape)", "fig:case_sts:tapregions"]
BLOCK = "c+0.00"
_NET: Dict[str, Any] = {}


def _hold_index(ta: int, tb: int, n_t: int = 3) -> int:
    """Position of the held interface of a 2-D region of transformers ta, tb (reference numbering)."""
    rest = [k for k in range(n_t) if k not in (ta - 1, tb - 1)]
    if len(rest) != 1:
        raise ValueError(f"region T{ta}-T{tb}: {len(rest)} held interfaces")
    return rest[0]


def targets(sources: Sequence[Path], variants: Sequence[str], window: str) -> Dict[str, List[Dict[str, Any]]]:
    """Whole-step tap vectors of the support points per variant: (taps, hold) and where they come from."""
    out: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}
    for src in sources:
        for name, kind in (("swp2_maxbody.csv", "body"), ("swp2_maxregion.csv", "region")):
            f = src / name
            if not f.exists():
                continue
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r["variant"] not in out or r["window"] != window or r.get("tap_int1", "") == "":
                    continue
                k = tuple(int(float(r[f"tap_int{j}"])) for j in (1, 2, 3))
                hold = None if kind == "body" else _hold_index(int(r["ta"]), int(r["tb"]))
                out[r["variant"]].append(dict(taps=k, hold=hold, source=src.name, kind=kind,
                                              i=r.get("i"), pair=None if kind == "body" else f"T{r['ta']}-T{r['tb']}",
                                              angle=r.get("angle_deg")))
    return out


def path(k: Sequence[int]) -> List[Tuple[int, ...]]:
    """Intermediate tap vectors from the captured taps to k, every OLTC at most one step per step."""
    m_max = max((abs(x) for x in k), default=0)
    return [tuple(max(-m, min(m, x)) for x in k) for m in range(1, m_max)]


def _setup(variant: str, ops_path: str, zones: Dict[int, int]):
    if variant in _NET:
        return _NET[variant]
    from experiments.ch_12_case3_sts_support import k3_swp2 as K, k3_swp2_cap as ka, swp2_variants as v2
    snap = K._snapshot(ops_path)
    var = v2.apply(snap, variant, zones)
    var["boundary_shift_pu"] = K.shift_map(BLOCK)
    var["boundary_taps"] = "held"
    net, sets, repro, env, g, chk, positions, sp = ka._setup(
        var, variant, [int(t) for t in snap["hv"].coupling_trafo_indices])
    _NET[variant] = (net, sets, env, positions)
    return _NET[variant]


def _check(variant: str, ops_path: str, zones: Dict[int, int], items: List[Tuple[Tuple[int, ...], Optional[int]]],
           out: str, chunk: int) -> Dict[str, Any]:
    """Admissibility of every (tap vector, held interface) in ``items``."""
    import warnings
    warnings.filterwarnings("ignore")
    import logging
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    from experiments.ch_12_case3_sts_support import k3_swp2_cap as ka, opf_rect as orc
    t0 = time.perf_counter()
    net, sets, env, positions = _setup(variant, ops_path, zones)
    n_t = len(sets.trafos)
    rows = []
    for taps, hold in items:
        n_i = ka.net_at_taps(net, sets, {j: float(s) for j, s in enumerate(taps)})
        if n_i is None:
            rows.append(dict(taps=list(taps), hold=hold, feasible=False, reason="power flow at the taps failed"))
            continue
        g_i = orc.grid_from_net(n_i, sets.ibg)
        sp_i = ka.starts(n_i, sets, env, g_i)
        h = None if hold is None else {hold: float(sets.q_base[hold])}
        r = ka.solve(n_i, sets, env, [0.0] * n_t, hold=h, grid=g_i, start_points=sp_i)
        rows.append(dict(taps=list(taps), hold=hold, feasible=bool(r.get("converged")),
                         reason=r.get("reason", "")[:200],
                         v_margin=(r.get("accept") or {}).get("v_margin_min"),
                         winding_max=(r.get("accept") or {}).get("winding_loading_max")))
    res = dict(variant=variant, chunk=chunk, rows=rows, wall_s=time.perf_counter() - t0, status="done")
    Path(out, "checks", f"{variant}__c{chunk}.json").write_text(json.dumps(res, indent=1, default=float), "utf-8")
    return dict(variant=variant, chunk=chunk, n=len(rows), feasible=sum(r["feasible"] for r in rows),
                wall_s=res["wall_s"])


def simulate(out: Path, ops_path: str, zones: Dict[int, int], tg: Dict[str, List[Dict[str, Any]]],
             jobs: int, n_chunks: int) -> Dict[str, Any]:
    (out / "checks").mkdir(parents=True, exist_ok=True)
    items: Dict[str, List[Tuple[Tuple[int, ...], Optional[int]]]] = {}
    for v, ts in tg.items():
        seen = []
        for t in ts:
            for p in path(t["taps"]):
                key = (p, t["hold"])
                if key not in seen:
                    seen.append(key)
        items[v] = seen
        print(f"{v}: {len(ts)} targets, {len(seen)} intermediate (taps, hold) checks", flush=True)
    tasks = [(v, c, items[v][c::n_chunks]) for v in items for c in range(n_chunks) if items[v][c::n_chunks]]
    tasks = [t for t in tasks if not (out / "checks" / f"{t[0]}__c{t[1]}.json").exists()]
    print(f"{len(tasks)} tasks, {jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_check, v, ops_path, zones, it, str(out), c) for v, c, it in tasks]
        for k, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            print(f"  [{k}/{len(tasks)}] {r['variant']}#{r['chunk']}: {r['feasible']}/{r['n']} feasible, "
                  f"{r['wall_s']:.0f} s", flush=True)
    return dict(items={v: len(x) for v, x in items.items()})


#: largest number of new admissibility checks the path search may spend per blocked target
SEARCH_BUDGET = 300


def _search_group(variant: str, ops_path: str, zones: Dict[int, int], hold: Optional[int],
                  ks: List[Tuple[int, ...]], known: Dict[str, bool], out: str) -> Dict[str, Any]:
    """Path search for targets ``ks`` whose simultaneous path is blocked: depth-first over the whole-step
    tap lattice from the captured taps, every step moving a non-empty subset of the OLTCs by one step
    towards the target (larger subsets first), only through admissible tap vectors (lazily checked,
    cached, seeded with ``known``); the target itself is admissible by construction."""
    import itertools
    import warnings
    warnings.filterwarnings("ignore")
    import logging
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    from experiments.ch_12_case3_sts_support import k3_swp2_cap as ka, opf_rect as orc
    t0 = time.perf_counter()
    net, sets, env, positions = _setup(variant, ops_path, zones)
    n_t = len(sets.trafos)
    cache: Dict[Tuple[int, ...], bool] = {tuple(int(x) for x in c.split()): v for c, v in known.items()}
    new_rows = []

    def feas(c: Tuple[int, ...]) -> bool:
        if not any(c):
            return True
        if c not in cache:
            n_i = ka.net_at_taps(net, sets, {j: float(s) for j, s in enumerate(c)})
            ok = False
            if n_i is not None:
                g_i = orc.grid_from_net(n_i, sets.ibg)
                h = None if hold is None else {hold: float(sets.q_base[hold])}
                r = ka.solve(n_i, sets, env, [0.0] * n_t, hold=h, grid=g_i, start_points=ka.starts(n_i, sets, env, g_i))
                ok = bool(r.get("converged"))
            cache[c] = ok
            new_rows.append(dict(taps=list(c), hold=hold, feasible=ok, reason="path search"))
        return cache[c]

    subsets = [s for r in range(n_t, 0, -1) for s in itertools.combinations(range(n_t), r)]
    res = []
    for k in ks:
        n0 = len(new_rows)
        start = tuple([0] * n_t)
        stack, parent, seen, found = [start], {start: None}, {start}, False
        while stack and len(new_rows) - n0 <= SEARCH_BUDGET:
            c = stack.pop()
            if c == k:
                found = True
                break
            nxt = []
            for sub in subsets:
                n = tuple(c[j] + ((k[j] > c[j]) - (k[j] < c[j]) if j in sub else 0) for j in range(n_t))
                if n == c or n in seen:
                    continue
                if n != k and not feas(n):
                    continue
                nxt.append(n)
            for n in reversed(nxt):                       # the largest subset is explored first
                seen.add(n)
                parent[n] = c
                stack.append(n)
        steps = None
        if found:
            steps, c = 0, k
            while parent[c] is not None:
                steps, c = steps + 1, parent[c]
        res.append(dict(taps=list(k), hold=hold, found=found, steps=steps, new_checks=len(new_rows) - n0))
    Path(out, "search", f"{variant}__h{hold}.json").write_text(json.dumps(dict(
        variant=variant, hold=hold, targets=res, checks=new_rows, wall_s=time.perf_counter() - t0), indent=1,
        default=float), "utf-8")
    return dict(variant=variant, hold=hold, n=len(res), found=sum(r["found"] for r in res), checks=len(new_rows),
                wall_s=time.perf_counter() - t0)


def search(out: Path, ops_path: str, zones: Dict[int, int], tg: Dict[str, List[Dict[str, Any]]], jobs: int) -> None:
    """Path search for every target whose simultaneous path is blocked, one task per (variant, hold)."""
    (out / "search").mkdir(parents=True, exist_ok=True)
    ok: Dict[Tuple[str, Optional[int]], Dict[str, bool]] = {}
    for f in sorted((out / "checks").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        for r in d["rows"]:
            ok.setdefault((d["variant"], r["hold"]), {})[" ".join(str(x) for x in r["taps"])] = bool(r["feasible"])
    groups: Dict[Tuple[str, Optional[int]], List[Tuple[int, ...]]] = {}
    for v, ts in tg.items():
        for t in ts:
            kn = ok.get((v, t["hold"]), {})
            if any(not kn.get(" ".join(str(x) for x in q), True) for q in path(t["taps"])):
                groups.setdefault((v, t["hold"]), [])
                if t["taps"] not in groups[(v, t["hold"])]:
                    groups[(v, t["hold"])].append(t["taps"])
    todo = [(g, ks) for g, ks in groups.items() if not (out / "search" / f"{g[0]}__h{g[1]}.json").exists()]
    print(f"path search: {sum(len(ks) for _, ks in todo)} blocked tap targets in {len(todo)} groups", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_search_group, g[0], ops_path, zones, g[1], ks, ok.get(g, {}), str(out)) for g, ks in todo]
        for fu in as_completed(futs):
            r = fu.result()
            print(f"  {r['variant']} hold {r['hold']}: path found for {r['found']}/{r['n']} targets, "
                  f"{r['checks']} new checks, {r['wall_s']:.0f} s", flush=True)


def table(out: Path, tg: Dict[str, List[Dict[str, Any]]]) -> None:
    """Per target: whether every intermediate tap vector of its path is admissible (reach_targets.csv);
    per check (reach_checks.csv); a summary (reach_summary.json)."""
    ok: Dict[Tuple[str, Tuple[int, ...], Optional[int]], Dict[str, Any]] = {}
    rows_c = []
    for f in sorted((out / "checks").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        for r in d["rows"]:
            ok[(d["variant"], tuple(r["taps"]), r["hold"])] = r
            rows_c.append(dict(variant=d["variant"], taps=" ".join(f"{x:+d}" for x in r["taps"]), hold=r["hold"],
                               feasible=r["feasible"], v_margin=r.get("v_margin"), winding_max=r.get("winding_max"),
                               reason=r["reason"]))
    found: Dict[Tuple[str, Tuple[int, ...], Optional[int]], Dict[str, Any]] = {}
    for f in sorted((out / "search").glob("*.json")) if (out / "search").exists() else []:
        d = json.loads(f.read_text("utf-8"))
        for r in d["targets"]:
            found[(d["variant"], tuple(r["taps"]), r["hold"])] = r
        for r in d["checks"]:
            rows_c.append(dict(variant=d["variant"], taps=" ".join(f"{x:+d}" for x in r["taps"]), hold=r["hold"],
                               feasible=r["feasible"], v_margin=None, winding_max=None, reason=r["reason"]))
    rows_t, summ = [], {}
    for v, ts in tg.items():
        for t in ts:
            p = path(t["taps"])
            miss = [q for q in p if (v, q, t["hold"]) not in ok]
            bad = [q for q in p if (v, q, t["hold"]) in ok and not ok[(v, q, t["hold"])]["feasible"]]
            reach = None if miss else not bad
            how, steps = ("simultaneous" if reach else ""), max((abs(x) for x in t["taps"]), default=0)
            if reach is False:
                sr = found.get((v, tuple(t["taps"]), t["hold"]))
                if sr is not None and sr["found"]:
                    reach, how, steps = True, "search", sr["steps"]
            rows_t.append(dict(variant=v, kind=t["kind"], source=t["source"], i=t["i"], pair=t["pair"],
                               angle_deg=t["angle"], taps=" ".join(f"{x:+d}" for x in t["taps"]),
                               hold=t["hold"], n_steps=steps, reachable=reach, path=how,
                               first_blocked_simultaneous=(" ".join(f"{x:+d}" for x in bad[0]) if bad else "")))
            s = summ.setdefault(f"{v}/{t['kind']}", dict(targets=0, reachable=0, by_search=0, blocked=0, unchecked=0))
            s["targets"] += 1
            s["reachable" if reach else ("unchecked" if reach is None else "blocked")] += 1
            s["by_search"] += int(how == "search")
    for name, rows in (("reach_targets.csv", rows_t), ("reach_checks.csv", rows_c)):
        if rows:
            with open(out / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (out / "reach_summary.json").write_text(json.dumps(summ, indent=1), "utf-8")
    for k, s in summ.items():
        print(f"{k}: {s}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ops", type=Path, required=True)
    ap.add_argument("--source", type=Path, action="append", required=True,
                    help="run folder with swp2_maxbody.csv or swp2_maxregion.csv (whole-step taps); repeatable")
    ap.add_argument("--variants", default="ref,split_conc_T1")
    ap.add_argument("--window", default="W6")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=0, help="tasks per variant (default: jobs)")
    ap.add_argument("--dev-out", type=Path, default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--search", action="store_true",
                    help="path search for every target whose simultaneous path is blocked")
    a = ap.parse_args(argv)
    from experiments.ch_12_case3_sts_support import k3_swp2 as K
    from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
    ops = resolve_paths(json.loads(a.ops.read_text(encoding="utf-8")), a.ops)
    ops_path = ops[a.window]["path"]
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    zfile = a.source[0] / "zones.json"
    zones = {int(k): int(v) for k, v in json.loads(zfile.read_text("utf-8")).items()}
    tg = targets(a.source, variants, a.window)
    n_chunks = a.chunks or a.jobs

    def _go(out: Path) -> None:
        (out / "zones.json").write_text(json.dumps(zones, indent=1), "utf-8")
        simulate(out, ops_path, zones, tg, a.jobs, n_chunks)
        if a.search:
            search(out, ops_path, zones, tg, a.jobs)
        table(out, tg)

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        _go(a.dev_out)
        return
    from experiments.ch_11_case2_multisystem import variants as _v
    from experiments.thesis_runs import start_thesis_run
    snap = K._snapshot(ops_path)
    with start_thesis_run(
            __file__, target=TARGET, feeds=FEEDS, config=snap["config"], paramset=_v.PARAMSET,
            parameters={"sts": snap["sts_id"], "window": a.window, "variants": variants,
                        "sources": [str(s) for s in a.source],
                        "path": "every OLTC at most one step per controller step towards its target: "
                                "p_m = clip(k, -m, m), m = 1 .. max|k| - 1",
                        "check": "AC-OPF without objective (IBGs in their envelopes, band, line and winding "
                                 "limits) at the intermediate tap vector, the held interface of a 2-D region "
                                 "target held at its pre-tap flow; acceptance by an independent power flow",
                        "boundary": f"{BLOCK}:held, ideal sources at the coupler primaries",
                        "jobs": a.jobs, "host": socket.gethostname()},
            time_series="captured anchor (run 0004), profiles held", note=a.note, tag=a.tag,
            resume=a.run_dir) as run:
        _go(run.root)
        run.describe_output("checks/", "<variant>__c<k>.json: admissibility of each intermediate (taps, hold)")
        run.describe_output("reach_targets.csv", "per support point: reachable along its tap path, first blocked step")
        run.describe_output("reach_checks.csv", "per checked (taps, hold): feasible, voltage margin, winding loading")
        run.describe_output("reach_summary.json", "counts per variant and source kind")
        if a.search:
            run.describe_output("search/", "<variant>__h<hold>.json: path search for the targets whose simultaneous "
                                "path is blocked (depth-first over the whole-step tap lattice, subsets of the OLTCs "
                                "stepping towards the target, at most SEARCH_BUDGET new checks per target)")


if __name__ == "__main__":
    main()
