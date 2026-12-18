"""K3-SWP2 Layer A run: network capability (E1, E2, E3) of every SWP2 variant
at the windows W6 and W2, by our own AC-OPF (``k3_swp2_cap``, ``opf_rect``).

Design: docs/architecture/2026-11-12_ch11_k3_swp2_redesign.md (Z:\\Python_Projekte\\qOFO).

Per (variant, window) task: the captured OP of run 0004 is edited
(``swp2_variants.apply``), isolated at the window's boundary phasors, checked
against its own base power flow, and every problem is solved by Ipopt from six
consistent starts; each optimum is accepted by an independent pandapower power
flow (admissibility rule of ``metrics_sts``).  Zones are computed once on the
W6 reference and used for all variants and windows.  The guard runs on every
window before any problem is solved.  Resumable: finished tasks are skipped.

Boundary blocks (K3-SWP2-B, docs/architecture/2026-11-13_ch11_k3_swp2_boundary_shift_plan.md):
every task carries a block = shift of the source |V| at the coupler primaries
(angles kept) x tap policy (``held`` | ``relay``), ``--blocks main`` by
default; c+0.00:held is the fixed boundary of runs 0011-0019.  Task files
``<variant>__<window>__<block>__<taps>.json``; zones stay those of the W6
reference at zero shift.

Common tap offset (K3-SWP2-T, docs/architecture/2026-11-15_ch11_k3_swp2_tap_offset_plan.md):
``--tap-offsets common3|common6`` adds a task axis s = -3..+3 | -6..+6, the common offset of all
coupler tap positions after the boundary shift (problem cap, taps held);
capabilities are measured against the base flows at the captured taps.  Task
files ``..__<taps>__s<+n>.json``; ``swp2_tapoff.csv`` holds C_tap (extreme
over s) per variant, window, block and problem; ``swp2_window.csv`` the E1
window against s (widest admissible window W* at s*, re-centred offset s_c).

  python -m experiments.ch_12_case3_sts_support.k3_swp2 --ops <0004>/ops.json --jobs 10 --tag T
  python -m experiments.ch_12_case3_sts_support.k3_swp2 --table <run dir>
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

TARGET = "ch:case_sts:sweep"
#: variants whose 2-D capability regions are computed (W6)
REGION_SET = ("ref", "Z0.5", "Z2", "X0.5", "X2", "Q0.5", "Q2", "split_bal", "split_conc", "split_conc_T1",
              "split_conc_T3", "dist_near", "dist_far", "T23_S", "T1234_U", "T23_U", "T1234_S")
#: variants whose 3-D capability body is computed (W6; author 2026-11-13: reference and five)
BODY_SET = ("ref", "Z0.5", "Z2", "split_conc", "dist_near", "dist_far")
#: variants whose 3-D body is computed at common tap offsets (K3-SWP2-T, author 2026-11-16)
TBODY_SET = ("ref", "Z0.5")
#: maximum deliverable shape: body with the coupler taps free (K3-SWP2-T, author 2026-11-16)
MAXBODY_SET = ("ref", "split_conc_T1", "Z0.5")
#: the other variants of the fixed-tap body (run 0019), for the maximum deliverable shape
MAXBODY2_SET = ("Z2", "split_conc", "dist_near", "dist_far")
#: variants whose OP is the captured full net (no swp2 edits): the only ones for --boundary ts
TS_SET = ("ref",)
#: chunks of directions per variant for the maxbody problems (about 2.5 x the cost of body)
MAXBODY_CHUNKS = 8
MAXBODY_PROBLEMS = {"maxbody": "individual", "maxbody_common": "common"}
#: chunks of the free-tap 2-D regions: one per transformer pair
MAXREGION_CHUNKS = 3
#: tap span of the maxbody / maxregion problems (steps from the captured position; None = full range)
TAP_SPAN: Optional[int] = None
#: Layer A boundary model: ideal sources at the coupler primaries, or the TS included (k3_swp2_cap.ts_model_net)
BOUNDARY = "ideal"
#: chunks of directions per variant and window (problem body), so that all workers are used
BODY_CHUNKS = 4
FEEDS = ["fig:case_sts:map", "tab:case_sts:sweep"]
#: a run with a boundary block other than c+0.00:held (K3-SWP2-B)
FEEDS_BSHIFT = ["fig:case_sts:boundary (planned)", "tab:case_sts:sweep"]
WINDOWS = ("W6", "W2")
ZONE_WINDOW = "W6"

# --- boundary blocks (K3-SWP2-B, docs/architecture/2026-11-13_ch11_k3_swp2_boundary_shift_plan.md)
#: common shift levels of the source |V| at the coupler primaries [pu] (test levels, not TS statistics)
COMMON_SHIFTS_PU = (-0.02, -0.01, 0.0, 0.01, 0.02)
ZERO_BLOCK = ("c+0.00", "held")
#: variants whose boundary-relay check is run (plan § 1, --set relay)
RELAY_SET = ("ref", "Q2", "Z0.5", "Z2", "split_conc", "dist_far")
#: variants whose regions are computed across the blocks (plan § 1, --set bregion)
#: K3-ROB declaration check (docs/architecture/2026-11-15_ch11_k3_rob_wgt_design.md § 4): the
#: network capability after each STS line outage and each coupler outage at unit rating
ROB_SET = ("ref", "L55", "L56", "L57", "L58", "L59", "L60", "L61", "L62", "L63", "L64", "L65",
           "T23_U", "T13_U", "T12_U")
BREGION_SET = ("ref", "Z0.5", "Z2", "split_conc", "dist_near", "dist_far", "T23_S")


def _blocks() -> Dict[str, tuple]:
    """Block name -> shift vector over the reference positions (transformers
    1, 2, 3): the common levels (``k3_cost.shift_name``) and the unequal
    patterns of K3-COST plus ``u3``, which completes the cyclic set."""
    from experiments.ch_12_case3_sts_support.k3_cost import UNEQUAL_SHIFTS_PU, shift_name
    out = {shift_name(dv): (float(dv),) * 3 for dv in COMMON_SHIFTS_PU}
    out.update({k: tuple(float(x) for x in v) for k, v in UNEQUAL_SHIFTS_PU.items()})
    out["u3"] = (0.0, -0.02, 0.02)
    return out


BLOCKS = _blocks()
BLOCK_PRESETS = {"main": [(b, "held") for b in BLOCKS],
                 "relay": [(b, "relay") for b, v in BLOCKS.items() if any(v)],
                 # K3-SWP2-T (docs/architecture/2026-11-15_ch11_k3_swp2_tap_offset_plan.md § 4)
                 "tapoff": [("c-0.02", "held"), ("c+0.00", "held"), ("c+0.02", "held")],
                 "zero": [ZERO_BLOCK]}

# --- common tap offset (K3-SWP2-T, docs/architecture/2026-11-15_ch11_k3_swp2_tap_offset_plan.md)
#: offset presets in steps; ``None`` = no offset axis (runs before K3-SWP2-T)
TAP_OFFSET_PRESETS = {"common3": list(range(-3, 4)),
                      # runs of record T1/T2 (author 2026-11-16: "take window of +- 6")
                      "common6": list(range(-6, 7))}
TARGET_TAPOFF = "ch:case_sts:bshift"
FEEDS_TAPOFF = ["ch:case_sts:bshift text", "fig:case_sts:boundary (possible panel)"]


def parse_tap_offsets(spec: Optional[str]) -> List[Optional[int]]:
    """None (no offset axis), a preset or a comma list of integer steps."""
    if spec is None:
        return [None]
    if spec in TAP_OFFSET_PRESETS:
        return list(TAP_OFFSET_PRESETS[spec])
    return [int(x) for x in spec.split(",") if x.strip()]


def parse_blocks(spec: str) -> List[tuple]:
    """``main``, ``relay`` or a comma list ``<block>:<taps>``."""
    if spec in BLOCK_PRESETS:
        return list(BLOCK_PRESETS[spec])
    out = []
    for item in (s.strip() for s in spec.split(",") if s.strip()):
        b, _, t = item.partition(":")
        if b not in BLOCKS or t not in ("held", "relay") or (t == "relay" and not any(BLOCKS[b])):
            raise ValueError(f"block {item!r}: <{'|'.join(BLOCKS)}>:<held|relay> (relay not at zero shift)")
        out.append((b, t))
    return out


def is_unequal(block: str) -> bool:
    return len(set(BLOCKS[block])) > 1


def coupler_variant(variant: str) -> bool:
    """A variant whose coupler set is not the reference three (two or four
    couplers): an unequal shift vector has no unique mapping there."""
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    return any(e in ("couplers", "add_coupler") for e, _ in v2.ALL[variant]["edits"])


def shift_map(block: str) -> Dict[int, float]:
    """{reference position: dv}; a common block also covers an added fourth coupler."""
    vec = BLOCKS[block]
    if is_unequal(block):
        return {k: v for k, v in enumerate(vec)}
    return {k: vec[0] for k in range(4)}


def shift_str(block: str) -> str:
    return " ".join(f"{v:+.2f}" for v in BLOCKS[block])

_SNAP: Dict[str, Any] = {}


def _snapshot(path: str):
    from experiments.ch_12_case3_sts_support.sts_boundary import load_op
    if path not in _SNAP:
        _SNAP[path] = load_op(Path(path))
    return _SNAP[path]


def _task(variant: str, window: str, block: str, taps: str, path: str, zones: Dict[int, int], out: str,
          problem: str = "cap", chunk: Optional[int] = None, s: Optional[int] = None,
          span: Optional[int] = None, boundary: str = "ideal") -> Dict[str, Any]:
    import warnings
    warnings.filterwarnings("ignore")
    from experiments.ch_12_case3_sts_support import k3_swp2_cap as ka
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    t0 = time.perf_counter()
    snap = _snapshot(path)
    f = Path(out) / _sub(problem) / _fname(variant, window, block, taps, chunk, s)
    tag = dict(variant=variant, group=v2.ALL[variant]["group"], window=window, block=block,
               taps=taps, shift_pu=list(BLOCKS[block]))
    if s is not None:
        tag["tap_offset"] = s
    try:
        var = v2.apply(snap, variant, zones)
        var["boundary_shift_pu"] = shift_map(block)
        var["boundary_taps"] = taps
        if boundary != "ideal":
            var["boundary_model"] = boundary
        if s is not None:
            var["tap_offset"] = s
        fn = dict(e4=ka.e4, frontier=ka.frontier, region=ka.region, body=ka.body, maxbody=ka.maxbody,
                  maxbody_common=ka.maxbody, maxregion=ka.maxregion, maxaxes=ka.maxaxes).get(problem, ka.capability)
        kw = dict(chunk=chunk, n_chunks=BODY_CHUNKS) if problem == "body" else {}
        if problem in MAXBODY_PROBLEMS:
            kw = dict(chunk=chunk, n_chunks=MAXBODY_CHUNKS, mode=MAXBODY_PROBLEMS[problem], span=span)
        if problem == "maxregion":
            kw = dict(chunk=chunk, n_chunks=MAXREGION_CHUNKS, mode="individual", span=span)
        if problem == "maxaxes":
            kw = dict(mode="individual", span=span)
        res = fn(var, label=_fname(variant, window, block, taps, None, s)[:-5], verbose=False,
                 ref_trafos=[int(t) for t in snap["hv"].coupling_trafo_indices], **kw)
        res.update(status="done", **tag)
    except ka.TapOffsetClipped as exc:                   # plan § 2a: recorded, not solved
        res = dict(status="clipped", error=str(exc)[:300], **tag)
    except Exception as exc:  # noqa: BLE001 -- recorded as an outcome
        res = dict(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}", **tag)
    res["wall_s"] = time.perf_counter() - t0
    f.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return dict(variant=variant if chunk is None else f"{variant}#{chunk}", window=window,
                block=f"{block}:{taps}" + ("" if s is None else f":s{s:+d}"), status=res["status"],
                wall_s=res["wall_s"], error=res.get("error"))


def _fname(variant: str, window: str, block: str, taps: str, chunk: Optional[int] = None,
           s: Optional[int] = None) -> str:
    stem = f"{variant}__{window}__{block}__{taps}" + ("" if s is None else f"__s{s:+d}")
    return f"{stem}.json" if chunk is None else f"{stem}__c{chunk}.json"


def task_list(variants: Sequence[str], windows: Sequence[str], blocks: Sequence[tuple],
              chunks: Sequence[Optional[int]] = (None,),
              offsets: Sequence[Optional[int]] = (None,)) -> List[tuple]:
    """(variant, window, block, taps, chunk, s); unequal blocks only for variants
    with the three reference couplers (plan § 1)."""
    return [(v, w, b, t, c, s) for w in windows for b, t in blocks for s in offsets for v in variants
            for c in chunks if not (is_unequal(b) and coupler_variant(v))]


def _sub(problem: str) -> str:
    return {"e4": "cap_e4", "frontier": "cap_frontier", "region": "cap_region",
            "body": "cap_body", "maxbody": "cap_maxbody", "maxbody_common": "cap_maxbody_common",
            "maxregion": "cap_maxregion", "maxaxes": "cap_maxaxes"}.get(problem, "cap")


def simulate(out: Path, ops: Dict[str, Any], variants: Sequence[str], windows: Sequence[str],
             jobs: int, problem: str = "cap", blocks: Sequence[tuple] = (ZERO_BLOCK,),
             offsets: Sequence[Optional[int]] = (None,)) -> Dict[str, int]:
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    (out / _sub(problem)).mkdir(parents=True, exist_ok=True)
    zfile = out / "zones.json"
    if zfile.exists():
        zones = {int(k): int(v) for k, v in json.loads(zfile.read_text("utf-8")).items()}
    else:
        zones = v2.zones(_snapshot(ops[ZONE_WINDOW]["path"]))
        zfile.write_text(json.dumps(zones, indent=1), encoding="utf-8")
    for w in windows:                                    # guard before anything is solved
        v2.guard(_snapshot(ops[w]["path"]), zones, variants)
    print(f"guard: {len(variants)} variants x {len(windows)} windows controlled; zones {zones}", flush=True)
    chunks = (list(range(BODY_CHUNKS)) if problem == "body" else
              list(range(MAXBODY_CHUNKS)) if problem in MAXBODY_PROBLEMS else
              list(range(MAXREGION_CHUNKS)) if problem == "maxregion" else [None])
    every = task_list(variants, windows, blocks, chunks, offsets)
    tasks = [t for t in every if not (out / _sub(problem) / _fname(*t)).exists()]
    print(f"{len(tasks)} tasks ({len(every)} in the design, {len(blocks)} blocks"
          + ("" if list(offsets) == [None] else f", tap offsets {list(offsets)}") + f"), {jobs} workers",
          flush=True)
    counts: Dict[str, int] = {}
    if jobs <= 1:
        results = (_task(v, w, b, t, ops[w]["path"], zones, str(out), problem, c, s, TAP_SPAN, BOUNDARY)
                   for v, w, b, t, c, s in tasks)
        for r in results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            print(f"  {r['variant']}__{r['window']}__{r['block']}: {r['status']} {r['wall_s']:.0f} s "
                  f"{r['error'] or ''}", flush=True)
        return counts
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_task, v, w, b, t, ops[w]["path"], zones, str(out), problem, c, s, TAP_SPAN, BOUNDARY)
                for v, w, b, t, c, s in tasks]
        for k, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            print(f"  [{k}/{len(tasks)}] {r['variant']}__{r['window']}__{r['block']}: {r['status']} "
                  f"{r['wall_s']:.0f} s {r['error'] or ''}", flush=True)
    return counts


def _bind_class(binding: Optional[Sequence[str]]) -> str:
    if binding is None:
        return "none"
    kinds = []
    if any(b.startswith("bus") for b in binding):
        kinds.append("voltage")
    if any(b.startswith("line") for b in binding):
        kinds.append("line")
    if any(b.startswith("trafo3w") for b in binding):
        kinds.append("winding")
    if not kinds and any(b.startswith("ibg") for b in binding):
        kinds.append("device")
    return "+".join(kinds) or "none"


def _head(d: Dict[str, Any]) -> Dict[str, Any]:
    """Leading table columns of one task record: variant, window and the
    boundary block.  A record of a run before K3-SWP2-B has no block: it is the
    zero shift with taps held."""
    block, taps = d.get("block", ZERO_BLOCK[0]), d.get("taps", ZERO_BLOCK[1])
    b = d.get("boundary") or {}
    out = dict(variant=d["variant"], group=d["group"], window=d["window"], block=block,
               shift_pu=" ".join(f"{v:+.2f}" for v in d.get("shift_pu", BLOCKS.get(block, ()))),
               taps=taps, base_admissible=b.get("base_admissible"), zero_feasible=b.get("zero_feasible"),
               vm_mon_min_base=b.get("vm_mon_min_base"), vm_mon_max_base=b.get("vm_mon_max_base"))
    if "tap_offset" in d:                                # K3-SWP2-T: offset state, flows by reference position
        pos = d.get("positions") or []
        dq = b.get("dq_tap_offset") or []
        out.update(tap_offset=d["tap_offset"], clipped=b.get("clipped", d.get("status") == "clipped"),
                   base_admissible_offset=b.get("base_admissible"),
                   dq_tap_offset_sum=(float(sum(dq)) if dq else None),
                   **{f"dq_tap_offset_{k + 1}": (dq[pos.index(k)] if k in pos and dq else None)
                      for k in range(4)})
    return out


def _ratios(rows: List[Dict[str, Any]], key, val: str) -> None:
    """``over_ref``: to ref at the same window, block, taps (and tap offset);
    ``over_c0``: to the same variant and window at c+0.00:held (same offset).
    With a tap offset also ``over_s0`` (the same task at s = 0) and
    ``over_c0_s0`` (the same variant at c+0.00:held, s = 0)."""
    ok = [r for r in rows if r["kind"] not in ("failed", "clipped")]
    so = (lambda r: (r.get("tap_offset"),))
    ref = {(r["window"], r["block"], r["taps"]) + so(r) + key(r): r[val] for r in ok if r["variant"] == "ref"}
    c0 = {(r["variant"], r["window"]) + so(r) + key(r): r[val] for r in ok
          if (r["block"], r["taps"]) == ZERO_BLOCK}
    has_s = any("tap_offset" in r for r in ok)
    s0 = {(r["variant"], r["window"], r["block"], r["taps"]) + key(r): r[val] for r in ok
          if r.get("tap_offset") == 0}

    def _q(x, y):
        return x / y if y not in (None, 0) and x is not None else None

    for r in ok:
        r0 = ref.get((r["window"], r["block"], r["taps"]) + so(r) + key(r))
        z0 = c0.get((r["variant"], r["window"]) + so(r) + key(r))
        r["ref_value"] = r0
        r["over_ref"] = _q(r[val], r0)
        r["c0_value"] = z0
        r["over_c0"] = _q(r[val], z0)
        if has_s:
            a = s0.get((r["variant"], r["window"], r["block"], r["taps"]) + key(r))
            b = s0.get((r["variant"], r["window"]) + ZERO_BLOCK + key(r))
            r["s0_value"], r["over_s0"] = a, _q(r[val], a)
            r["c0_s0_value"], r["over_c0_s0"] = b, _q(r[val], b)


def tables(out: Path, sub: str = "cap") -> List[Dict[str, Any]]:
    """One row per (variant, window, block, problem): value, binding class,
    ratios (from ``sub``: cap/ or cap_frontier/, whose records carry the same rows)."""
    rows = []
    for f in sorted((out / sub).glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            rows.append(dict(_head(d), kind="clipped" if d.get("status") == "clipped" else "failed",
                             error=d.get("error")))
            continue
        for r in d["rows"]:
            rows.append(dict(_head(d), kind=r["kind"],
                             sign=r["sign"], transformer=r["transformer"], value=r["value"],
                             n_accepted=r["n_accepted"], n_starts=r["n_starts"], spread=r["spread"],
                             binding_class=_bind_class(r["binding"]),
                             binding=";".join(r["binding"] or []),
                             winding_max=(r["accept"] or {}).get("winding_loading_max"),
                             line_max=(r["accept"] or {}).get("line_loading_max"),
                             v_margin=(r["accept"] or {}).get("v_margin_min"),
                             vm_ext_dev=r.get("vm_ext_dev"),
                             reason=r["reason"], n_ibg_active=d["n_ibg_active"]))
    _ratios(rows, lambda r: (r["kind"], r["sign"], r["transformer"]), "value")
    return rows


def write_table_e4(out: Path) -> Path:
    """One row per (variant, window, E4 problem): RMS and largest voltage
    displacement (1e-3 pu) and the ratio of the RMS to ref."""
    rows = []
    for f in sorted((out / "cap_e4").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            rows.append(dict(_head(d), kind="failed", error=d.get("error")))
            continue
        for r in d["rows"]:
            rows.append(dict(_head(d), kind="E4",
                             transformer=r["transformer"], amount=r["amount"], rms_e3pu=r["rms_e3pu"],
                             max_e3pu=r["max_e3pu"], n_accepted=r["n_accepted"], n_starts=r["n_starts"],
                             binding_class=_bind_class(r["binding"]), reason=r["reason"]))
    _ratios(rows, lambda r: (r["transformer"], r["amount"]), "rms_e3pu")
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    f = out / "swp2_e4.csv"
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {f} ({len(rows)} rows)")
    return f


def write_table_frontier(out: Path) -> Path:
    """Capability table (swp2_capability.csv) and one row per (variant, window,
    direction, fraction) of the voltage-displacement frontier (swp2_frontier.csv)."""
    write_table(out, sub="cap_frontier")
    rows = []
    for f in sorted((out / "cap_frontier").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            continue
        for r in d["frontier"]:
            rows.append(dict(_head(d), kind=r["kind"],
                             sign=r["sign"], transformer=r["transformer"], fraction=r["fraction"],
                             amount=r["amount"], rms_e3pu=r["rms_e3pu"], max_e3pu=r["max_e3pu"],
                             n_accepted=r["n_accepted"], binding_class=_bind_class(r["binding"]),
                             reason=r["reason"]))
    return _write(out / "swp2_frontier.csv", rows)


def write_table_region(out: Path) -> Path:
    """One row per (variant, window, transformer pair, direction): the support
    point of the 2-D capability region (swp2_region.csv)."""
    rows = []
    for f in sorted((out / "cap_region").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            continue
        for r in d["rows"]:
            rows.append(dict(_head(d), ta=r["ta"], tb=r["tb"],
                             angle_deg=r["angle_deg"], dqa=r["dqa"], dqb=r["dqb"], n_accepted=r["n_accepted"],
                             binding_class=_bind_class(r["binding"]), reason=r["reason"]))
    return _write(out / "swp2_region.csv", rows)


def _write(f: Path, rows: List[Dict[str, Any]]) -> Path:
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {f} ({len(rows)} rows)")
    return f


WRITERS = {}


def write_table(out: Path, sub: str = "cap") -> Path:
    rows = tables(out, sub)
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    f = out / "swp2_capability.csv"
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {f} ({len(rows)} rows)")
    if any("tap_offset" in r for r in rows):
        write_table_tapoff(out, rows)
        write_table_window(out)
    return f


def tapoff_summary(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """K3-SWP2-T, plan § 1: C_tap = the extreme over the tap offsets s of the
    capability measured against the pre-tap base (s = 0 included, so C_tap is
    at least the held value), once over all s and once over the s whose
    zero-request state at taps0 + s is admissible; s* and the ratios to the
    held value (s = 0) and to C_tap at c+0.00."""
    grp: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        if r["kind"] in ("failed", "clipped") or "tap_offset" not in r:
            continue
        grp.setdefault((r["variant"], r["window"], r["block"], r["taps"], r["kind"], r["sign"],
                        r["transformer"]), []).append(r)
    out = []
    for (v, w, b, t, kind, sign, tr), rs in grp.items():
        rs = sorted(rs, key=lambda r: r["tap_offset"])
        ok = [r for r in rs if r["value"] is not None]
        adm = [r for r in ok if r.get("base_admissible_offset")]
        held = next((r["value"] for r in rs if r["tap_offset"] == 0), None)

        def best(cands):
            if not cands:
                return None, None, None
            r = max(cands, key=lambda r: sign * r["value"])
            return r["value"], r["tap_offset"], r["binding_class"]

        c, s_star, bc = best(ok)
        ca, sa, _ = best(adm)
        out.append(dict(variant=v, window=w, block=b, taps=t, kind=kind, sign=sign, transformer=tr,
                        held=held, C_tap=c, s_star=s_star, binding_class_star=bc, C_tap_adm=ca, s_star_adm=sa,
                        over_held=(c / held if held not in (None, 0) and c is not None else None),
                        n_s=len(rs), n_value=len(ok), s_admissible=" ".join(f"{r['tap_offset']:+d}" for r in adm),
                        **{f"v_s{r['tap_offset']:+d}": r["value"] for r in rs}))
    c0 = {(r["variant"], r["window"], r["kind"], r["sign"], r["transformer"]): r for r in out
          if (r["block"], r["taps"]) == ZERO_BLOCK}
    for r in out:
        z = c0.get((r["variant"], r["window"], r["kind"], r["sign"], r["transformer"]))
        for k in ("held", "C_tap", "C_tap_adm"):
            x, y = r[k], (z or {}).get(k)
            r[f"{k}_over_c0"] = x / y if y not in (None, 0) and x is not None else None
    return out


def write_table_tapoff(out: Path, rows: Optional[List[Dict[str, Any]]] = None) -> Path:
    return _write(out / "swp2_tapoff.csv", tapoff_summary(rows if rows is not None else tables(out)))


def window_summary(out: Path, sub: str = "cap") -> List[Dict[str, Any]]:
    """K3-SWP2-T window view (author 2026-11-16, daily log 2026-11-15_k3_swp2_tapoff § 4 A):
    per (variant, window, block) the E1 window [E1-, E1+] against the tap
    offset s, its width W(s) = E1+ - E1-, the widest admissible window W* at
    s* (``edge``: s* at the end of the offsets run), and the re-centred offset
    s_c, at which the mean zero-request MV voltage of the couplers is closest
    to that of the same variant and window at c+0.00, s = 0."""
    import numpy as np
    task: Dict[tuple, Dict[int, Dict[str, Any]]] = {}
    for f in sorted((out / sub).glob("*__s*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done" or "tap_offset" not in d:
            continue
        b = d.get("boundary") or {}
        e1 = {r["sign"]: r for r in d["rows"] if r["kind"] == "E1"}
        imp, exp_ = (e1.get(+1) or {}).get("value"), (e1.get(-1) or {}).get("value")
        task.setdefault((d["variant"], d["window"], d["block"], d["taps"]), {})[int(d["tap_offset"])] = dict(
            imp=imp, exp=exp_, width=(imp - exp_ if imp is not None and exp_ is not None else None),
            adm=bool(b.get("base_admissible")), mv=float(np.mean(b["vm_mv_offset"])) if b.get("vm_mv_offset") else None,
            bind_imp=_bind_class((e1.get(+1) or {}).get("binding")),
            bind_exp=_bind_class((e1.get(-1) or {}).get("binding")))
    rows = []
    for (v, w, blk, t), by_s in sorted(task.items()):
        S = sorted(by_s)
        z = (task.get((v, w) + ZERO_BLOCK) or {}).get(0)
        cand = [s for s in S if by_s[s]["width"] is not None and by_s[s]["adm"]]
        s_star = max(cand, key=lambda s: by_s[s]["width"]) if cand else None
        mv_ok = [s for s in S if by_s[s]["mv"] is not None and z is not None and z["mv"] is not None]
        s_c = min(mv_ok, key=lambda s: (abs(by_s[s]["mv"] - z["mv"]), abs(s))) if mv_ok else None
        h, st, c = by_s.get(0, {}), by_s.get(s_star, {}), by_s.get(s_c, {})
        row = dict(variant=v, window=w, block=blk, taps=t, s_min=S[0], s_max=S[-1],
                   W0=h.get("width"), imp0=h.get("imp"), exp0=h.get("exp"),
                   W_star=st.get("width"), s_star=s_star, edge=s_star in (S[0], S[-1]),
                   imp_star=st.get("imp"), exp_star=st.get("exp"),
                   bind_imp_star=st.get("bind_imp"), bind_exp_star=st.get("bind_exp"),
                   s_c=s_c, dmv_c=(c["mv"] - z["mv"]) if s_c is not None else None,
                   W_c=c.get("width"), imp_c=c.get("imp"), exp_c=c.get("exp"),
                   s_admissible=" ".join(f"{s:+d}" for s in S if by_s[s]["adm"]),
                   **{f"W_s{s:+d}": by_s[s]["width"] for s in S})
        rows.append(row)
    c0 = {(r["variant"], r["window"]): r for r in rows if (r["block"], r["taps"]) == ZERO_BLOCK}

    def _q(x, y):
        return x / y if y not in (None, 0) and x is not None else None

    for r in rows:
        z = c0.get((r["variant"], r["window"]), {})
        r.update(W0_over_c0=_q(r["W0"], z.get("W0")), W_star_over_c0=_q(r["W_star"], z.get("W_star")),
                 W_c_over_c0s0=_q(r["W_c"], z.get("W0")), imp_c_over_c0s0=_q(r["imp_c"], z.get("imp0")),
                 exp_c_over_c0s0=_q(r["exp_c"], z.get("exp0")), imp0_over_c0=_q(r["imp0"], z.get("imp0")),
                 exp0_over_c0=_q(r["exp0"], z.get("exp0")))
    return rows


def write_table_window(out: Path) -> Path:
    return _write(out / "swp2_window.csv", window_summary(out))


def write_table_body(out: Path) -> Path:
    """One row per (variant, window, direction): the support point of the 3-D
    capability body of transformers 1-3 (swp2_body.csv)."""
    rows = []
    for f in sorted((out / "cap_body").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            continue
        for r in d["rows"]:
            dq = r["dq"] or [None] * 3
            rows.append(dict(_head(d), i=r["i"],
                             cx=r["d"][0], cy=r["d"][1], cz=r["d"][2], dq1=dq[0], dq2=dq[1], dq3=dq[2],
                             n_accepted=r["n_accepted"], binding_class=_bind_class(r["binding"]),
                             binding=";".join(r["binding"] or []), reason=r["reason"]))
    rows.sort(key=lambda r: (r["variant"], r["window"], r["block"], r["taps"], r.get("tap_offset") or 0, r["i"]))
    return _write(out / "swp2_body.csv", rows)


def write_table_maxbody(out: Path) -> Path:
    """One row per (variant, window, mode, direction): the support point of the
    maximum deliverable shape with continuous taps, its tap offsets, and the
    support point re-solved at the rounded offsets (swp2_maxbody.csv)."""
    rows = []
    for sub in ("cap_maxbody", "cap_maxbody_common"):
        for f in sorted((out / sub).glob("*.json")) if (out / sub).exists() else []:
            d = json.loads(f.read_text("utf-8"))
            if d.get("status") != "done":
                continue
            for r in d["rows"]:
                dq = r["dq"] or [None] * 3
                tp = r.get("taps") or [None] * 3
                dqi = r.get("dq_int") or [None] * 3
                ti = r.get("taps_int") or [None] * 3
                rows.append(dict(_head(d), mode=d["mode"], i=r["i"], cx=r["d"][0], cy=r["d"][1], cz=r["d"][2],
                                 dq1=dq[0], dq2=dq[1], dq3=dq[2], tap_s1=tp[0], tap_s2=tp[1], tap_s3=tp[2],
                                 dq1_int=dqi[0], dq2_int=dqi[1], dq3_int=dqi[2],
                                 tap_int1=ti[0], tap_int2=ti[1], tap_int3=ti[2],
                                 n_int_candidates=r.get("n_int_candidates"), n_int_solved=r.get("n_int_solved"),
                                 n_accepted=r["n_accepted"], best_start=r.get("best_start"),
                                 binding_class=_bind_class(r["binding"]),
                                 binding_class_int=_bind_class(r.get("binding_int")),
                                 reason=r["reason"], reason_int=r.get("reason_int", "")))
    rows.sort(key=lambda r: (r["variant"], r["window"], r["mode"], r["i"]))
    axes = []
    for sub in ("cap_maxbody", "cap_maxbody_common"):
        for f in sorted((out / sub).glob("*.json")) if (out / sub).exists() else []:
            d = json.loads(f.read_text("utf-8"))
            if d.get("status") != "done":
                continue
            for r in d.get("axes", []):
                tp = r.get("taps") or [None] * 3
                ti = r.get("taps_int") or [None] * 3
                axes.append(dict(_head(d), mode=d["mode"], kind=r["kind"], sign=r["sign"],
                                 transformer=r["transformer"], value=r["value"], value_int=r["value_int"],
                                 tap_s1=tp[0], tap_s2=tp[1], tap_s3=tp[2],
                                 tap_int1=ti[0], tap_int2=ti[1], tap_int3=ti[2],
                                 n_accepted=r["n_accepted"], binding_class=_bind_class(r["binding"]),
                                 binding_class_int=_bind_class(r.get("binding_int")),
                                 reason=r["reason"], reason_int=r.get("reason_int", "")))
    if axes:
        _write(out / "swp2_maxbody_axes.csv", axes)
    return _write(out / "swp2_maxbody.csv", rows)


def write_table_maxaxes(out: Path) -> Path:
    """One row per (variant, window, E1/E2 problem) with free taps: continuous
    and whole-step value, taps, binding (swp2_maxaxes.csv)."""
    rows = []
    for f in sorted((out / "cap_maxaxes").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            rows.append(dict(_head(d), kind="failed", error=d.get("error")))
            continue
        for r in d["rows"]:
            tp = list(r.get("taps") or []) + [None] * 4
            ti = list(r.get("taps_int") or []) + [None] * 4
            rows.append(dict(_head(d), mode=d["mode"], span=d.get("span"), kind=r["kind"], sign=r["sign"],
                             transformer=r["transformer"], value=r["value"], value_int=r["value_int"],
                             **{f"tap_s{k + 1}": tp[k] for k in range(4)}, **{f"tap_int{k + 1}": ti[k] for k in range(4)},
                             n_accepted=r["n_accepted"], binding_class=_bind_class(r["binding"]),
                             reason=r["reason"], reason_int=r.get("reason_int", "")))
    return _write(out / "swp2_maxaxes.csv", rows)


def write_table_maxregion(out: Path) -> Path:
    """One row per (variant, window, pair, direction): the support point of the
    2-D slice of the maximum deliverable shape, continuous and whole-step taps."""
    rows = []
    for f in sorted((out / "cap_maxregion").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("status") != "done":
            continue
        for r in d["rows"]:
            tp = r.get("taps") or [None] * 3
            ti = r.get("taps_int") or [None] * 3
            rows.append(dict(_head(d), mode=d["mode"], span=d.get("span"), ta=r["ta"], tb=r["tb"],
                             angle_deg=r["angle_deg"], dqa=r["dqa"], dqb=r["dqb"], dqa_int=r["dqa_int"],
                             dqb_int=r["dqb_int"], tap_s1=tp[0], tap_s2=tp[1], tap_s3=tp[2],
                             tap_int1=ti[0], tap_int2=ti[1], tap_int3=ti[2], n_accepted=r["n_accepted"],
                             binding_class=_bind_class(r["binding"]), reason=r["reason"],
                             reason_int=r.get("reason_int", "")))
    rows.sort(key=lambda r: (r["variant"], r["window"], r["ta"], r["tb"], r["angle_deg"]))
    return _write(out / "swp2_maxregion.csv", rows)


def _writer(problem: str):
    return dict(e4=write_table_e4, frontier=write_table_frontier, region=write_table_region,
                body=write_table_body, maxbody=write_table_maxbody,
                maxbody_common=write_table_maxbody, maxregion=write_table_maxregion,
                maxaxes=write_table_maxaxes).get(problem, write_table)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ops", type=Path, help="ops.json of k3_ops.py (run 0004)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--windows", default=",".join(WINDOWS))
    ap.add_argument("--variants", default="", help="subset (development only)")
    ap.add_argument("--dev-out", type=Path, default=None, help="development folder, no thesis run")
    ap.add_argument("--run-dir", default=None, help="resume this thesis run")
    ap.add_argument("--note", default="")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--table", type=Path, default=None, help="write swp2_capability.csv; no solving")
    ap.add_argument("--problem", default="cap", choices=("cap", "e4", "frontier", "region", "body", "maxbody", "maxbody_common", "maxregion", "maxaxes"),
                    help="cap: E1-E3; e4: minimum voltage displacement (design D-a amounts); "
                         "frontier: E1-E3 and d_V at 25-100 %% of each extreme; region: 2-D capability "
                         "regions of every transformer pair")
    ap.add_argument("--set", default="main",
                    choices=("main", "new", "grid", "region", "body", "relay", "bregion", "rob", "tbody", "maxbody", "maxbody2", "ts"),
                    help="variant set: main (registry), new (added 2026-11-13), grid (impedance x Q "
                         "range), region (subset for the 2-D regions), relay / bregion (K3-SWP2-B), rob "
                         "(K3-ROB declaration check: line and coupler outages), tbody (K3-SWP2-T: body at "
                         "tap offsets), maxbody / maxbody2 (maximum deliverable shape with free taps)")
    ap.add_argument("--blocks", default="main",
                    help="boundary blocks: main (8 blocks, taps held), relay (7 non-zero blocks, coupler "
                         "relays re-settle), tapoff (c-0.02, c+0.00, c+0.02 held), zero (c+0.00 held), "
                         "or <block>:<taps>,... (with --dev-out only)")
    ap.add_argument("--boundary", default="ideal", choices=("ideal", "ts"),
                    help="Layer A boundary: ideal sources at the coupler primaries (default) or the "
                         "transmission system included, its machines as ideal sources (zero shift only)")
    ap.add_argument("--tap-span", type=int, default=None,
                    help="maxbody / maxregion: allowed tap travel from the captured position in steps "
                         "(default: the full tap range)")
    ap.add_argument("--tap-offsets", default=None,
                    help="K3-SWP2-T: common offset of all coupler tap positions in steps, applied after "
                         "the boundary shift; common3 = -3..+3, common6 = -6..+6 or a comma list (problem cap "
                         "or body, taps held). "
                         "Default: no offset axis")
    a = ap.parse_args(argv)
    if a.table is not None:
        _writer(a.problem)(a.table)
        return
    if a.ops is None:
        ap.error("--ops is required")
    from experiments.ch_12_case3_sts_support import swp2_variants as v2
    from experiments.ch_12_case3_sts_support.k3_cost import resolve_paths
    ops = resolve_paths(json.loads(a.ops.read_text(encoding="utf-8")), a.ops)
    windows = [w.strip() for w in a.windows.split(",") if w.strip()]
    sets_ = dict(main=list(v2.VARIANTS), new=list(v2.NEW_2026_11_13), grid=list(v2.GRID),
                 region=list(REGION_SET), body=list(BODY_SET), relay=list(RELAY_SET),
                 bregion=list(BREGION_SET), rob=list(ROB_SET), tbody=list(TBODY_SET),
                 maxbody=list(MAXBODY_SET), maxbody2=list(MAXBODY2_SET), ts=list(TS_SET))
    variants = [v.strip() for v in a.variants.split(",") if v.strip()] or sets_[a.set]
    unknown = sorted(set(variants) - set(v2.ALL))
    if unknown:
        ap.error(f"unknown variants {unknown}")
    if a.boundary != "ideal":
        if a.problem not in ("cap", "body", "maxregion", "maxaxes", *MAXBODY_PROBLEMS) or a.blocks != "zero":
            ap.error("--boundary ts only with --blocks zero and the cap / body / maxbody / maxregion problems")
        global BOUNDARY
        BOUNDARY = a.boundary
    if a.tap_span is not None:
        if a.problem not in (*MAXBODY_PROBLEMS, "maxregion", "maxaxes"):
            ap.error("--tap-span only with the maxbody / maxregion / maxaxes problems")
        global TAP_SPAN
        TAP_SPAN = int(a.tap_span)
    if a.problem in ("body", "maxregion", *MAXBODY_PROBLEMS) and a.windows == ",".join(WINDOWS):
        windows = ["W6"]                                 # the body is computed at W6 only
    if a.dev_out is None and (a.variants or (tuple(windows) != WINDOWS and a.problem not in ("body", "maxregion", *MAXBODY_PROBLEMS))):
        ap.error("--variants/--windows only with --dev-out")
    if a.dev_out is None and a.blocks not in BLOCK_PRESETS:
        ap.error("a --blocks list only with --dev-out")
    try:
        blocks = parse_blocks(a.blocks)
        offsets = parse_tap_offsets(a.tap_offsets)
    except ValueError as exc:
        ap.error(str(exc))
    tapoff = offsets != [None]
    if tapoff and (a.problem not in ("cap", "body") or any(t != "held" for _, t in blocks)):
        ap.error("--tap-offsets only with --problem cap or body and taps held")

    def _go(out: Path) -> Dict[str, int]:
        (out / "ops.json").write_text(json.dumps({w: ops[w] for w in windows}, indent=1, default=str),
                                      encoding="utf-8")
        (out / "variants.json").write_text(json.dumps(
            {n: dict(v, edits=[[e, kw] for e, kw in v["edits"]],
                     fields=sorted(f"{t}.{c}" for t, c in v2.allowed_fields(n)))
             for n, v in v2.ALL.items() if n in variants}, indent=1, default=list), encoding="utf-8")
        counts = simulate(out, ops, variants, windows, a.jobs, a.problem, blocks, offsets)
        _writer(a.problem)(out)
        return counts

    if a.dev_out is not None:
        a.dev_out.mkdir(parents=True, exist_ok=True)
        print("done:", _go(a.dev_out))
        return
    from experiments.ch_11_case2_multisystem import variants as _v
    from experiments.thesis_runs import start_thesis_run
    from experiments.ch_12_case3_sts_support import k3_swp2_cap as ka, opf_rect as orc
    snap = _snapshot(ops[windows[0]]["path"])
    bshift = list(blocks) != [ZERO_BLOCK]
    tap_param = {} if not tapoff else {
        "tap_offset": "common offset of all coupler tap positions in steps, applied after the boundary "
                      "shift; capability measured against the base flows at the captured taps "
                      "(q_base_taps0); s = 0 included, so C_tap >= C_held",
        "tap_offsets": offsets}
    with start_thesis_run(
            __file__, target=TARGET_TAPOFF if tapoff else TARGET,
            feeds=FEEDS_TAPOFF if tapoff else (FEEDS_BSHIFT if bshift else FEEDS), config=snap["config"],
            paramset=_v.PARAMSET,
            parameters={
                "sts": snap["sts_id"], "ops": {w: ops[w].get("start") for w in windows},
                "layer": "A: network capability by AC-OPF, no controller" + (
                    "; E4 minimum voltage displacement" if a.problem == "e4" else ""),
                "model": "opf_rect: rectangular AC power flow on pandapower Ybus/Yf/Yt, three boundary "
                         "sources fixed, ZIP loads, IBG Q in the plant envelope at fixed P, band on the "
                         "controller's monitored buses, line and winding current <= 100 %, taps and banks held",
                "solver": f"Ipopt (IDAES ext. 3.4.2) from starts {list(ka.STARTS)}; acceptance by an "
                          "independent pandapower power flow (metrics_sts rule)",
                "problems": ("E4: min sum of (|V|-|V0|)^2 over the monitored buses for a fixed change, "
                             f"+/-{ka.E4_TOTAL_MVAR} Mvar total (split free) and +/-{ka.E4_SINGLE_MVAR} Mvar "
                             "at one transformer (others held); amounts = design D-a recommendation"
                             if a.problem == "e4" else
                             ("maximum deliverable shape: 3-D body (192 directions, transformers 1-3) with the "
                              "coupler tap offsets as continuous OPF variables over the full tap range ("
                              + MAXBODY_PROBLEMS[a.problem] + "), against the base flows at the captured taps; "
                              "each support point re-solved with the IBGs only at the offsets rounded to whole "
                              "steps (dq_int); starts: the six IBG starts at the captured taps, common offsets "
                              f"{list(ka.TAP_START_OFFSETS)} and a direction-aware offset of {ka.TAP_START_DIR} steps")
                             if a.problem in MAXBODY_PROBLEMS else
                             ("2-D slices of the maximum deliverable shape: for each transformer pair, the "
                              "third held at the pre-tap flow, the extreme change in 24 directions with the "
                              "coupler tap offsets as continuous OPF variables; whole-step check as maxbody")
                             if a.problem == "maxregion" else
                             ("E1 +/- and E2 j +/- (others held at the pre-tap flows) with the coupler tap offsets "
                              "as continuous OPF variables (individual), whole-step check as maxbody")
                             if a.problem == "maxaxes" else
                             "E1 +/- sum of interface Q (split free); E2 j+/- one transformer, others held "
                             f"+/-{ka.HOLD_TOL_MVAR} Mvar; E3 j+/- one transformer, others free"),
                "variants": {n: dict(group=v["group"], label=v["label"],
                                     edits=[[e, kw] for e, kw in v["edits"]])
                             for n, v in v2.ALL.items() if n in variants},
                "set": a.set,
                "blocks": {f"{b}:{t}": dict(shift_pu=list(BLOCKS[b]), taps=t) for b, t in blocks},
                "shift": "source |V| at the coupler primaries, angles kept, entry j = reference "
                         "transformer j; a common block also shifts an added fourth coupler; unequal "
                         "blocks only for variants with the three reference couplers",
                "relay": "coupler DiscreteTapControls only (MV side, band oltc_init_v_target_pu +/- "
                         "coupler_relay_tol_pu, created on the isolated net), one run_control power "
                         "flow with IBG Q at the captured outputs, then held",
                "zones": f"1-Mvar injection probes on the {ZONE_WINDOW} reference at zero shift",
                **tap_param,
                "boundary_model": ("ideal sources at the coupler primaries" if BOUNDARY == "ideal" else
                                   "TS included: the captured full benchmark net, every in-service TS machine an "
                                   "ideal source at its captured |V| and angle, other STSs at their captured "
                                   "outputs (k3_swp2_cap.ts_model_net)"),
                **({"tap_span": TAP_SPAN, "tap_span_meaning": "allowed tap travel from the captured position "
                    "(steps); None = the full tap range"} if a.problem in (*MAXBODY_PROBLEMS, "maxregion", "maxaxes") else {}),
                "s_base_mva": orc.S_BASE, "jobs": a.jobs, "host": socket.gethostname()},
            time_series="2 captured anchors W6, W2 (run 0004), profiles held (fixed boundary)",
            note=a.note, tag=a.tag, resume=a.run_dir) as run:
        counts = _go(run.root)
        run.describe_output(f"{_sub(a.problem)}/", "<variant>__<window>__<block>__<taps>"
                            + ("__s<+n>" if tapoff else "") + ".json: Layer A "
                            "problems, every start, accepted optimum, binding limits, acceptance power "
                            "flow, boundary block and zero-request state"
                            + ("; tap offset, pre-tap and offset base flows" if tapoff else ""))
        if tapoff and a.problem == "cap":
            run.describe_output("swp2_tapoff.csv", "C_tap per variant, window, block and problem: extreme "
                                "over the tap offsets (all s, admissible s), s*, ratios to held and c+0.00")
            run.describe_output("swp2_window.csv", "E1 window per variant, window and block: width against s, "
                                "widest admissible window W* at s* (edge flag), re-centred offset s_c, ratios")
        run.describe_output("zones.json", "STS bus -> coupler position (transformer zone)")
        run.describe_output("variants.json", "variant registry (swp2_variants.VARIANTS)")
        run.describe_output(dict(e4="swp2_e4.csv", frontier="swp2_frontier.csv, swp2_capability.csv",
                                 region="swp2_region.csv", body="swp2_body.csv",
                                 maxbody="swp2_maxbody.csv", maxbody_common="swp2_maxbody.csv",
                                 maxregion="swp2_maxregion.csv", maxaxes="swp2_maxaxes.csv").get(
                                     a.problem, "swp2_capability.csv"),
                            "one row per variant, window and problem")
        print("done:", counts)


if __name__ == "__main__":
    main()
