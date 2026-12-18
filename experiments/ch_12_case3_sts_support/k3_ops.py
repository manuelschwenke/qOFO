#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_12_case3_sts_support/k3_ops.py
=============================================

Operating points of the fixed-boundary campaigns (K3-CAP / K3-COST / K3-SWP,
thesis ``ch:case_sts:boundary``): one captured state of the selected STS per
design window W1--W6 (``tuning/scenarios_mc_v2.CONDITIONS``).

Each OP is the interconnected benchmark under the Case-2 cascade (``O3``,
``experiments/ch_11_case2_multisystem/variants.py``), undisturbed, started at
the window start and captured after ``ANCHOR_MIN`` of closed-loop operation
(:func:`sts_boundary.capture_op`; unit commitment over the 12-h window).  The
summary records what K3-COST needs to pick its importing and exporting OP:
the interface P/Q vector, its sums, the coupler taps and the STS voltage range;
and what K3-CAP needs: the CAIR declared at the anchor and its ingredients
(sensitivity, IBG Q, IBG Q bounds), from which the joint edge is computed.

Run (``python -X utf8``: the runner prints non-cp1252 characters):

    python -X utf8 -m experiments.ch_12_case3_sts_support.k3_ops --jobs 6 --note "..."  # thesis run
    python -X utf8 -m experiments.ch_12_case3_sts_support.k3_ops --out <dir> --jobs 6   # development
    python -X utf8 -m experiments.ch_12_case3_sts_support.k3_ops --out <dir> --augment  # older ops.json

Without ``--out`` the capture is a thesis run (``start_thesis_run``, target
``ch:case_sts:boundary``); its ``ops.json`` is the ``--ops`` input of K3-CAP,
K3-COST and K3-SWP.

Author: Manuel Schwenke / Claude Code (2026-11-09)
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

#: Closed-loop operation before the capture [min].  Provisional; long enough
#: for the start-up tap moves (start-up exemption 900 s in the tuning) and a
#: few TS dispatches.
ANCHOR_MIN = 30.0
WINDOWS = ("W1", "W2", "W3", "W4", "W5", "W6")


def window_start(name: str):
    from tuning.scenarios_mc_v2 import CONDITIONS
    for row in CONDITIONS:
        if row[0] == name:
            return row[1]
    raise KeyError(name)


def op_config(window: str, anchor_min: float = ANCHOR_MIN):
    from experiments.ch_11_case2_multisystem import variants as _v
    cfg = _v.resolved("O3", int(np.ceil(anchor_min)) + 1)
    return dataclasses.replace(cfg, start_time=window_start(window), verbose=0)


def anchor_cair(snap: Dict, net_iso) -> Dict:
    """CAIR as the controller declares it at the anchor (noisy packet, the
    run's noise seed), on a copy so the stored controller stays untouched,
    plus what it is computed from (:func:`sts_boundary.cair_ingredients`).
    The declared intervals set the amplitude grid of K3-CAP; the ingredients
    give its joint edge."""
    import copy
    from core.measurement import measure_zone_dso
    from core.measurement_noise import MeasurementNoiseModel
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    ctrl = copy.deepcopy(snap["controller"])
    meas = MeasurementNoiseModel(snap["config"].measurement_noise).apply(
        measure_zone_dso(net_iso, ctrl.config, snap["step"] + 1), net_iso,
        sample_id=("control", snap["step"] + 1))
    cap = ctrl.generate_capability_message(
        target_controller_id=f"tso_zone_{snap['hv'].zone}", measurement=meas)
    return dict(cair_dmin=np.asarray(cap.q_min_mvar, float).tolist(),
                cair_dmax=np.asarray(cap.q_max_mvar, float).tolist(),
                cair_ingredients=sb.cair_ingredients(ctrl, meas, cap))


def capture_one(window: str, sts_id: str, out: str, anchor_min: float = ANCHOR_MIN) -> Dict:
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    snap = sb.capture_op(op_config(window, anchor_min), sts_id, 60.0 * anchor_min)
    path = Path(out) / f"{window}_{sts_id}.pkl"
    sb.save_op(snap, path)
    net_iso = sb.isolate(snap)
    sb.make_plant(net_iso, snap["config"]).advance()
    rep = sb.reproduction_check(snap, net_iso)
    trafos = [int(t) for t in snap["hv"].coupling_trafo_indices]
    iface = sb._iface(net_iso, trafos)
    inner = sb.sts_buses(net_iso, snap["hv"])["inner"]
    vm = net_iso.res_bus.loc[inner, "vm_pu"].astype(float)
    cair = anchor_cair(snap, net_iso)
    ctrl = snap["controller"]
    return dict(window=window, sts_id=sts_id, path=str(path), step=snap["step"],
                start=str(snap["config"].start_time), reproduction=rep,
                p_iface=iface["p"].tolist(), q_iface=iface["q"].tolist(),
                p_sum=float(iface["p"].sum()), q_sum=float(iface["q"].sum()),
                taps=[int(net_iso.trafo3w.at[t, "tap_pos"]) for t in trafos],
                v_min=float(vm.min()), v_max=float(vm.max()), **cair,
                der_p_mw=float(net_iso.res_sgen.loc[list(ctrl.config.der_indices), "p_mw"].sum()),
                der_sn_mva=float(net_iso.sgen.loc[list(ctrl.config.der_indices), "sn_mva"].sum()))


def augment_one(op: Dict) -> Dict:
    """Add the CAIR ingredients to an OP captured before they were recorded;
    the declared intervals must come out unchanged."""
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    snap = sb.load_op(Path(op["path"]))
    net_iso = sb.isolate(snap)
    sb.make_plant(net_iso, snap["config"]).advance()
    cair = anchor_cair(snap, net_iso)
    for k in ("cair_dmin", "cair_dmax"):
        if not np.allclose(cair[k], op[k], atol=1e-6):
            raise RuntimeError(f"{op['window']}: {k} {cair[k]} != recorded {op[k]}")
    return dict(op, cair_ingredients=cair["cair_ingredients"])


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sts", default="DSO_2")
    ap.add_argument("--windows", default=",".join(WINDOWS))
    ap.add_argument("--anchor-min", type=float, default=ANCHOR_MIN)
    ap.add_argument("--out", type=Path, default=None,
                    help="development folder; no thesis run is created")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--augment", action="store_true",
                    help="add the CAIR ingredients to <out>/ops.json from its pickles; no capture")
    ap.add_argument("--note", default="")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)
    if a.out is None:
        if a.augment:
            ap.error("--augment needs --out")
        import socket
        from experiments.ch_11_case2_multisystem import variants as _v
        from experiments.thesis_runs import start_thesis_run
        wins = [w.strip() for w in a.windows.split(",") if w.strip()]
        with start_thesis_run(
                __file__, target="ch:case_sts:boundary", feeds=["fig:case_sts:capability"],
                config=op_config(wins[0], a.anchor_min), paramset=_v.PARAMSET,
                parameters={"sts": a.sts, "windows": {w: str(window_start(w)) for w in wins},
                            "anchor": f"O3, undisturbed, {a.anchor_min:g} min after window start",
                            "cair": "declared at the anchor (noisy packet, run seed) + ingredients",
                            "jobs": a.jobs, "host": socket.gethostname()},
                time_series=f"{len(wins)} window starts (tuning/scenarios_mc_v2.CONDITIONS), "
                            f"{a.anchor_min:g} min closed loop each",
                note=a.note, tag=a.tag) as run:
            _capture(a, run.root)
            run.describe_output("ops.json", "per OP: pickle path, reproduction check, interface P/Q, "
                                            "taps, STS voltage range, CAIR intervals and ingredients")
            run.describe_output("<W>_<STS>.pkl", "captured snapshot (sts_boundary.save_op)")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if a.augment:
        ops = json.loads((a.out / "ops.json").read_text(encoding="utf-8"))
        with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            futs = {w: ex.submit(augment_one, o) for w, o in ops.items() if "error" not in o}
            for w, f in futs.items():
                ops[w] = f.result()
                print(w, "augmented", flush=True)
        with open(a.out / "ops.json", "w", encoding="utf-8") as fh:
            json.dump(ops, fh, indent=2)
        return
    _capture(a, a.out)


def _capture(a: argparse.Namespace, out: Path) -> None:
    wins = [w.strip() for w in a.windows.split(",") if w.strip()]
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = {w: ex.submit(capture_one, w, a.sts, str(out), a.anchor_min) for w in wins}
        summary = {}
        for w, f in futs.items():
            try:
                summary[w] = f.result()
            except Exception as exc:       # an OP without a PF solution is an outcome
                summary[w] = dict(window=w, error=f"{type(exc).__name__}: {exc}")
            print(w, json.dumps(summary[w].get("reproduction", summary[w].get("error"))), flush=True)
    with open(out / "ops.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
