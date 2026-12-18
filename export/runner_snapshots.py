"""
export/runner_snapshots.py
==========================
Dynamic snapshots taken from the runner's own initial state, for the
PowerFactory resync of 2026-11-27.

``export/make_snapshots.py`` rebuilds the plant by copying the runner's
construction steps.  It was last changed on 2026-10-22, before the merit-order
unit commitment (2026-10-31) and the north+reserved study network
(2026-11-08), so its snapshots no longer equal the state the quasi-static runs
start from.  This module does not copy anything: it runs
:func:`experiments.runners.multi_tso_dso.run_multi_tso_dso` with a
``pre_loop_hook`` that receives the post-Phase-2 state (unit commitment,
DSO_3 x2, droop tags, OLTC/STATCOM init all applied), dumps it and stops the
runner before the first dispatch.

The dumped net is a deep copy with the plant-side controllers removed and
re-solved with the canonical ``SOLVER_OPTIONS`` (``run_control=False``), as
:func:`export.dynamic_snapshot.dump_dynamic_snapshot` requires.  The script
reports how far that controller-free solution lies from the runner's own
state; it must be at solver precision.

Windows: W1-W6 of :data:`tuning.scenarios_mc_v2.CONDITIONS`, configured as in
``experiments/ch_09_parameter_selection/ch_9_4_deadband._config`` (selected
paramset, study network ``MC_NETWORK``, unit commitment over the 12-h design
window).

Usage::

    python -m export.runner_snapshots W1 W2 W3 W4 W5 W6 --out-dir export/snapshots_2026-11-27

Author: Manuel Schwenke / Claude Code (2026-11-27)
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandapower as pp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export.dynamic_snapshot import dump_dynamic_snapshot, verify_roundtrip  # noqa: E402
from export.make_snapshots import SOLVER_OPTIONS, _extend_zone_map_for_dispatch  # noqa: E402
from network.zone_partition import fixed_zone_partition_ieee39  # noqa: E402

#: Unit commitment over the 12-h design window, as in ch_9_4_deadband.
COMMIT_WINDOW_S = 12 * 3600.0


def window_config(name: str):
    """MultiTSOConfig of design window ``name`` (W1-W6), Ch 8 convention."""
    from experiments.ch_09_parameter_selection._ch9_selected_design import (
        SELECTED_PARAMSET, build_selected_config,
    )
    from tuning.scenarios import ScenarioSpec
    from tuning.scenarios_mc_v2 import CONDITIONS, MC_NETWORK

    starts = {n: s for n, s, *_ in CONDITIONS}
    if name not in starts:
        raise ValueError(f"unknown window {name!r}; known: {sorted(starts)}")
    cfg, _prov = build_selected_config(paramset=SELECTED_PARAMSET)
    cfg = dataclasses.replace(
        cfg,
        measurement_noise=dataclasses.replace(cfg.measurement_noise, enabled=False),
        verbose=1,
    )
    sc = ScenarioSpec(name=name, start_time=starts[name], duration_s=3600.0,
                      contingencies=(), scenario=MC_NETWORK, dt_s=20.0)
    return dataclasses.replace(sc.overlay_on(cfg),
                               unit_commitment_window_s=COMMIT_WINDOW_S)


def _drop_decommitted_machines(net, meta):
    """Delete the machines the unit commitment keeps off line.

    The runner trips a decommitted machine with its machine transformer
    (``_apply_contingency``), which leaves the terminal bus isolated with a
    NaN solution.  The snapshot schema has no out-of-service machines: the
    wind_replace convention is that a machine absent from ``net.gen`` is
    listed in ``removed_generators``, and ``pf_sync._outserv_removed_machines``
    then takes the template machine, its step-up transformer, the terminal and
    any stranded load out of service in PowerFactory.  Deleting the
    decommitted machine with its terminal bus gives exactly that.
    """
    off = [int(g) for g in net.gen.index if not bool(net.gen.at[g, "in_service"])]
    dropped: List[Dict[str, Any]] = []
    if not off:
        return net, meta, dropped
    buses: List[int] = []
    dropped_trafos: set = set()
    for g in off:
        b = int(net.gen.at[g, "bus"])
        trafos = [int(t) for t in net.trafo.index
                  if int(net.trafo.at[t, "hv_bus"]) == b or int(net.trafo.at[t, "lv_bus"]) == b]
        live = [t for t in trafos if bool(net.trafo.at[t, "in_service"])]
        if live:
            raise RuntimeError(f"decommitted gen {g}: terminal bus {b} is still fed "
                               f"by in-service trafo(s) {live}")
        buses.append(b)
        dropped_trafos.update(trafos)
        dropped.append({"gen": g, "name": str(net.gen.at[g, "name"]), "bus": b,
                        "trafos": trafos})
    pp.drop_buses(net, buses, drop_elements=True)

    keep = [i for i, g in enumerate(meta.gen_indices) if int(g) not in off]
    kw: Dict[str, Any] = {
        "gen_indices": tuple(meta.gen_indices[i] for i in keep),
        "gen_bus_indices": tuple(meta.gen_bus_indices[i] for i in keep),
    }
    if len(meta.gen_grid_bus_indices) == len(meta.gen_indices):
        kw["gen_grid_bus_indices"] = tuple(meta.gen_grid_bus_indices[i] for i in keep)
    pairs = [(int(t), int(g)) for t, g in zip(meta.machine_trafo_indices,
                                              meta.machine_trafo_gen_map)
             if int(t) not in dropped_trafos and int(g) not in off]
    kw["machine_trafo_indices"] = tuple(t for t, _ in pairs)
    kw["machine_trafo_gen_map"] = tuple(g for _, g in pairs)
    meta = dataclasses.replace(meta, **kw)

    # Every index the dump reads must still exist.
    missing = [f"sgen {s}" for s in tuple(meta.tso_der_indices) + tuple(meta.dso_der_indices)
               if s not in net.sgen.index]
    missing += [f"shunt {s}" for s in meta.tso_tertiary_shunt_indices if s not in net.shunt.index]
    if missing:
        raise RuntimeError(f"meta indices lost by the drop: {missing}")
    return net, meta, dropped


def _hook_factory(label: str, out_dir: Path, notes: str, report: Dict[str, Any]):
    def hook(state: Dict[str, Any]) -> bool:
        net0 = state["net"]
        cfg = state["config"]
        net = copy.deepcopy(net0)
        if hasattr(net, "controller") and len(net.controller):
            report["controllers_dropped"] = int(len(net.controller))
            net.controller = net.controller.iloc[0:0]
        net, meta, dropped = _drop_decommitted_machines(net, copy.deepcopy(state["meta"]))
        report["decommitted_machines_dropped"] = dropped
        pp.runpp(net, **SOLVER_OPTIONS)

        # Distance of the controller-free re-solve from the runner's state.
        bi = net.res_bus.index.intersection(net0.res_bus.index)
        gi = net.res_gen.index.intersection(net0.res_gen.index)
        dvm = float((net.res_bus.loc[bi, "vm_pu"] - net0.res_bus.loc[bi, "vm_pu"]).abs().max())
        dva = float((net.res_bus.loc[bi, "va_degree"] - net0.res_bus.loc[bi, "va_degree"]).abs().max())
        dq_gen = float((net.res_gen.loc[gi, "q_mvar"] - net0.res_gen.loc[gi, "q_mvar"]).abs().max())
        dp_gen = float((net.res_gen.loc[gi, "p_mw"] - net0.res_gen.loc[gi, "p_mw"]).abs().max())
        report.update(max_dvm_pu=dvm, max_dva_deg=dva,
                      max_dq_gen_mvar=dq_gen, max_dp_gen_mw=dp_gen)

        slack = net.gen.index[net.gen["slack"].astype(bool)]
        report["slack_q_mvar"] = [float(net.res_gen.at[g, "q_mvar"]) for g in slack]
        report["slack_q_limit_mvar"] = getattr(cfg, "slack_q_limit_mvar", None)
        report["gens_in_service"] = [str(net.gen.at[g, "name"]) for g in net.gen.index]
        report["n_bus"] = int(len(net.bus))
        report["n_sgen_in_service"] = int(net.sgen["in_service"].sum())
        report["dso_overrides"] = {
            "dso_der_scale": dict(cfg.dso_der_scale),
            "dso_load_p_scale": dict(cfg.dso_load_p_scale)}

        zone_map, _ = fixed_zone_partition_ieee39(net, verbose=False)
        existing = set(net.bus.index)
        for z in zone_map:
            zone_map[z] = [b for b in zone_map[z] if b in existing]
        _extend_zone_map_for_dispatch(net, meta, zone_map)

        path = dump_dynamic_snapshot(
            net, meta, zone_map, label, out_dir,
            solver_options=SOLVER_OPTIONS,
            snapshot_time=cfg.start_time, phase="full", notes=notes,
        )
        report["path"] = str(path)
        return True   # stop the runner before the main loop
    return hook


def export_window(name: str, out_dir: Path, verify: bool) -> Dict[str, Any]:
    from experiments.runners.multi_tso_dso import run_multi_tso_dso

    cfg = window_config(name)
    label = f"full_{name}_{cfg.start_time:%Y%m%d-%H%M}_runner"
    notes = (f"runner pre-loop state of design window {name} "
             f"(export/runner_snapshots.py, 2026-11-27); scenario={cfg.scenario}, "
             f"unit_commitment={cfg.unit_commitment}, "
             f"unit_commitment_window_s={cfg.unit_commitment_window_s}, "
             f"slack_q_limit_mvar={cfg.slack_q_limit_mvar}, "
             f"dso_der_scale={dict(cfg.dso_der_scale)}")
    report: Dict[str, Any] = {"window": name, "start": f"{cfg.start_time:%Y-%m-%d %H:%M}",
                              "scenario": cfg.scenario}
    run_multi_tso_dso(cfg, pre_loop_hook=_hook_factory(label, out_dir, notes, report))
    if "path" not in report:
        raise RuntimeError(f"{name}: the runner returned without calling the hook")
    if verify:
        rt = verify_roundtrip(report["path"])
        report["roundtrip_ok"] = bool(rt.ok)
        report["roundtrip_max_dev"] = {k: float(v) for k, v in rt.max_dev.items()}
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("windows", nargs="+", help="W1 .. W6")
    ap.add_argument("--out-dir", default="export/snapshots_2026-11-27")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for w in args.windows:
        print(f"\n===== {w} =====", flush=True)
        rep = export_window(w, out_dir, args.verify)
        reports.append(rep)
        print(json.dumps(rep, indent=1, default=str), flush=True)
    (out_dir / f"runner_snapshots_report_{datetime.now():%Y%m%d-%H%M%S}.json").write_text(
        json.dumps(reports, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
