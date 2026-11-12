#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_12_case3_sts_support/sts_variants.py
===================================================

Variants of the selected STS for K3-SWP (thesis ``ch:case_sts:sweep``,
``tab:case_sts:sweep``; design ``docs/architecture/2026-11-11_ch11_k3_swp_design.md``).

Route A (author 2026-11-12, "A: isolated rebuild").  A variant is a list of
EDITS on the captured OP's full network -- elements of the selected STS only --
and on its HV metadata.  Then, per (variant, OP):

1. :func:`prepare` isolates the edited STS at the REFERENCE boundary phasors
   (``sts_boundary.isolate``; the sources are the coupler primaries of the
   captured OP) and solves one power flow: the variant's operating point at
   the reference P inputs, IBG Q and taps.
2. It builds the STS controller again the way runner step 7 builds it
   (:func:`build_sts_controller`: ``DSOControllerConfig``, ``ActuatorBounds``,
   ``OFOParameters`` from the unchanged run config, so the weights are not
   retuned), with its local model (``build_dso_local_net`` ->
   ``JacobianSensitivities``) linearised at that operating point, and
   initialises it from a noisy measurement.  The runtime model policy is the
   runner's: built once (the STS has no banks, so nothing updates it).
   Loop-gain rule (author 2026-11-12, after the development check): if the
   rebuilt controller's lambda_max over its IBG columns exceeds the STS
   layer's design ceiling (paramset ``design_lambda_max_B_sts``, 1.40), all
   its g_w are multiplied by one kappa >= 1 (:func:`cap_loop_gain`).  With
   the weights as tuned, 2- and 1-coupler variants reach lambda 1.5-9.6 and
   limit-cycle (cpl_02 at W6: period 2 with the taps held).
3. :func:`settle` holds the variant's interface flows for 30 min (a zero
   request).  The final plant and controller are the variant's OP, from which
   the K3-SWP battery starts.

The reference is the no-edit variant ``ref`` treated in the same way, so the
sweep compares rebuilt with rebuilt.  :func:`identity_check` compares ``ref``
with the captured controller (config, bounds, weights equal; model at the
anchor instead of the window start).

Guard (:func:`assert_controlled`): each variant changes only the network
fields its edits declare (:data:`EDIT_FIELDS`), only on elements of the
selected STS, and every declared field changes; the rebuilt controller of
every variant has the reference's weights per actuator class
(:func:`weights_signature`).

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
import copy
import dataclasses
import json
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from core.actuator_bounds import (RESERVED_OP_DIAGRAM, ActuatorBounds, split_q_envelope,
                                  with_q_envelope)

#: The selected STS.  The meshing patterns below are written for its topology.
STS_ID = "DSO_2"

#: Default IBG capability diagram (runner step 7 uses it for a missing entry).
VDE_DIAGRAM = "VDE-AR-N-4120-v2"

#: Profiles of the technology variants: the reference's only PV profile and
#: its majority wind profile (4 of the 6 wind units, the three reserved parks
#: among them).
PV_PROFILE = "PV3"
WIND_PROFILE = "WP10"

#: Line-opening patterns of the meshing variants, as (from, to) bus pairs of
#: DSO_2 (buses 63-72; cycle A 65-66-67-68-69, cycle B 69-70-71-72; couplers at
#: 63, 66, 71).  Reduced mesh: one cycle opened at its chord to the junction
#: bus 69.  Radial: both cycles opened, (a) at the two chords to 69, (b) at the
#: longest line of each cycle.  Every pattern keeps the STS connected.
MESH_PATTERNS: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "mesh_a": ((65, 69),),
    "mesh_b": ((69, 72),),
    "radial_a": ((65, 69), (69, 72)),
    "radial_b": ((67, 68), (71, 72)),
}

#: Fields each edit may change: (table, column) of the pandapower net, or
#: ("hv", field) of the HV metadata.
EDIT_FIELDS: Dict[str, FrozenSet[Tuple[str, str]]] = {
    "line_rx": frozenset({("line", "r_ohm_per_km"), ("line", "x_ohm_per_km")}),
    "line_length": frozenset({("line", "length_km")}),
    "open_lines": frozenset({("line", "in_service"), ("hv", "line_indices")}),
    "couplers": frozenset({("trafo3w", "in_service"), ("hv", "coupling_trafo_indices"),
                           ("hv", "coupling_ieee_buses"), ("hv", "coupling_hv_bus_indices"),
                           ("hv", "coupling_lv_bus_indices")}),
    "coupler_rating": frozenset({("trafo3w", "sn_hv_mva"), ("trafo3w", "sn_mv_mva"),
                                 ("trafo3w", "sn_lv_mva"), ("trafo3w", "pfe_kw")}),
    "leakage": frozenset({("trafo3w", "vk_hv_percent"), ("trafo3w", "vk_mv_percent"),
                          ("trafo3w", "vk_lv_percent")}),
    "ibg_ps": frozenset({("sgen", "p_mw"), ("sgen", "base_p_mw"), ("sgen", "sn_mva")}),
    "q_envelope": frozenset({("sgen", "op_diagram")}),
    "ibg_bus": frozenset({("sgen", "bus")}),
    "ibg_profile": frozenset({("sgen", "profile"), ("sgen", "type"), ("sgen", "p_mw")}),
    "low_infeed": frozenset({("sgen", "op_diagram")}),
}

_E = Tuple[str, Dict[str, Any]]


def _v(group: str, label: str, *edits: _E) -> Dict[str, Any]:
    return dict(group=group, label=label, edits=list(edits))


#: The K3-SWP variants (plan § 3.3, author decisions 2026-11-12).  Coupler
#: positions refer to the reference order of ``coupling_trafo_indices``
#: (0: MV bus 63 / IEEE 12, 1: 66 / IEEE 14, 2: 71 / IEEE 4).
VARIANTS: Dict[str, Dict[str, Any]] = {
    "ref": _v("reference", "reference (rebuilt)"),
    # Internal impedance
    "Z0.5": _v("impedance", "line R, X x0.5", ("line_rx", dict(f=0.5))),
    "Z2": _v("impedance", "line R, X x2", ("line_rx", dict(f=2.0))),
    "len2": _v("impedance", "line length x2 (R, X, charging)", ("line_length", dict(f=2.0))),
    # IBG location, all 10 units (author 2026-11-12: "All 10 units")
    "loc_near": _v("location", "IBG near-interface", ("ibg_bus", dict(kind="near"))),
    "loc_disp": _v("location", "IBG dispersed", ("ibg_bus", dict(kind="dispersed"))),
    "loc_remote": _v("location", "IBG remote", ("ibg_bus", dict(kind="remote"))),
    # Meshing
    "mesh_a": _v("meshing", "reduced mesh, cycle A open", ("open_lines", dict(pattern="mesh_a"))),
    "mesh_b": _v("meshing", "reduced mesh, cycle B open", ("open_lines", dict(pattern="mesh_b"))),
    "radial_a": _v("meshing", "radial, chords open", ("open_lines", dict(pattern="radial_a"))),
    "radial_b": _v("meshing", "radial, longest lines open",
                   ("open_lines", dict(pattern="radial_b"))),
    # Coupling points at held unit rating, and at constant total rating
    "cpl_12": _v("couplers", "couplers 1, 2 (unit rating held)", ("couplers", dict(keep=(1, 2)))),
    "cpl_02": _v("couplers", "couplers 0, 2 (unit rating held)", ("couplers", dict(keep=(0, 2)))),
    "cpl_01": _v("couplers", "couplers 0, 1 (unit rating held)", ("couplers", dict(keep=(0, 1)))),
    "cpl_0": _v("couplers", "coupler 0 (unit rating held)", ("couplers", dict(keep=(0,)))),
    "cpl_1": _v("couplers", "coupler 1 (unit rating held)", ("couplers", dict(keep=(1,)))),
    "cpl_2": _v("couplers", "coupler 2 (unit rating held)", ("couplers", dict(keep=(2,)))),
    "cpl_12_S": _v("couplers", "couplers 1, 2 at constant total rating (x1.5)",
                   ("couplers", dict(keep=(1, 2))), ("coupler_rating", dict(f=1.5))),
    "cpl_1_S": _v("couplers", "coupler 1 at constant total rating (x3)",
                  ("couplers", dict(keep=(1,))), ("coupler_rating", dict(f=3.0))),
    # Transformer leakage (consistent 3W set: all three vk, vkr held)
    "vk0.5": _v("transformer", "coupler leakage x0.5", ("leakage", dict(f=0.5))),
    "vk2": _v("transformer", "coupler leakage x2", ("leakage", dict(f=2.0))),
    # IBG capacity (author 2026-11-12: "Both, Q-envelope")
    "PS0.5": _v("capacity", "installed P and S x0.5", ("ibg_ps", dict(f=0.5))),
    "PS2": _v("capacity", "installed P and S x2", ("ibg_ps", dict(f=2.0))),
    "Q0.5": _v("capacity", "Q envelope x0.5 at fixed P", ("q_envelope", dict(f=0.5))),
    "Q2": _v("capacity", "Q envelope x2 at fixed P", ("q_envelope", dict(f=2.0))),
    # Technology and low-infeed capability
    "tech_pv": _v("technology", "all units PV profile", ("ibg_profile", dict(to="pv"))),
    "tech_wind": _v("technology", "all units wind profile", ("ibg_profile", dict(to="wind"))),
    "lowinf_res": _v("technology", "reserved capability at every unit",
                     ("low_infeed", dict(rule="reserved_all"))),
    "lowinf_dz": _v("technology", "VDE dead zone at every unit",
                    ("low_infeed", dict(rule="deadzone_all"))),
}
# Interactions: impedance x location, impedance x Q headroom (4 corners each).
for _z, _fz in (("Z0.5", 0.5), ("Z2", 2.0)):
    for _l in ("near", "remote"):
        VARIANTS[f"{_z}_{_l}"] = _v("int_imp_loc", f"line R, X x{_fz:g}, IBG {_l}",
                                   ("line_rx", dict(f=_fz)), ("ibg_bus", dict(kind=_l)))
    for _q, _fq in (("Q0.5", 0.5), ("Q2", 2.0)):
        VARIANTS[f"{_z}_{_q}"] = _v("int_imp_q", f"line R, X x{_fz:g}, Q envelope x{_fq:g}",
                                   ("line_rx", dict(f=_fz)), ("q_envelope", dict(f=_fq)))

#: Variants whose battery is repeated with the coupler taps held (the
#: coupling-configuration x tap-availability interaction of ch:case_sts:sweep).
TAPS_FROZEN_SET: Tuple[str, ...] = ("ref",) + tuple(
    n for n, v in VARIANTS.items() if v["group"] == "couplers")


def allowed_fields(name: str) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for edit, _ in VARIANTS[name]["edits"]:
        out |= EDIT_FIELDS[edit]
    return out


def coupler_positions(name: str) -> Tuple[int, ...]:
    """Reference positions of the couplers a variant keeps."""
    for edit, kw in VARIANTS[name]["edits"]:
        if edit == "couplers":
            return tuple(int(k) for k in kw["keep"])
    return (0, 1, 2)


# =============================================================================
#  Edits (each acts on the full net in place and returns the HV metadata)
# =============================================================================

def _lines(hv) -> List[int]:
    return [int(li) for li in hv.line_indices]


def _edit_line_rx(net, hv, ctx, *, f: float):
    for col in ("r_ohm_per_km", "x_ohm_per_km"):
        net.line.loc[_lines(hv), col] = net.line.loc[_lines(hv), col].astype(float) * float(f)
    return hv


def _edit_line_length(net, hv, ctx, *, f: float):
    net.line.loc[_lines(hv), "length_km"] = net.line.loc[_lines(hv), "length_km"].astype(float) * float(f)
    return hv


def _line_between(net, hv, a: int, b: int) -> int:
    hits = [li for li in _lines(hv)
            if {int(net.line.at[li, "from_bus"]), int(net.line.at[li, "to_bus"])} == {a, b}]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} STS lines between buses {a} and {b}")
    return hits[0]


def _sts_graph(net, hv):
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(int(b) for b in hv.bus_indices)
    for li in _lines(hv):
        if not bool(net.line.at[li, "in_service"]):
            continue
        a, b = int(net.line.at[li, "from_bus"]), int(net.line.at[li, "to_bus"])
        g.add_edge(a, b, weight=float(net.line.at[li, "x_ohm_per_km"])
                   * float(net.line.at[li, "length_km"]))
    return g


def _edit_open_lines(net, hv, ctx, *, pattern: str):
    import networkx as nx
    opened = [_line_between(net, hv, a, b) for a, b in MESH_PATTERNS[pattern]]
    net.line.loc[opened, "in_service"] = False
    hv = dataclasses.replace(hv, line_indices=tuple(li for li in hv.line_indices
                                                    if int(li) not in opened))
    if not nx.is_connected(_sts_graph(net, hv)):
        raise ValueError(f"meshing pattern {pattern} disconnects the STS")
    return hv


def _edit_couplers(net, hv, ctx, *, keep: Sequence[int]):
    keep = tuple(int(k) for k in keep)
    ref = ctx["ref_trafos"]
    if tuple(int(t) for t in hv.coupling_trafo_indices) != ref:
        raise ValueError("couplers: edit must act on the reference coupler set")
    drop = [ref[j] for j in range(len(ref)) if j not in keep]
    net.trafo3w.loc[drop, "in_service"] = False
    pick = lambda seq: tuple(seq[j] for j in keep)          # noqa: E731
    return dataclasses.replace(
        hv, coupling_trafo_indices=pick(hv.coupling_trafo_indices),
        coupling_ieee_buses=pick(hv.coupling_ieee_buses),
        coupling_hv_bus_indices=pick(hv.coupling_hv_bus_indices),
        coupling_lv_bus_indices=pick(hv.coupling_lv_bus_indices))


def _edit_coupler_rating(net, hv, ctx, *, f: float):
    """A larger unit of the same per-unit design: every winding rating and the
    no-load loss x f, percent impedances held (ohmic impedances / f)."""
    t = [int(x) for x in hv.coupling_trafo_indices]
    for col in ("sn_hv_mva", "sn_mv_mva", "sn_lv_mva", "pfe_kw"):
        net.trafo3w.loc[t, col] = net.trafo3w.loc[t, col].astype(float) * float(f)
    return hv


def _edit_leakage(net, hv, ctx, *, f: float):
    t = [int(x) for x in hv.coupling_trafo_indices]
    for w in ("hv", "mv", "lv"):
        net.trafo3w.loc[t, f"vk_{w}_percent"] = (net.trafo3w.loc[t, f"vk_{w}_percent"].astype(float)
                                                 * float(f))
        if (net.trafo3w.loc[t, f"vk_{w}_percent"] <= net.trafo3w.loc[t, f"vkr_{w}_percent"]).any():
            raise ValueError(f"leakage x{f}: vk_{w} not above vkr_{w}")
    return hv


def _edit_ibg_ps(net, hv, ctx, *, f: float):
    """``dso_der_scale`` semantics (network/ieee39/dso_overrides.py): P, the
    profile base and S_n of every STS unit x f."""
    from network.ieee39.dso_overrides import apply_dso_overrides
    keep = net.get("dso_overrides")
    apply_dso_overrides(net, [hv], dso_der_scale={str(hv.net_id): float(f)},
                        dso_load_p_scale=None, dso_load_q_profile_base_mvar=None,
                        dso_line_std_type=None)
    if keep is None:
        net.pop("dso_overrides", None)
    else:
        net["dso_overrides"] = keep
    return hv


def _edit_q_envelope(net, hv, ctx, *, f: float):
    for s in hv.sgen_indices:
        net.sgen.at[int(s), "op_diagram"] = with_q_envelope(_diagram(net, s), f)
    return hv


def _diagram(net, s) -> str:
    od = net.sgen.at[int(s), "op_diagram"] if "op_diagram" in net.sgen.columns else None
    return str(od) if od is not None and str(od) not in ("", "nan", "None") else VDE_DIAGRAM


def _is_reserved(net, s) -> bool:
    return split_q_envelope(_diagram(net, s))[0] == RESERVED_OP_DIAGRAM


def placement(net, hv, kind: str) -> Dict[int, int]:
    """New bus of every STS unit for the location variants (all 10 units, fixed
    ratings and profiles; author 2026-11-12).

    Distance = shortest series reactance over the in-service STS lines.  Units
    are taken in priority order (reserved-capability units first, then by S_n,
    then index).  ``near``: the coupler MV buses; ``remote``: as many buses as
    there are couplers, farthest from any coupler; both filled greedily (least
    S_n so far, then nearest to the unit's reference bus).  ``dispersed``: one
    unit per STS bus with the fewest moves (a unit keeps its bus unless one of
    higher priority holds it; displaced units go to the nearest free bus).
    """
    import networkx as nx
    dist = dict(nx.all_pairs_dijkstra_path_length(_sts_graph(net, hv)))
    buses = [int(b) for b in hv.bus_indices]
    cpl = [int(b) for b in hv.coupling_hv_bus_indices]
    units = [int(s) for s in hv.sgen_indices]
    sn = {s: float(net.sgen.at[s, "sn_mva"]) for s in units}
    bus0 = {s: int(net.sgen.at[s, "bus"]) for s in units}
    prio = sorted(units, key=lambda s: (not _is_reserved(net, s), -sn[s], s))
    if kind == "dispersed":
        if len(units) > len(buses):
            raise ValueError("more units than STS buses")
        out: Dict[int, int] = {}
        for s in prio:
            if bus0[s] not in out.values():
                out[s] = bus0[s]
        for s in prio:
            if s not in out:
                free = [b for b in buses if b not in out.values()]
                out[s] = min(free, key=lambda b: (dist[bus0[s]][b], b))
        return out
    if kind == "near":
        targets = cpl
    elif kind == "remote":
        dmin = {b: min(dist[b][c] for c in cpl) for b in buses}
        targets = sorted(buses, key=lambda b: (-dmin[b], b))[:len(cpl)]
    else:
        raise ValueError(f"unknown placement {kind!r}")
    load = {b: 0.0 for b in targets}
    out = {}
    for s in prio:
        b = min(targets, key=lambda b: (load[b], dist[bus0[s]][b], b))
        out[s] = b
        load[b] += sn[s]
    return out


def _edit_ibg_bus(net, hv, ctx, *, kind: str):
    for s, b in placement(net, hv, kind).items():
        net.sgen.at[s, "bus"] = int(b)
    return hv


_PROFILES: Dict[Tuple[str, float], pd.DataFrame] = {}


def profile_row(net, hv, cfg, time_s: float) -> pd.Series:
    """Profile values at the anchor, checked against the captured unit P.

    The runner applies ``base_p_mw x profile(start_time + time_s)`` (nearest
    row of the profiles at dt resolution).  The row is accepted only if it
    reproduces the P of every STS unit of the captured OP (1e-6 MW); the
    previous step's row is tried as well."""
    from core.profiles import DEFAULT_PROFILES_CSV, load_profiles
    csv = str(getattr(cfg, "profiles_csv", None) or DEFAULT_PROFILES_CSV)
    key = (csv, float(cfg.dt_s))
    if key not in _PROFILES:
        _PROFILES[key] = load_profiles(csv, timestep_s=float(cfg.dt_s))
    df = _PROFILES[key]
    start = pd.Timestamp(cfg.start_time)
    for t_s in (float(time_s), float(time_s) - float(cfg.dt_s)):
        row = df.iloc[df.index.get_indexer([start + pd.Timedelta(seconds=t_s)], method="nearest")[0]]
        if all(abs(float(net.sgen.at[s, "base_p_mw"]) * float(row[str(net.sgen.at[s, "profile"])])
                   - float(net.sgen.at[s, "p_mw"])) < 1e-6 for s in hv.sgen_indices):
            return row
    raise RuntimeError("no profile row reproduces the captured unit P")


def _edit_ibg_profile(net, hv, ctx, *, to: str):
    row = profile_row(net, hv, ctx["config"], ctx["time_s"])
    for s in (int(x) for x in hv.sgen_indices):
        is_pv = str(net.sgen.at[s, "type"]).upper() == "PV"
        if to == "pv" and not is_pv:
            prof, typ = PV_PROFILE, "PV"
        elif to == "wind" and is_pv:
            prof, typ = WIND_PROFILE, "WP"
        elif to in ("pv", "wind"):
            continue
        else:
            raise ValueError(f"unknown technology {to!r}")
        net.sgen.at[s, "profile"] = prof
        net.sgen.at[s, "type"] = typ
        net.sgen.at[s, "p_mw"] = float(net.sgen.at[s, "base_p_mw"]) * float(row[prof])
    return hv


def _edit_low_infeed(net, hv, ctx, *, rule: str):
    base = {"reserved_all": RESERVED_OP_DIAGRAM, "deadzone_all": VDE_DIAGRAM}[rule]
    for s in hv.sgen_indices:
        _, f = split_q_envelope(_diagram(net, s))
        net.sgen.at[int(s), "op_diagram"] = with_q_envelope(base, f)
    return hv


EDITS: Dict[str, Callable] = {
    "line_rx": _edit_line_rx, "line_length": _edit_line_length,
    "open_lines": _edit_open_lines, "couplers": _edit_couplers,
    "coupler_rating": _edit_coupler_rating, "leakage": _edit_leakage,
    "ibg_ps": _edit_ibg_ps, "q_envelope": _edit_q_envelope, "ibg_bus": _edit_ibg_bus,
    "ibg_profile": _edit_ibg_profile, "low_infeed": _edit_low_infeed,
}
assert set(EDITS) == set(EDIT_FIELDS)


#: Fields a plant-side IBG loop (``controller.der_qv_local_loop``) snapshots at
#: construction from ``net.sgen``.
_LOOP_FIELDS = ("bus_idx", "sn_mva", "op_diagram", "max_step_mvar")


def _plant_loops(net, hv) -> List[Any]:
    units = {int(s) for s in hv.sgen_indices}
    if not len(net.controller):
        return []
    return [o for o in net.controller["object"]
            if getattr(o, "sgen_idx", None) is not None and int(o.sgen_idx) in units]


def refresh_plant_loops(net, hv) -> None:
    """Re-read what each plant IBG loop of the STS cached at construction
    (bus, S_n, diagram and the step limit max_step_frac x S_n), as its
    constructor does.  The runner builds these loops after the network, so a
    variant must refresh them, or the plant would keep the reference's bus,
    rating and capability (QVLocalLoop.__init__, CosPhiConstLoop.__init__)."""
    for o in _plant_loops(net, hv):
        s = int(o.sgen_idx)
        frac = (None if getattr(o, "max_step_mvar", None) is None
                else float(o.max_step_mvar) / float(o.sn_mva))
        o.bus_idx = int(net.sgen.at[s, "bus"])
        o.sn_mva = float(net.sgen.at[s, "sn_mva"])
        o.op_diagram = _diagram(net, s)
        if frac is not None:
            o.max_step_mvar = frac * o.sn_mva


def plant_loop_state(net, hv) -> Dict[int, Tuple[Any, ...]]:
    return {int(o.sgen_idx): tuple(getattr(o, f, None) for f in _LOOP_FIELDS)
            for o in _plant_loops(net, hv)}


def apply_edits(snapshot: Dict[str, Any], name: str):
    """(full net, HV metadata) of variant ``name``: deep copies, edited, with
    the plant IBG loops refreshed (:func:`refresh_plant_loops`)."""
    if snapshot["sts_id"] != STS_ID:
        raise ValueError(f"the K3-SWP registry is written for {STS_ID}")
    net = copy.deepcopy(snapshot["net"])
    hv = copy.deepcopy(snapshot["hv"])
    ctx = dict(config=snapshot["config"], time_s=float(snapshot["time_s"]),
               ref_trafos=tuple(int(t) for t in snapshot["hv"].coupling_trafo_indices))
    for edit, kw in VARIANTS[name]["edits"]:
        hv = EDITS[edit](net, hv, ctx, **kw)
    refresh_plant_loops(net, hv)
    return net, hv


# =============================================================================
#  Guard
# =============================================================================

_TABLES = ("bus", "line", "trafo", "trafo3w", "sgen", "load", "shunt", "ext_grid", "gen",
           "switch", "impedance", "ward", "xward", "storage")


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    try:
        return bool(a == b)
    except Exception:
        return repr(a) == repr(b)


def net_diff(ref_net, net, ref_hv, hv) -> Dict[Tuple[str, str], List[Any]]:
    """Changed (table, column) -> changed row labels; ("hv", field) -> []."""
    out: Dict[Tuple[str, str], List[Any]] = {}
    for tab in _TABLES:
        if tab not in ref_net or tab not in net:
            continue
        a, b = ref_net[tab], net[tab]
        if list(a.index) != list(b.index) or list(a.columns) != list(b.columns):
            out[(tab, "<structure>")] = []
            continue
        for col in a.columns:
            rows = [i for i in a.index if not _same(a.at[i, col], b.at[i, col])]
            if rows:
                out[(tab, str(col))] = rows
    for f in dataclasses.fields(ref_hv):
        if not _same(getattr(ref_hv, f.name), getattr(hv, f.name)):
            out[("hv", f.name)] = []
    return out


def assert_controlled(snapshot: Dict[str, Any], names: Optional[Sequence[str]] = None
                      ) -> Dict[str, List[str]]:
    """Raise unless every variant changes exactly its declared fields, only on
    elements of the selected STS.  Returns the changed fields per variant."""
    ref_net, ref_hv = snapshot["net"], snapshot["hv"]
    sts_rows = {"line": set(int(x) for x in ref_hv.line_indices),
                "trafo3w": set(int(x) for x in ref_hv.coupling_trafo_indices),
                "sgen": set(int(x) for x in ref_hv.sgen_indices)}
    problems: List[str] = []
    report: Dict[str, List[str]] = {}
    for name in (names or list(VARIANTS)):
        net, hv = apply_edits(snapshot, name)
        diff = net_diff(ref_net, net, ref_hv, hv)
        allowed = allowed_fields(name)
        report[name] = sorted(f"{t}.{c}" for t, c in diff)
        # plant loops must agree with net.sgen after the edit (and be untouched for ref)
        loops = plant_loop_state(net, hv)
        for s, (bus, sn, od, _) in loops.items():
            if (bus, sn, od) != (int(net.sgen.at[s, "bus"]), float(net.sgen.at[s, "sn_mva"]),
                                 _diagram(net, s)):
                problems.append(f"  {name}: plant loop of sgen {s} disagrees with net.sgen")
        if len(loops) != len(hv.sgen_indices):
            problems.append(f"  {name}: {len(loops)} plant loops for {len(hv.sgen_indices)} units")
        if name == "ref" and loops != plant_loop_state(ref_net, ref_hv):
            problems.append("  ref: refreshing the plant loops changed them")
        for (t, c), rows in diff.items():
            if (t, c) not in allowed:
                problems.append(f"  {name}: changes {t}.{c} (not declared)")
            elif t in sts_rows and not set(int(r) for r in rows) <= sts_rows[t]:
                problems.append(f"  {name}: {t}.{c} changed outside the STS: "
                                f"{sorted(set(int(r) for r in rows) - sts_rows[t])}")
        if name != "ref":
            # every declared edit must act: at least one of its fields changes
            for edit, _ in VARIANTS[name]["edits"]:
                if not (EDIT_FIELDS[edit] & set(diff)):
                    problems.append(f"  {name}: edit {edit} has no effect")
        elif diff:
            problems.append(f"  ref: changes {sorted(diff)}")
    if problems:
        raise RuntimeError("K3-SWP variants are NOT controlled:\n" + "\n".join(problems))
    return report


# =============================================================================
#  Controller rebuild (runner step 7 + local model + initialise)
# =============================================================================

def _check_cfg_supported(cfg) -> None:
    """The rebuild mirrors the runner's v5 path only; refuse anything else."""
    bad = []
    if not cfg.local_sensitivities_dso:
        bad.append("local_sensitivities_dso=False")
    if getattr(cfg, "numerical_h", False):
        bad.append("numerical_h")
    if getattr(cfg, "precondition_g_w", False):
        bad.append("precondition_g_w")
    if getattr(cfg, "dso_g_w_class", None):
        bad.append("dso_g_w_class")
    if getattr(cfg, "dso_g_v_per_area", None):
        bad.append("dso_g_v_per_area")
    if getattr(cfg, "g_z_warmup_s", 0.0) > 0.0:
        bad.append("g_z_warmup_s > 0")
    if bad:
        raise NotImplementedError(f"STS controller rebuild does not mirror: {bad}")


def build_sts_controller(net_iso, net_full, hv, cfg, template, *, noise_seed: int,
                         verbose: int = 0):
    """The STS controller of ``hv`` as runner step 7 builds it, its local model
    linearised at the solved ``net_iso`` and initialised from a noisy
    measurement (sample ``("initialisation", 0)``, as in the runner).

    ``net_full`` gives the runner's PV/slack bus set for the line filter;
    ``template`` (the captured controller) gives the controller id and the
    network-state object, which the controller stores but does not read.
    """
    from controller.base_controller import OFOParameters
    from controller.dso_controller import DSOController, DSOControllerConfig
    from core.measurement import measure_zone_dso
    from core.measurement_noise import MeasurementNoiseModel
    from sensitivity.jacobian import JacobianSensitivities
    from sensitivity.network_reduction import build_dso_local_net

    _check_cfg_supported(cfg)
    net = net_iso
    pv_and_slack = ({int(net_full.gen.at[g, "bus"]) for g in net_full.gen.index}
                    | {int(net_full.ext_grid.at[e, "bus"]) for e in net_full.ext_grid.index})
    interface_trafos = [int(t) for t in hv.coupling_trafo_indices]
    der_indices = [int(s) for s in hv.sgen_indices]
    v_buses = [int(b) for b in hv.bus_indices]
    hv_lines = [int(li) for li in hv.line_indices
                if int(net.line.at[li, "from_bus"]) not in pv_and_slack
                and int(net.line.at[li, "to_bus"]) not in pv_and_slack]
    hv_line_max = [float(net.line.at[li, "max_i_ka"]) for li in hv_lines]
    gw = np.concatenate([np.full(len(der_indices), cfg.g_w_dso_der),
                         np.full(len(interface_trafos), cfg.g_w_dso_oltc)])
    dso_cfg = DSOControllerConfig(
        der_indices=der_indices, oltc_trafo_indices=interface_trafos,
        shunt_bus_indices=[], shunt_q_steps_mvar=[],
        interface_trafo_indices=interface_trafos, voltage_bus_indices=v_buses,
        current_line_indices=hv_lines,
        current_line_max_i_ka=hv_line_max if hv_lines else None,
        g_q=cfg.g_q, v_setpoints_pu=np.full(len(v_buses), cfg.v_setpoint_pu),
        g_v=cfg.dso_g_v, gamma_oltc_q=cfg.dso_gamma_oltc_q, qv_slope_pu=cfg.dso_qv_slope_pu,
        v_min_pu=cfg.dso_v_min_pu, v_max_pu=cfg.dso_v_max_pu)
    bounds = ActuatorBounds(
        der_indices=np.array(der_indices, dtype=np.int64),
        der_s_rated_mva=np.array([float(net.sgen.at[s, "sn_mva"]) for s in der_indices]),
        # runner: net.sgen.p_mw at construction, i.e. before any profile = base_p_mw
        der_p_max_mw=np.array([float(net.sgen.at[s, "base_p_mw"]) for s in der_indices]),
        oltc_indices=np.array(interface_trafos, dtype=np.int64),
        oltc_tap_min=np.array([int(net.trafo3w.at[t, "tap_min"]) for t in interface_trafos],
                              dtype=np.int64),
        oltc_tap_max=np.array([int(net.trafo3w.at[t, "tap_max"]) for t in interface_trafos],
                              dtype=np.int64),
        shunt_indices=np.array([], dtype=np.int64), shunt_q_mvar=np.array([], dtype=np.float64),
        der_op_diagrams=[_diagram(net, s) for s in der_indices])
    gz = np.concatenate([np.full(len(interface_trafos), cfg.g_z_interface),
                         np.full(len(v_buses), cfg.g_z_voltage),
                         np.full(len(hv_lines), cfg.g_z_current)])
    params = OFOParameters(
        g_w=gw, g_z=gz, g_u=np.zeros_like(gw), alpha=1.0,
        int_max_step=cfg.int_max_step, int_cooldown=cfg.int_cooldown,
        int_cooldown_s=cfg.ofo_oltc_cooldown_s,
        adapt_g_w_classes=cfg.dso_adapt_g_w_classes(),
        g_w_adapt_meta=cfg.make_g_w_adapt_meta())
    jac = JacobianSensitivities(build_dso_local_net(net, hv, verbose=verbose).net)
    ctrl = DSOController(controller_id=template.controller_id, params=params, config=dso_cfg,
                         network_state=template.network_state, actuator_bounds=bounds,
                         sensitivities=jac)
    ctrl.invalidate_sensitivity_cache()
    noise = MeasurementNoiseModel(dataclasses.replace(cfg.measurement_noise, seed=int(noise_seed)))
    ctrl.initialise(noise.apply(measure_zone_dso(net, ctrl.config, 0), net,
                                sample_id=("initialisation", 0), initialisation=True))
    return ctrl


def weights_signature(ctrl, kappa: float = 1.0) -> Dict[str, Any]:
    """Weights per actuator / constraint class (must equal the reference's);
    ``g_w`` divided by the loop-gain factor ``kappa`` of :func:`cap_loop_gain`."""
    c, p = ctrl.config, ctrl.params
    n_der, n_t = len(c.der_indices), len(c.interface_trafo_indices)
    n_v = len(c.voltage_bus_indices)
    gw, gz = np.asarray(p.g_w, float) / float(kappa), np.asarray(p.g_z, float)
    uniq = lambda x: sorted(set(np.round(np.asarray(x, float), 9).tolist()))  # noqa: E731
    return dict(g_w_der=uniq(gw[:n_der]), g_w_oltc=uniq(gw[n_der:n_der + n_t]),
                g_z_iface=uniq(gz[:n_t]), g_z_v=uniq(gz[n_t:n_t + n_v]),
                g_z_i=uniq(gz[n_t + n_v:]), g_q=float(c.g_q), g_v=float(c.g_v),
                gamma_oltc_q=float(c.gamma_oltc_q), v_band=(float(c.v_min_pu), float(c.v_max_pu)),
                v_set=uniq(c.v_setpoints_pu), int_cooldown=int(p.int_cooldown),
                int_max_step=int(p.int_max_step), alpha=float(p.alpha))


def loop_gain(ctrl) -> Dict[str, float]:
    """lambda_max of the controller's weighted-objective curvature (stable iff
    < 2): over all columns (the runner's diagnostic ``_controller_lambda_max``)
    and over the IBG columns only.  Weights are not retuned per variant, so a
    variant can push it above 2 (diagnostic for not-settled outcomes)."""
    from controller.gw_precondition import curvature_spectrum
    out = dict(lambda_all=float("nan"), lambda_ibg=float("nan"))
    try:
        vci = ctrl.objective_curvature_inputs()
        if vci is None:
            return out
        hv, gv = vci
        gw, _ = ctrl._get_per_variable_weights()
        if gw is None:
            gw = np.broadcast_to(np.asarray(ctrl.params.g_w, float), (hv.shape[1],))
        gw = np.asarray(gw, float)
        n = len(ctrl.config.der_indices)
        out["lambda_all"] = float(curvature_spectrum(hv, gv, gw).lambda_max)
        out["lambda_ibg"] = float(curvature_spectrum(hv[:, :n], gv, gw[:n]).lambda_max)
    except Exception:                    # diagnostic only
        pass
    return out


# =============================================================================
#  Variant OP: prepare + settle
# =============================================================================

def lambda_cap() -> float:
    """The STS layer's design ceiling of the loop gain: the paramset's
    ``design_lambda_max_B_sts`` (1.40 for v5), also the target of CEN's STS
    block (``ch_11_case2_multisystem.variants.selected_lambda_max_sts``)."""
    from experiments.ch_11_case2_multisystem import variants as _cv
    return float(_cv.selected_lambda_max_sts())


def cap_loop_gain(ctrl, cap: float) -> Dict[str, float]:
    """Loop-gain rule of K3-SWP (author 2026-11-12, "Cap at 1.40"): if the
    controller's lambda_max over its IBG columns exceeds ``cap``, every STS
    weight g_w (IBGs and taps) is multiplied by one kappa = lambda/cap >= 1,
    which brings it to ``cap``; below the cap nothing changes.  Applied at
    construction, on the variant's own model, like the runner's
    preconditioning (``apply_preconditioned_g_w``).  The selected weights
    are not re-selected; only a loop that would not contract is slowed."""
    before = loop_gain(ctrl)
    lam = before["lambda_ibg"]
    kappa = 1.0
    if np.isfinite(lam) and lam > cap:
        kappa = lam / cap
        gw, _ = ctrl._get_per_variable_weights()
        if gw is None:
            gw = np.broadcast_to(np.asarray(ctrl.params.g_w, float), (ctrl.n_controls,))
        ctrl.apply_preconditioned_g_w(np.asarray(gw, float) * kappa)
    after = loop_gain(ctrl)
    if kappa > 1.0 and not abs(after["lambda_ibg"] - cap) < 1e-6 * cap:
        raise RuntimeError(f"loop-gain cap: lambda {after['lambda_ibg']} != {cap} after kappa")
    return dict(kappa=kappa, lambda_cap=cap, lambda_ibg_unscaled=before["lambda_ibg"],
                lambda_all_unscaled=before["lambda_all"], lambda_ibg=after["lambda_ibg"],
                lambda_all=after["lambda_all"])


def prepare(snapshot: Dict[str, Any], name: str, *, noise_seed: int,
            cap: Optional[float] = None) -> Dict[str, Any]:
    """Isolated variant snapshot (pre-settle): edited STS at the reference
    boundary phasors, one power flow, rebuilt controller, loop-gain cap
    (:func:`cap_loop_gain` at :func:`lambda_cap` unless ``cap`` is given;
    ``cap=inf`` switches it off)."""
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    cfg = snapshot["config"]
    net_full, hv = apply_edits(snapshot, name)
    net_iso = sb.isolate(dict(snapshot, net=net_full, hv=hv))
    sb.make_plant(net_iso, cfg).advance()
    ctrl = build_sts_controller(net_iso, net_full, hv, cfg, snapshot["controller"],
                                noise_seed=noise_seed)
    gain = cap_loop_gain(ctrl, lambda_cap() if cap is None else float(cap))
    return dict(sts_id=snapshot["sts_id"], step=int(snapshot["step"]),
                time_s=float(snapshot["time_s"]), config=cfg, hv=hv, net=net_iso,
                controller=ctrl, isolated=True, variant=name, loop_gain=gain,
                coupler_positions=coupler_positions(name),
                q_set_coupled_mvar=snapshot.get("q_set_coupled_mvar"))


def declared_at(snap: Dict[str, Any], *, noise_seed: int) -> Dict[str, Any]:
    """CAIR the controller of ``snap`` declares at the first step of a request
    started from it (same measurement sample and seed as that step)."""
    from core.measurement import measure_zone_dso
    from core.measurement_noise import MeasurementNoiseModel
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    cfg = snap["config"]
    net = sb.isolate(snap)
    sb.make_plant(net, cfg).advance()
    ctrl = copy.deepcopy(snap["controller"])
    step = int(snap["step"]) + 1
    noise = MeasurementNoiseModel(dataclasses.replace(cfg.measurement_noise, seed=int(noise_seed)))
    meas = noise.apply(measure_zone_dso(net, ctrl.config, step), net, sample_id=("control", step))
    cap = ctrl.generate_capability_message(target_controller_id=f"tso_zone_{snap['hv'].zone}",
                                           measurement=meas)
    ing = sb.cair_ingredients(ctrl, meas, cap)
    return dict(cair_dmin=np.asarray(cap.q_min_mvar, float).tolist(),
                cair_dmax=np.asarray(cap.q_max_mvar, float).tolist(), cair_ingredients=ing)


def settle(var_snap: Dict[str, Any], *, noise_seed: int, horizon_s: float = 1800.0):
    """Hold the variant's interface flows for ``horizon_s``.  Returns the settled
    snapshot (None if the power flow failed) and the settle result."""
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    n = len(var_snap["hv"].coupling_trafo_indices)
    res = sb.run_request(var_snap, np.zeros(n), horizon_s=horizon_s, noise_seed=noise_seed,
                         keep_state=True)
    st = res.pop("state")
    if res["pf_fail"]:
        return None, res
    settled = dict(var_snap, net=st["net"], controller=st["controller"], step=st["step"],
                   time_s=st["time_s"], settled_from_step=int(var_snap["step"]))
    return settled, res


# =============================================================================
#  Identity check: rebuilt reference vs captured controller
# =============================================================================

def identity_check(snapshot: Dict[str, Any], *, noise_seed: int) -> Dict[str, Any]:
    """The rebuilt ``ref`` against the captured controller: config, bounds and
    weights must be equal; the local model differs only by its linearisation
    point (anchor instead of window start), reported as relative H difference.
    Also: the model built from the isolated net at the anchor equals the one
    built from the captured full net (``build_dso_local_net`` as the runner)."""
    from sensitivity.jacobian import JacobianSensitivities
    from sensitivity.network_reduction import build_dso_local_net
    ref = prepare(snapshot, "ref", noise_seed=noise_seed, cap=float("inf"))
    new, old = ref["controller"], snapshot["controller"]
    problems = []
    for f in dataclasses.fields(old.config):
        a, b = getattr(old.config, f.name), getattr(new.config, f.name)
        if not np.array_equal(np.asarray(a, dtype=object), np.asarray(b, dtype=object)) \
                and not _same(a, b):
            problems.append(f"config.{f.name}: {a!r} != {b!r}")
    for k in ("g_w", "g_z", "g_u"):
        if not np.allclose(np.asarray(getattr(old.params, k)), np.asarray(getattr(new.params, k))):
            problems.append(f"params.{k} differs")
    for k in ("alpha", "int_max_step", "int_cooldown", "int_cooldown_s", "adapt_g_w_classes"):
        if not _same(getattr(old.params, k), getattr(new.params, k)):
            problems.append(f"params.{k} differs")
    ob, nb = old.actuator_bounds, new.actuator_bounds
    for k in ("der_indices", "der_s_rated_mva", "der_p_max_mw", "oltc_indices", "oltc_tap_min",
              "oltc_tap_max"):
        if not np.array_equal(np.asarray(getattr(ob, k)), np.asarray(getattr(nb, k))):
            problems.append(f"bounds.{k} differs")
    if list(ob.der_op_diagrams) != list(nb.der_op_diagrams):
        problems.append("bounds.der_op_diagrams differ")
    h_old = copy.deepcopy(old)._build_sensitivity_matrix()
    h_new = copy.deepcopy(new)._build_sensitivity_matrix()
    rel_h = float(np.linalg.norm(h_new - h_old) / np.linalg.norm(h_old))
    # same operating point, two builds: isolated net vs captured full net
    j_iso = JacobianSensitivities(build_dso_local_net(ref["net"], snapshot["hv"]).net)
    j_full = JacobianSensitivities(build_dso_local_net(snapshot["net"], snapshot["hv"]).net)
    c_iso = copy.deepcopy(new)
    c_iso.sensitivities = j_iso
    c_iso.invalidate_sensitivity_cache()
    c_full = copy.deepcopy(new)
    c_full.sensitivities = j_full
    c_full.invalidate_sensitivity_cache()
    h_iso, h_full = c_iso._build_sensitivity_matrix(), c_full._build_sensitivity_matrix()
    rel_build = float(np.linalg.norm(h_iso - h_full) / np.linalg.norm(h_full))
    return dict(problems=problems, rel_h_anchor_vs_window_start=rel_h,
                rel_h_isolated_vs_full_build=rel_build, h_shape=list(h_new.shape))


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="K3-SWP variant registry: guard and identity check")
    ap.add_argument("--op", type=Path, required=True, help="OP pickle (k3_ops)")
    ap.add_argument("--seed", type=int, default=None, help="noise seed (default: config seed)")
    a = ap.parse_args(argv)
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    snap = sb.load_op(a.op)
    seed = a.seed if a.seed is not None else int(snap["config"].measurement_noise.seed)
    rep = assert_controlled(snap)
    for n, f in rep.items():
        print(f"{n:12s} {VARIANTS[n]['group']:12s} {', '.join(f)}")
    print(json.dumps(identity_check(snap, noise_seed=seed), indent=1))


if __name__ == "__main__":
    main()
