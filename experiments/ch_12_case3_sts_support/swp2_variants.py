"""K3-SWP2 variant registry (Layer A first): five factors around the reference,
two levels each, plus the impedance x Q-range corners.

Design: docs/architecture/2026-11-12_ch11_k3_swp2_redesign.md, section 5.
The K3-SWP registry (``sts_variants.VARIANTS``, run 0010) stays untouched; this
module reuses its edits and adds the two zone-based IBG placements.

Transformer zones (F3, F5): an STS bus belongs to the transformer whose
interface flow changes most when 1 Mvar is injected at that bus, computed
once on the reference W6 network (``zones``) and used for every variant and
window.  Distances are series reactances over the in-service STS lines
(``sts_variants._sts_graph``).

* F3 ``split``: units are reassigned between zones -- ``balanced``: equal
  installed S_n per zone (exhaustive over the 3^n assignments, then fewest
  moves); ``concentrated``: every unit in the zone of transformer 2 (code
  position 1, the reference's largest).  A moved unit goes to the bus of its
  new zone whose distance to that zone's coupler bus is closest to the
  unit's present distance to its own zone's coupler bus.
* F5 ``distance``: every unit stays in its zone -- ``near``: at the zone's
  coupler bus; ``far``: at the zone bus farthest from it.

Code coupler positions 0, 1, 2 are transformers 1, 2, 3 in the thesis.
"""
from __future__ import annotations

import copy
import itertools
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from experiments.ch_12_case3_sts_support import sts_variants as sv

_E = Tuple[str, Dict[str, Any]]


def _v(group: str, label: str, *edits: _E) -> Dict[str, Any]:
    return dict(group=group, label=label, edits=list(edits))


VARIANTS: Dict[str, Dict[str, Any]] = {
    "ref": _v("reference", "reference"),
    # F1 IBG reactive range at fixed P (Q envelope)
    "Q0.5": _v("F1_qrange", "Q range x0.5", ("q_envelope", dict(f=0.5))),
    "Q2": _v("F1_qrange", "Q range x2", ("q_envelope", dict(f=2.0))),
    "Q4": _v("F1_qrange", "Q range x4", ("q_envelope", dict(f=4.0))),
    # F2 line series impedance (fixed topology, ratings, charging)
    "Z0.5": _v("F2_impedance", "line R, X x0.5", ("line_rx", dict(f=0.5))),
    "Z2": _v("F2_impedance", "line R, X x2", ("line_rx", dict(f=2.0))),
    # F3 split of the IBGs between transformer zones
    "split_bal": _v("F3_split", "IBGs balanced between zones", ("zone_split", dict(kind="balanced"))),
    "split_conc": _v("F3_split", "IBGs all in zone of transformer 2",
                     ("zone_split", dict(kind="concentrated"))),
    # F4 two of three transformers, constant total rating (x1.5) and unit rating
    "T23_S": _v("F4_couplers", "transformers 2, 3, rating x1.5",
                ("couplers", dict(keep=[1, 2])), ("coupler_rating", dict(f=1.5))),
    "T13_S": _v("F4_couplers", "transformers 1, 3, rating x1.5",
                ("couplers", dict(keep=[0, 2])), ("coupler_rating", dict(f=1.5))),
    "T12_S": _v("F4_couplers", "transformers 1, 2, rating x1.5",
                ("couplers", dict(keep=[0, 1])), ("coupler_rating", dict(f=1.5))),
    "T23_U": _v("F4_couplers", "transformers 2, 3, unit rating", ("couplers", dict(keep=[1, 2]))),
    "T13_U": _v("F4_couplers", "transformers 1, 3, unit rating", ("couplers", dict(keep=[0, 2]))),
    "T12_U": _v("F4_couplers", "transformers 1, 2, unit rating", ("couplers", dict(keep=[0, 1]))),
    # F5 distance to the transformer at a fixed split
    "dist_near": _v("F5_distance", "IBGs at their zone's coupler bus", ("zone_distance", dict(kind="near"))),
    "dist_far": _v("F5_distance", "IBGs at their zone's farthest bus", ("zone_distance", dict(kind="far"))),
    # I1 impedance x Q range (Layer A only)
    "Z0.5_Q0.5": _v("I1_imp_q", "R, X x0.5, Q x0.5", ("line_rx", dict(f=0.5)), ("q_envelope", dict(f=0.5))),
    "Z0.5_Q2": _v("I1_imp_q", "R, X x0.5, Q x2", ("line_rx", dict(f=0.5)), ("q_envelope", dict(f=2.0))),
    "Z2_Q0.5": _v("I1_imp_q", "R, X x2, Q x0.5", ("line_rx", dict(f=2.0)), ("q_envelope", dict(f=0.5))),
    "Z2_Q2": _v("I1_imp_q", "R, X x2, Q x2", ("line_rx", dict(f=2.0)), ("q_envelope", dict(f=2.0))),
    # added 2026-11-13 (author): concentration behind transformers 1 and 3, X alone, a fourth coupler
    "split_conc_T1": _v("F3_split", "IBGs all in zone of transformer 1",
                        ("zone_split", dict(kind="concentrated", zone=0))),
    "split_conc_T3": _v("F3_split", "IBGs all in zone of transformer 3",
                        ("zone_split", dict(kind="concentrated", zone=2))),
    "X0.5": _v("F2_impedance", "line X x0.5 (R held)", ("line_x", dict(f=0.5))),
    "X2": _v("F2_impedance", "line X x2 (R held)", ("line_x", dict(f=2.0))),
    "T1234_U": _v("F4_couplers", "fourth transformer bus 68 - IEEE 15, unit rating",
                  ("add_coupler", dict(sts_bus=68, ts_bus_name="15", template_pos=1))),
    "T1234_S": _v("F4_couplers", "fourth transformer bus 68 - IEEE 15, rating x0.75",
                  ("add_coupler", dict(sts_bus=68, ts_bus_name="15", template_pos=1)),
                  ("coupler_rating", dict(f=0.75))),
}
NEW_2026_11_13 = ("split_conc_T1", "split_conc_T3", "X0.5", "X2", "T1234_U", "T1234_S")

#: impedance x Q-range grid for the parameter maps (author 2026-11-13: "heatmaps showing
#: capabilities in dependence of two parameters"); factors in steps of sqrt(2)
GRID_Z = (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0)
GRID_Q = (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0, 2 ** 1.5, 4.0)


def _grid() -> Dict[str, Dict[str, Any]]:
    out = {}
    for fz in GRID_Z:
        for fq in GRID_Q:
            edits = []
            if abs(fz - 1.0) > 1e-9:
                edits.append(("line_rx", dict(f=fz)))
            if abs(fq - 1.0) > 1e-9:
                edits.append(("q_envelope", dict(f=fq)))
            out[f"G_z{fz:.2f}_q{fq:.2f}"] = _v("G_imp_q", f"R, X x{fz:.2f}, Q x{fq:.2f}", *edits)
    return out


GRID: Dict[str, Dict[str, Any]] = _grid()

#: K3-ROB (docs/architecture/2026-11-15_ch11_k3_rob_wgt_design.md): every STS line of DSO_2 out,
#: one at a time, as (line index, from bus, to bus).  Unlike the meshing patterns of K3-SWP, an
#: outage that splits the STS is kept (lines 55 and 56 separate the zone of transformer 1); each
#: island keeps a coupler, so it stays supplied.
ROB_LINES: Tuple[Tuple[int, int, int], ...] = (
    (55, 63, 64), (56, 64, 65), (57, 65, 66), (58, 66, 67), (59, 67, 68), (60, 68, 69),
    (61, 65, 69), (62, 69, 70), (63, 70, 71), (64, 71, 72), (65, 69, 72))
ROB: Dict[str, Dict[str, Any]] = {
    f"L{li}": _v("R_line", f"line {li} ({a}-{b}) out", ("line_out", dict(line=li, buses=(a, b))))
    for li, a, b in ROB_LINES}
ALL: Dict[str, Dict[str, Any]] = {**VARIANTS, **GRID, **ROB}

#: a placement edit also separates voltage-dependent loads from the buses that
#: now carry an IBG (the network builder's rule, ``aux_load_buses``): new aux
#: buses and links, load buses and the aux fields of the HV metadata
_SEPARATION = frozenset({("load", "bus"), ("bus", "<structure>"), ("line", "<structure>"),
                         ("hv", "internal_aux_bus_indices"), ("hv", "internal_aux_parent_buses"),
                         ("hv", "internal_aux_line_indices")})
EDIT_FIELDS: Dict[str, FrozenSet[Tuple[str, str]]] = {
    **sv.EDIT_FIELDS,
    "zone_split": frozenset({("sgen", "bus")}) | _SEPARATION,
    "zone_distance": frozenset({("sgen", "bus")}) | _SEPARATION,
    "line_x": frozenset({("line", "x_ohm_per_km")}),
    "line_out": frozenset({("line", "in_service"), ("hv", "line_indices")}),
    "add_coupler": frozenset({("trafo3w", "<structure>"), ("bus", "<structure>"),
                              ("hv", "coupling_trafo_indices"), ("hv", "coupling_ieee_buses"),
                              ("hv", "coupling_hv_bus_indices"), ("hv", "coupling_lv_bus_indices")}),
}


# =============================================================================
#  Zones
# =============================================================================

def zones(snapshot: Dict[str, Any]) -> Dict[int, int]:
    """STS bus -> coupler position whose interface flow changes most for a
    1 Mvar injection at the bus (AC power flow on the isolated reference)."""
    import pandapower as pp
    from experiments.ch_12_case3_sts_support.k3_swp2_cap import layer_a_net
    net, sets, _ = layer_a_net(snapshot)
    out = {}
    for b in sets.v_buses:
        n = copy.deepcopy(net)
        pp.create_sgen(n, int(b), p_mw=0.0, q_mvar=1.0, name="zone_probe")
        pp.runpp(n, calculate_voltage_angles=True)
        dq = np.array([float(n.res_trafo3w.at[t, "q_hv_mvar"]) for t in sets.trafos]) - sets.q_base
        out[int(b)] = int(np.argmax(-dq))          # injection lowers the import most there
    return out


def _dist(net, hv) -> Dict[int, Dict[int, float]]:
    import networkx as nx
    return dict(nx.all_pairs_dijkstra_path_length(sv._sts_graph(net, hv)))


def _zone_buses(zmap: Dict[int, int], j: int) -> List[int]:
    return sorted(b for b, z in zmap.items() if z == j)


def _matching_bus(dist, zmap, cpl, unit_bus: int, target_zone: int) -> int:
    """Bus of ``target_zone`` whose distance to its coupler bus is closest to the
    unit's distance to its own zone's coupler bus."""
    d0 = dist[unit_bus][cpl[zmap[unit_bus]]]
    c = cpl[target_zone]
    return min(_zone_buses(zmap, target_zone), key=lambda b: (abs(dist[b][c] - d0), b))


def split_assignment(sn: Dict[int, float], zone0: Dict[int, int], n_zones: int,
                     kind: str, zone: int = 1) -> Dict[int, int]:
    """Unit -> zone: ``balanced`` minimises the largest deviation of the zone S_n
    sums from an equal third, then the number of moved units; ``concentrated``
    puts every unit into ``zone`` (default 1, transformer 2)."""
    units = sorted(sn)
    if kind == "concentrated":
        return {s: int(zone) for s in units}
    if kind != "balanced":
        raise ValueError(f"unknown split {kind!r}")
    tot = sum(sn.values())
    best, best_key = None, None
    for combo in itertools.product(range(n_zones), repeat=len(units)):
        sums = [0.0] * n_zones
        for s, z in zip(units, combo):
            sums[z] += sn[s]
        dev = max(abs(x - tot / n_zones) for x in sums)
        moves = sum(1 for s, z in zip(units, combo) if z != zone0[s])
        key = (round(dev, 6), moves, combo)
        if best_key is None or key < best_key:
            best, best_key = combo, key
    return dict(zip(units, best))


def _separate(net, hv):
    """Voltage-dependent loads off every bus that now carries an IBG, onto a new
    internal aux bus behind the builder's short link
    (``network.ieee39.aux_load_buses.separate_colocated_zip_loads``).

    Why: pandapower folds sgens into the bus load and applies the bus's ZIP
    shares to the net injection, so an IBG at a constant-current load bus
    injects P x |V| (shown 2026-11-12 on a toy: 8 MW -> 8.35 MW at 1.04 pu).
    The network builder separates loads from every IBG bus for this reason;
    a placement edit must do the same."""
    import dataclasses
    from network.ieee39.aux_load_buses import separate_colocated_zip_loads
    aux, parents, lines = separate_colocated_zip_loads(
        net, load_indices=[int(i) for i in hv.load_indices],
        injection_sgen_indices=[int(s) for s in hv.sgen_indices],
        aux_subnet="DN_AUX", name_prefix=str(hv.net_id))
    if not aux:
        return hv
    return dataclasses.replace(
        hv, internal_aux_bus_indices=tuple(hv.internal_aux_bus_indices) + tuple(aux),
        internal_aux_parent_buses=tuple(hv.internal_aux_parent_buses) + tuple(parents),
        internal_aux_line_indices=tuple(hv.internal_aux_line_indices) + tuple(lines))


def _edit_zone_split(net, hv, ctx, *, kind: str, zone: int = 1):
    zmap = ctx["zones"]
    cpl = [int(b) for b in hv.coupling_hv_bus_indices]
    if len(cpl) != 3:
        raise ValueError("zone_split acts on the reference coupler set")
    dist = _dist(net, hv)
    units = [int(s) for s in hv.sgen_indices]
    bus0 = {s: int(net.sgen.at[s, "bus"]) for s in units}
    zone0 = {s: zmap[bus0[s]] for s in units}
    sn = {s: float(net.sgen.at[s, "sn_mva"]) for s in units}
    target = split_assignment(sn, zone0, len(cpl), kind, zone)
    for s in units:
        if target[s] != zone0[s]:
            net.sgen.at[s, "bus"] = _matching_bus(dist, zmap, cpl, bus0[s], target[s])
    return _separate(net, hv)


def _edit_zone_distance(net, hv, ctx, *, kind: str):
    zmap = ctx["zones"]
    cpl = [int(b) for b in hv.coupling_hv_bus_indices]
    dist = _dist(net, hv)
    for s in (int(x) for x in hv.sgen_indices):
        z = zmap[int(net.sgen.at[s, "bus"])]
        if kind == "near":
            net.sgen.at[s, "bus"] = cpl[z]
        elif kind == "far":
            net.sgen.at[s, "bus"] = max(_zone_buses(zmap, z), key=lambda b: (dist[b][cpl[z]], -b))
        else:
            raise ValueError(f"unknown distance {kind!r}")
    return _separate(net, hv)


def _edit_line_x(net, hv, ctx, *, f: float):
    """Series reactance of the STS lines x f, resistance held (R/X changes)."""
    lines = [int(li) for li in hv.line_indices]
    net.line.loc[lines, "x_ohm_per_km"] = net.line.loc[lines, "x_ohm_per_km"].astype(float) * float(f)
    return hv


def _edit_add_coupler(net, hv, ctx, *, sts_bus: int, ts_bus_name: str, template_pos: int = 1):
    """A further coupling transformer of the same type as reference coupler
    ``template_pos`` (ratings, impedances, vector group and tap position copied)
    between the transmission bus named ``ts_bus_name`` and STS bus ``sts_bus``,
    with a new, unloaded tertiary bus (no bank: the banks belong to the
    transmission controller).  Its boundary phasor is the snapshot's."""
    import dataclasses
    import pandapower as pp
    ref = ctx["ref_trafos"]
    if tuple(int(t) for t in hv.coupling_trafo_indices) != ref:
        raise ValueError("add_coupler: edit must act on the reference coupler set")
    ts = [int(b) for b in net.bus.index if str(net.bus.at[b, "name"]) == str(ts_bus_name)
          and float(net.bus.at[b, "vn_kv"]) > 300.0]
    if len(ts) != 1:
        raise ValueError(f"add_coupler: transmission bus {ts_bus_name!r} found {len(ts)} times")
    if int(sts_bus) not in [int(b) for b in hv.bus_indices]:
        raise ValueError(f"add_coupler: {sts_bus} is not an STS bus")
    tmpl = int(ref[template_pos])
    lv = int(pp.create_bus(net, vn_kv=float(net.trafo3w.at[tmpl, "vn_lv_kv"]),
                           name=f"{hv.net_id}|Coupler4_LV", type="b", in_service=True))
    new = int(net.trafo3w.index.max()) + 1
    net.trafo3w.loc[new] = net.trafo3w.loc[tmpl]
    net.trafo3w.loc[new, ["hv_bus", "mv_bus", "lv_bus"]] = [ts[0], int(sts_bus), lv]
    net.trafo3w.at[new, "name"] = f"{hv.net_id}|Coupler3W_TN{ts[0]}_HV{sts_bus}_added"
    net.trafo3w.at[new, "in_service"] = True
    return dataclasses.replace(
        hv, coupling_trafo_indices=tuple(hv.coupling_trafo_indices) + (new,),
        coupling_ieee_buses=tuple(hv.coupling_ieee_buses) + (int(ts_bus_name),),
        coupling_hv_bus_indices=tuple(hv.coupling_hv_bus_indices) + (int(sts_bus),),
        coupling_lv_bus_indices=tuple(hv.coupling_lv_bus_indices) + (lv,))


def _edit_line_out(net, hv, ctx, *, line: int, buses: Sequence[int]):
    """One STS line out of service (K3-ROB).  The line must join ``buses``
    (guards the registry against a renumbered network); a split of the STS is
    allowed, as long as every island keeps a coupling transformer."""
    import dataclasses
    import networkx as nx
    li = int(line)
    if li not in [int(x) for x in hv.line_indices]:
        raise ValueError(f"line_out: {li} is not an STS line")
    if {int(net.line.at[li, "from_bus"]), int(net.line.at[li, "to_bus"])} != {int(b) for b in buses}:
        raise ValueError(f"line_out: line {li} does not join {tuple(buses)}")
    net.line.at[li, "in_service"] = False
    hv = dataclasses.replace(hv, line_indices=tuple(x for x in hv.line_indices if int(x) != li))
    g = sv._sts_graph(net, hv)
    cpl = {int(b) for b in hv.coupling_hv_bus_indices}
    for comp in nx.connected_components(g):
        if not (set(comp) & cpl):
            raise ValueError(f"line_out: line {li} leaves buses {sorted(comp)} without a coupler")
    return hv


EDITS: Dict[str, Callable] = {**sv.EDITS, "zone_split": _edit_zone_split,
                              "zone_distance": _edit_zone_distance, "line_x": _edit_line_x,
                              "add_coupler": _edit_add_coupler, "line_out": _edit_line_out}


def allowed_fields(name: str):
    out = set()
    for e, _ in ALL[name]["edits"]:
        out |= set(EDIT_FIELDS[e])
    return out


def apply(snapshot: Dict[str, Any], name: str, zmap: Dict[int, int]) -> Dict[str, Any]:
    """Snapshot of variant ``name``: deep copies of net and HV metadata, edited,
    plant loops refreshed; the result is a snapshot for ``k3_swp2_cap``."""
    if snapshot["sts_id"] != sv.STS_ID:
        raise ValueError(f"the K3-SWP2 registry is written for {sv.STS_ID}")
    net = copy.deepcopy(snapshot["net"])
    hv = copy.deepcopy(snapshot["hv"])
    ctx = dict(config=snapshot["config"], time_s=float(snapshot["time_s"]), zones=dict(zmap),
               ref_trafos=tuple(int(t) for t in snapshot["hv"].coupling_trafo_indices))
    for edit, kw in ALL[name]["edits"]:
        hv = EDITS[edit](net, hv, ctx, **kw)
    sv.refresh_plant_loops(net, hv)
    out = dict(snapshot)
    out.update(net=net, hv=hv, variant=name)
    return out


def guard(snapshot: Dict[str, Any], zmap: Dict[int, int], names: Optional[Sequence[str]] = None
          ) -> Dict[str, List[str]]:
    """Every variant changes exactly fields it declares, every declared edit
    acts, and ``ref`` changes nothing (the K3-SWP rule, ``sts_variants.net_diff``)."""
    out = {}
    ref_net, ref_hv = snapshot["net"], snapshot["hv"]
    for n in (names or list(VARIANTS)):
        var = apply(snapshot, n, zmap)
        diff = sv.net_diff(ref_net, var["net"], ref_hv, var["hv"])
        # every key counts: structure ("<structure>") and metadata ("hv") changes come with
        # an empty row list (fixed 2026-11-13; before, a purely structural edit read as none)
        changed = set(diff)
        extra = sorted(f"{t}.{c}" for t, c in changed - allowed_fields(n))
        if extra:
            raise AssertionError(f"{n}: undeclared changes {extra}")
        no_edits = not ALL[n]["edits"]
        if no_edits and changed:
            raise AssertionError(f"{n} changes {sorted(changed)}")
        if not no_edits and not changed:
            raise AssertionError(f"{n}: no edit acted")
        out[n] = sorted(f"{t}.{c}" for t, c in changed)
    return out
