# -*- coding: utf-8 -*-
"""
experiments/runners/_multi_tso_helpers.py
==========================================
Private helpers for :func:`experiments.runners.multi_tso_dso.run_multi_tso_dso`.

Extracted from ``experiments/000_M_TSO_M_DSO.py`` so the main runner module
stays focused on the simulation loop itself.  Kept as a private (leading
underscore) module because the helpers are an implementation detail of the
runner -- callers should use :func:`run_multi_tso_dso` directly.

Note for monkey-patching: ``run_multi_tso_dso`` resolves
``_run_delayed_stability_analysis`` via its own module globals (it imports
the symbol at module top), so :mod:`tuning.ceilings` can still rebind the
name on the loaded ``multi_tso_dso`` module to install a capturing wrapper.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pandapower as pp
from numpy.typing import NDArray

from analysis.stability_analysis import (
    analyse_multi_zone_stability,
    MultiZoneStabilityResult,
)
from controller.dso_controller import DSOController
from controller.tso_controller import TSOController
from core.measurement import Measurement
from controller.multi_tso_coordinator import MultiTSOCoordinator, ZoneDefinition
from core.reporting import (
    write_stability_analysis_markdown,
    write_tuned_params_json,
)
from network.ieee39 import HVNetworkInfo
from configs.config import MultiTSOConfig
from experiments.helpers import ContingencyEvent, MultiTSOIterationRecord


def _collect_contingency_watch_buses(
    net: pp.pandapowerNet,
    events: List["ContingencyEvent"],
    gen_trafo_map: Dict[int, int],
) -> List[int]:
    """Grid-bus + first-order line neighbours for every fired gen-trip event."""
    watch: set[int] = set()
    for ev in events:
        if ev.element_type == "gen" and ev.action == "trip" \
                and ev.element_index in gen_trafo_map:
            t_idx = gen_trafo_map[ev.element_index]
            if t_idx in net.trafo.index:
                grid_bus = int(net.trafo.at[t_idx, "hv_bus"])
                watch.add(grid_bus)
                line_mask = (
                    (net.line["from_bus"] == grid_bus)
                    | (net.line["to_bus"] == grid_bus)
                )
                for li in net.line.index[line_mask]:
                    watch.add(int(net.line.at[li, "from_bus"]))
                    watch.add(int(net.line.at[li, "to_bus"]))
    return sorted(watch)


def _controlled_oltc_keys(obj) -> List[Tuple[str, int]]:
    """Return ``[(table, trafo_index), ...]`` controlled by a
    ``DiscreteTapControl``.

    pandapower stores the controlled index as ``element_index`` (a scalar in
    single-index mode, or an ``ndarray`` in 'loc' mode), **not** ``tid``.
    Reading ``tid`` returned -1 and silently made the whole rate-limiter a
    no-op (machine 2W and coupler 3W OLTCs were never clamped).  Falls back to
    ``tid`` for any legacy pandapower that still exposes it."""
    table = str(getattr(obj, "element", "trafo"))
    ei = getattr(obj, "element_index", None)
    if ei is None:
        ei = getattr(obj, "tid", None)
    if ei is None:
        return []
    keys: List[Tuple[str, int]] = []
    for x in np.atleast_1d(ei):
        try:
            keys.append((table, int(x)))
        except (TypeError, ValueError):
            continue
    return keys


def _snapshot_oltc_taps(
    net: pp.pandapowerNet,
) -> Dict[Tuple[str, int], int]:
    """Snapshot ``tap_pos`` of every ``DiscreteTapControl`` in ``net.controller``.

    Keyed by ``(element_table, element_idx)`` with ``element_table`` in
    ``{'trafo', 'trafo3w'}``.  Returns an empty dict if no controllers
    are installed.  Used by the local-mode OLTC rate-limit clamp to
    bound per-step tap movement (see
    :attr:`configs.config.MultiTSOConfig.local_oltc_max_step_per_dt`).
    """
    from pandapower.control import DiscreteTapControl
    snap: Dict[Tuple[str, int], int] = {}
    if not hasattr(net, "controller") or len(net.controller) == 0:
        return snap
    for cid in net.controller.index:
        obj = net.controller.at[cid, "object"]
        if not isinstance(obj, DiscreteTapControl):
            continue
        for table, tid in _controlled_oltc_keys(obj):
            if table not in net or tid not in net[table].index:
                continue
            snap[(table, tid)] = int(net[table].at[tid, "tap_pos"])
    return snap


def _clamp_oltc_taps(
    net: pp.pandapowerNet,
    snapshot: Dict[Tuple[str, int], int],
    max_step: int,
) -> List[Tuple[str, int, int, int]]:
    """Clamp each ``DiscreteTapControl``'s tap_pos to ``±max_step`` of snapshot.

    Returns a list of ``(table, tid, prev_tap, clamped_tap)`` for every
    OLTC whose tap_pos was clamped.  An empty list means no clamping
    happened; the caller can skip the re-run PF.  Modifies
    ``net[table].tap_pos`` in place.
    """
    from pandapower.control import DiscreteTapControl
    moved: List[Tuple[str, int, int, int]] = []
    if not snapshot or not hasattr(net, "controller") or len(net.controller) == 0:
        return moved
    if max_step < 0:
        return moved
    for cid in net.controller.index:
        obj = net.controller.at[cid, "object"]
        if not isinstance(obj, DiscreteTapControl):
            continue
        for table, tid in _controlled_oltc_keys(obj):
            key = (table, tid)
            if key not in snapshot:
                continue
            prev = snapshot[key]
            curr = int(net[table].at[tid, "tap_pos"])
            delta = curr - prev
            if abs(delta) <= max_step:
                continue
            clamped = prev + (max_step if delta > 0 else -max_step)
            net[table].at[tid, "tap_pos"] = int(clamped)
            moved.append((table, tid, prev, int(clamped)))
    return moved


def taps_changed(prev_taps, new_taps) -> bool:
    """True if any machine-transformer tap of an area moved at this dispatch
    (``new_taps`` as the TS-MIQP wrote them, possibly as floats)."""
    return any(int(round(float(n))) != int(p) for n, p in zip(new_taps, prev_taps))


def set_coupler_relay_band(net, coupler_indices, v_target_pu: float, tol_pu: float) -> int:
    """Set the band of the coupler relays (``DiscreteTapControl`` on ``trafo3w``)
    to ``v_target_pu`` +/- ``tol_pu`` (``coupler_relay_tol_pu``, 2026-11-10).

    Only the relays of the listed couplers change; any other controller (machine
    transformers, Q(V) loops) is left as it is.  Returns the number of relays set.
    """
    from pandapower.control import DiscreteTapControl
    idx = {int(t) for t in coupler_indices}
    n = 0
    if not hasattr(net, "controller"):
        return n
    for _, row in net.controller.iterrows():
        c = row["object"]
        if (isinstance(c, DiscreteTapControl)
                and getattr(c, "element", None) == "trafo3w"
                and int(np.atleast_1d(c.element_index)[0]) in idx):
            c.vm_lower_pu = float(v_target_pu) - float(tol_pu)
            c.vm_upper_pu = float(v_target_pu) + float(tol_pu)
            n += 1
    return n


def hold_area_couplers(
    area_commit: Dict[int, bool],
    area_dso_ids: Dict[int, List[str]],
    dso_controllers: Dict[str, object],
    n_iterations: int,
) -> Dict[int, List[str]]:
    """"Hold over dispatch" (``sts_coupler_hold_scope == 'area'``, 2026-11-06).

    For every area with a TS discrete commit at this dispatch (bank or
    machine-transformer tap), hold the coupler OLTCs of each of its STS
    controllers for ``n_iterations`` STS steps via ``hold_oltcs`` (which keeps
    a longer running lock).  Returns ``{area: [held STS ids]}``; areas without
    a commit, STSs without a controller (local mode) and ``n_iterations <= 0``
    hold nothing.
    """
    held: Dict[int, List[str]] = {}
    if n_iterations <= 0:
        return held
    for z, hit in area_commit.items():
        if not hit:
            continue
        for d in dict.fromkeys(area_dso_ids.get(z, ())):
            ctrl = dso_controllers.get(d)
            if ctrl is None:
                continue
            ctrl.hold_oltcs(int(n_iterations))
            held.setdefault(z, []).append(str(d))
    return held


def measured_vm(meas: Measurement, buses: List[int]) -> NDArray[np.float64]:
    """Measured voltages [pu] of ``buses`` in a DSO ``Measurement``, whose
    ``bus_indices`` span the whole plant in ascending order."""
    bi = np.asarray(meas.bus_indices)
    want = np.asarray(buses, dtype=bi.dtype)
    pos = np.searchsorted(bi, want)
    if np.any(pos >= bi.size) or np.any(bi[np.minimum(pos, bi.size - 1)] != want):
        raise KeyError(f"buses {list(buses)} not in the DSO measurement")
    return np.asarray(meas.voltage_magnitudes_pu, dtype=np.float64)[pos]


def coupler_bus_mean_vm(meas: Measurement, hv_buses: List[int]) -> float:
    """Mean measured voltage [pu] of ``hv_buses`` (the TS-side buses of an
    STS's interface couplers)."""
    return float(np.mean(measured_vm(meas, hv_buses)))


def dip_hold_release_reason(
    v_sts: NDArray[np.float64], v_min: float, v_max: float, v_margin: float,
    q_now: NDArray[np.float64], q_min: NDArray[np.float64],
    q_max: NDArray[np.float64], headroom_share: float,
) -> Optional[str]:
    """Safeguards of the dip hold (2026-11-12).  Returns why a running hold
    must end now, or ``None`` to keep it:

    * ``'v_band'`` -- a measured STS voltage lies outside
      ``[v_min + v_margin, v_max - v_margin]``;
    * ``'der_headroom'`` -- the upward DER reactive headroom
      ``sum(max(q_max - q_now, 0))`` is below ``headroom_share`` times the DER
      reactive range ``sum(q_max - q_min)`` (skipped for a zero range)."""
    v = np.asarray(v_sts, dtype=float)
    if v.size and (np.min(v) < v_min + v_margin or np.max(v) > v_max - v_margin):
        return "v_band"
    rng = float(np.sum(np.asarray(q_max, float) - np.asarray(q_min, float)))
    if rng > 0.0:
        head = float(np.sum(np.maximum(np.asarray(q_max, float) - np.asarray(q_now, float), 0.0)))
        if head < headroom_share * rng:
            return "der_headroom"
    return None


def coupler_dip_trigger(v_prev: Optional[float], v_now: float,
                        threshold_mpu: float) -> Optional[float]:
    """Rate trigger of the STS coupler hold (``sts_coupler_dip_hold_mpu``,
    2026-11-12).  Returns the change ``(v_now - v_prev)`` in mpu if it is a
    DIP larger than ``threshold_mpu``, else ``None``.  No previous value or a
    threshold <= 0 never fires; voltage rises never fire."""
    if v_prev is None or threshold_mpu <= 0.0:
        return None
    dv_mpu = (float(v_now) - float(v_prev)) * 1e3
    return dv_mpu if dv_mpu < -float(threshold_mpu) else None


def rebase_pcc_inputs(
    ctrl: TSOController,
    measurement: Measurement,
    trafo_indices: Optional[List[int]],
    offsets: Dict[int, float],
) -> Dict[int, float]:
    """Hand-over of the parent's interface inputs (``tso_pcc_rebase``,
    2026-11-20).

    The TS-OFO steps ``u(k+1) = u(k) + sigma`` from its own last command.
    This replaces the PCC entries of ``u(k)`` for ``trafo_indices`` (all
    PCC couplers of ``ctrl`` if ``None``) by the realised value

        Q_meas,j - offsets[j],

    the measured HV-side flow of the coupler minus the persistent TSO-bank
    feedforward ``q_itf_sh_offset`` (the STS is dispatched ``u_pcc + offset``,
    so the realised ``u_pcc`` is the flow minus the offset; the CAIR band of
    the same dispatch is anchored the same way).  Call it before the
    controller's step.  Returns ``{trafo: realised - commanded}`` [Mvar] for
    every entry it changed; couplers missing from the measurement are left
    alone.
    """
    if ctrl._u_current is None:
        return {}
    pcc = [int(t) for t in ctrl.config.pcc_trafo_indices]
    if not pcc:
        return {}
    want = set(pcc) if trafo_indices is None else (
        {int(t) for t in trafo_indices} & set(pcc))
    if not want:
        return {}
    mapping = ctrl.config.der_mapping
    n_der = mapping.n_der if mapping is not None else len(ctrl.config.der_indices)
    itf = [int(t) for t in np.asarray(measurement.interface_transformer_indices)]
    q_meas = np.asarray(measurement.interface_q_hv_side_mvar, dtype=np.float64)
    shifts: Dict[int, float] = {}
    for i, t in enumerate(pcc):
        if t not in want or t not in itf:
            continue
        new = float(q_meas[itf.index(t)]) - float(offsets.get(t, 0.0))
        old = float(ctrl._u_current[n_der + i])
        ctrl._u_current[n_der + i] = new
        shifts[t] = new - old
    return shifts


def shift_pcc_inputs(
    ctrl: TSOController,
    deltas: Dict[int, float],
) -> Dict[int, float]:
    """Add ``deltas[trafo]`` [Mvar] to the PCC entries of the parent's state
    ``u(k)`` (``tso_pcc_rebase='droop'``, 2026-11-20): the droop share of the
    interface droop is handed over, while the command itself (and with it a
    request the STS could not realise) is kept.  Returns the applied shifts."""
    if ctrl._u_current is None or not deltas:
        return {}
    pcc = [int(t) for t in ctrl.config.pcc_trafo_indices]
    mapping = ctrl.config.der_mapping
    n_der = mapping.n_der if mapping is not None else len(ctrl.config.der_indices)
    out: Dict[int, float] = {}
    for i, t in enumerate(pcc):
        if t in deltas:
            ctrl._u_current[n_der + i] += float(deltas[t])
            out[t] = float(deltas[t])
    return out


class _OLTCRateLimiter:
    """Per-step ``DiscreteTapControl`` rate limiter for local-mode OLTCs.

    Wraps :func:`_snapshot_oltc_taps` / :func:`_clamp_oltc_taps` with a
    persistent ``last_change_time_s`` map so each OLTC can be locked for
    ``cooldown_s`` simulation seconds after every actual tap movement,
    in addition to the existing per-step ``±max_step`` clamp.

    Usage pattern (once per outer simulation step, around every plant
    PF):

     limiter = _OLTCRateLimiter(max_step=1, cooldown_s=30.0)
     # at the top of every step:
     limiter.snapshot(net)
     # after every pp.runpp(run_control=True):
     moved = limiter.clamp(net, time_s)
     if moved:
    ...     core.plant.runpp_relays_held(net, ...)

    The re-solve holds the relays and keeps the DER Q(V) loops active.  It
    was ``run_control=False`` until 2026-11-07, which froze the droops at the
    state they had reached with the relays free.
    """

    def __init__(self, max_step: int, cooldown_s: float,
                 cooldown_by_table: Optional[Dict[str, float]] = None) -> None:
        self.max_step: int = int(max_step)
        self.cooldown_s: float = float(cooldown_s)
        #: Per-element-table cooldown override (e.g. ``{"trafo": 180.0,
        #: "trafo3w": 60.0}`` to rate-limit machine 2W (MT) OLTCs and coupler
        #: 3W (NC) OLTCs at different wall-clock rates).  Tables absent from
        #: this map fall back to the scalar ``cooldown_s``.
        self._cooldown_by_table: Dict[str, float] = {
            str(k): float(v) for k, v in (cooldown_by_table or {}).items()
        }
        self._snapshot: Dict[Tuple[str, int], int] = {}
        self._last_change_time_s: Dict[Tuple[str, int], float] = {}
        #: OLTCs whose move was accepted by a clamp since the last
        #: :meth:`snapshot`, mapped to their ``last_change_time_s`` before
        #: that move (``None`` if they had none).  A move accepted earlier in
        #: the same step is not a second move: later clamps of the step must
        #: not revert it under the cooldown gate (fix 2026-11-06).
        self._accepted_this_step: Dict[Tuple[str, int], Optional[float]] = {}

    def _cooldown_for(self, table: str) -> float:
        """Resolve the cooldown (s) for an OLTC on ``table`` (per-table
        override if present, else the scalar ``cooldown_s``)."""
        return self._cooldown_by_table.get(table, self.cooldown_s)

    @property
    def active(self) -> bool:
        """``True`` when the limiter will do anything (either rate-cap
        or cooldown).  ``max_step < 0`` AND every cooldown ``<= 0`` means
        the limiter is a no-op and callers can skip the snapshot/clamp
        round-trip entirely."""
        return (self.max_step >= 0
                or self.cooldown_s > 0.0
                or any(v > 0.0 for v in self._cooldown_by_table.values()))

    def snapshot(self, net: pp.pandapowerNet) -> None:
        """Record every ``DiscreteTapControl`` tap_pos at the start of a
        step.  Subsequent :meth:`clamp` calls within the same step
        reference this snapshot."""
        self._snapshot = _snapshot_oltc_taps(net)
        self._accepted_this_step = {}

    def clamp(
        self,
        net: pp.pandapowerNet,
        time_s: float,
    ) -> List[Tuple[str, int, int, int]]:
        """Enforce the per-step ``±max_step`` clamp AND the wall-clock
        ``cooldown_s`` lock against this step's snapshot.

        Per OLTC, with ``delta = curr - snapshot``:
          * ``delta == 0``  → no-op.
          * ``delta != 0`` AND ``time_s − last_change_time_s < cooldown_s``
            → revert ``tap_pos`` to the snapshot (cooldown not yet
            elapsed); recorded as ``(table, tid, curr, prev)`` in the
            returned list so the caller can log the rate-limit revert.
          * Otherwise → apply the existing ``±max_step`` clamp; if the
            tap actually moved, update ``last_change_time_s[(table,
            tid)] = time_s``.

        Returns the list of OLTCs whose ``tap_pos`` was modified by this
        call (whether by clamp or by cooldown revert), so the caller
        can decide whether to re-solve with the relays held
        (``core.plant.runpp_relays_held``).

        Several clamps per step (post-profile, post-contingency, end-of-step
        PF) all compare against the same snapshot.  A move accepted by an
        earlier clamp of the step is exempt from the cooldown gate in the
        later ones; the ``±max_step`` clamp against the snapshot still
        applies.  If a later PF of the step returns the tap to its snapshot
        position, the tap did not move in this step and its previous
        ``last_change_time_s`` is restored.

        FIX 2026-11-06: before, the cooldown gate also fired for a move
        accepted earlier in the same step (``time_s - last_t == 0``), reverted
        it and restarted the lock.  Under SVR, whose end-of-step PF runs every
        step, the coupler relays could then move only when the move first
        arose in the end-of-step PF (thesis ch:case3:nominal, run 0025).
        """
        from pandapower.control import DiscreteTapControl
        moved: List[Tuple[str, int, int, int]] = []
        if not self._snapshot:
            return moved
        if not hasattr(net, "controller") or len(net.controller) == 0:
            return moved
        for cid in net.controller.index:
            obj = net.controller.at[cid, "object"]
            if not isinstance(obj, DiscreteTapControl):
                continue
            for table, tid in _controlled_oltc_keys(obj):
                key = (table, tid)
                if key not in self._snapshot:
                    continue
                prev = self._snapshot[key]
                curr = int(net[table].at[tid, "tap_pos"])
                delta = curr - prev
                moved_this_step = key in self._accepted_this_step
                if delta == 0:
                    if moved_this_step:
                        # Accepted earlier in this step, undone by a later PF
                        # of the same step: no move, so no lock.
                        before = self._accepted_this_step.pop(key)
                        if before is None:
                            self._last_change_time_s.pop(key, None)
                        else:
                            self._last_change_time_s[key] = before
                    continue
                last_t = self._last_change_time_s.get(key, float("-inf"))
                cd = self._cooldown_for(table)
                if cd > 0.0 and not moved_this_step and (time_s - last_t) < cd:
                    # Cooldown not elapsed: revert any tap movement.
                    net[table].at[tid, "tap_pos"] = int(prev)
                    moved.append((table, tid, curr, prev))
                    continue
                # Apply per-step ±max_step clamp on top of the cooldown gate
                # (max_step < 0 disables this stage).
                if self.max_step >= 0 and abs(delta) > self.max_step:
                    clamped = prev + (self.max_step if delta > 0 else -self.max_step)
                    net[table].at[tid, "tap_pos"] = int(clamped)
                    if clamped != prev:
                        self._mark_moved(key, time_s, moved_this_step)
                    moved.append((table, tid, prev, int(clamped)))
                else:
                    # The natural move (within ±max_step) is allowed.
                    self._mark_moved(key, time_s, moved_this_step)
        return moved

    def _mark_moved(self, key: Tuple[str, int], time_s: float,
                    moved_this_step: bool) -> None:
        """Record an accepted move; keep the pre-step lock time once per step."""
        if not moved_this_step:
            self._accepted_this_step[key] = self._last_change_time_s.get(key)
        self._last_change_time_s[key] = time_s


def _dump_contingency_diagnostics(
    net: pp.pandapowerNet,
    label: str,
    watch_bus_0idx: Optional[List[int]] = None,
) -> None:
    """Print gen P/Q utilisation, ext_grid load, and watched-bus voltages.

    Used around contingency events to identify whether PF divergence is a
    reactive-power / Q-limit issue vs. a slack redistribution issue.
    """
    print(f"\n  -- Contingency diagnostics: {label} --")

    # Generators: P, Q, slack weight, in_service, Q limits
    if not net.res_gen.empty:
        gen_df = pd.DataFrame(index=net.gen.index)
        gen_df["bus"] = net.gen["bus"]
        gen_df["in_srv"] = net.gen["in_service"]
        gen_df["slack_w"] = net.gen.get("slack_weight", np.nan)
        gen_df["p_mw"] = net.res_gen["p_mw"]
        gen_df["q_mvar"] = net.res_gen["q_mvar"]
        if "min_q_mvar" in net.gen.columns:
            gen_df["q_min"] = net.gen["min_q_mvar"]
        if "max_q_mvar" in net.gen.columns:
            gen_df["q_max"] = net.gen["max_q_mvar"]
        if "vm_pu" in net.gen.columns:
            gen_df["vm_set"] = net.gen["vm_pu"]
        print("  Generators:")
        print(gen_df.to_string(float_format="%.2f"))

    # ext_grid
    if not net.res_ext_grid.empty:
        eg_df = pd.DataFrame(index=net.ext_grid.index)
        eg_df["bus"] = net.ext_grid["bus"]
        eg_df["in_srv"] = net.ext_grid["in_service"]
        eg_df["slack_w"] = net.ext_grid.get("slack_weight", np.nan)
        eg_df["p_mw"] = net.res_ext_grid["p_mw"]
        eg_df["q_mvar"] = net.res_ext_grid["q_mvar"]
        if "vm_pu" in net.ext_grid.columns:
            eg_df["vm_set"] = net.ext_grid["vm_pu"]
        print("  ext_grid:")
        print(eg_df.to_string(float_format="%.2f"))

    # Aggregate: slack weight sum of in-service participants
    if "slack_weight" in net.gen.columns:
        in_srv_mask = net.gen["in_service"]
        sw_sum = float(net.gen.loc[in_srv_mask, "slack_weight"].sum())
        total_sw = float(net.gen["slack_weight"].sum())
        print(f"  slack_weight sum (in-service gens): {sw_sum:.3f} "
              f"/ total configured: {total_sw:.3f}")

    # Watched bus voltages
    if watch_bus_0idx and not net.res_bus.empty:
        buses_in = [b for b in watch_bus_0idx if b in net.res_bus.index]
        if buses_in:
            v_df = net.res_bus.loc[buses_in, ["vm_pu", "va_degree"]]
            print("  Watched bus voltages:")
            print(v_df.to_string(float_format="%.4f"))

    # Aggregate load + gen balance
    p_load = float(net.res_load["p_mw"].sum()) if not net.res_load.empty else 0.0
    q_load = float(net.res_load["q_mvar"].sum()) if not net.res_load.empty else 0.0
    p_gen = float(net.res_gen["p_mw"].sum()) if not net.res_gen.empty else 0.0
    q_gen = float(net.res_gen["q_mvar"].sum()) if not net.res_gen.empty else 0.0
    p_eg = float(net.res_ext_grid["p_mw"].sum()) if not net.res_ext_grid.empty else 0.0
    q_eg = float(net.res_ext_grid["q_mvar"].sum()) if not net.res_ext_grid.empty else 0.0
    p_sgen = float(net.res_sgen["p_mw"].sum()) if not net.res_sgen.empty else 0.0
    q_sgen = float(net.res_sgen["q_mvar"].sum()) if not net.res_sgen.empty else 0.0
    print(f"  Balance: P load={p_load:.1f}  gen={p_gen:.1f}  "
          f"ext_grid={p_eg:.1f}  sgen={p_sgen:.1f}  "
          f"Δ={p_gen + p_eg + p_sgen - p_load:.1f} MW")
    print(f"  Balance: Q load={q_load:.1f}  gen={q_gen:.1f}  "
          f"ext_grid={q_eg:.1f}  sgen={q_sgen:.1f}  "
          f"Δ={q_gen + q_eg + q_sgen - q_load:.1f} Mvar")
    print(f"  -- end diagnostics: {label} --\n")



def _measurement_values(
    element_indices: NDArray,
    values: NDArray,
    requested_indices: List[int],
) -> NDArray[np.float64]:
    """Select a metered channel by pandapower element id.

    Missing channels remain NaN.  This is deliberate: a live plot must show
    a gap instead of silently substituting the exact plant state.
    """
    positions = {
        int(idx): pos for pos, idx in enumerate(np.asarray(element_indices).ravel())
    }
    raw = np.asarray(values, dtype=float).ravel()
    selected = np.full(len(requested_indices), np.nan, dtype=np.float64)
    for out_pos, idx in enumerate(requested_indices):
        src_pos = positions.get(int(idx))
        if src_pos is not None and src_pos < raw.size:
            selected[out_pos] = raw[src_pos]
    return selected


def _finite_min_mean_max(values: NDArray) -> Optional[Tuple[float, float, float]]:
    """Return finite min/mean/max, or ``None`` when no channel is metered."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.min(arr)), float(np.mean(arr)), float(np.max(arr))


def _measurement_loading_percent(measurement: Measurement, config) -> NDArray:
    """Convert noisy line-current measurements to nameplate loading percent."""
    line_ids = list(config.current_line_indices)
    ratings = config.current_line_max_i_ka
    if not line_ids or ratings is None or len(ratings) != len(line_ids):
        return np.array([], dtype=np.float64)
    currents = _measurement_values(
        measurement.branch_indices,
        measurement.current_magnitudes_ka,
        line_ids,
    )
    ratings_arr = np.asarray(ratings, dtype=float)
    return np.divide(
        100.0 * currents,
        ratings_arr,
        out=np.full(currents.shape, np.nan, dtype=np.float64),
        where=ratings_arr > 0.0,
    )


def _normalised_q_reserve(
    q_measured: NDArray,
    q_min: NDArray,
    q_max: NDArray,
) -> NDArray[np.float64]:
    """Perceived normalised Q reserve using the same bounds as the controller."""
    q = np.asarray(q_measured, dtype=float)
    q_lo = np.asarray(q_min, dtype=float)
    q_hi = np.asarray(q_max, dtype=float)
    width = q_hi - q_lo
    return np.divide(
        np.minimum(q_hi - q, q - q_lo),
        width,
        out=np.full(q.shape, np.nan, dtype=np.float64),
        where=width > 1e-9,
    )


def _record_tso_measurement_snapshot(
    rec: MultiTSOIterationRecord,
    measurements: Dict[int, Measurement],
    zone_defs: Dict[int, ZoneDefinition],
    tie_line_map: Dict[Tuple[int, int], List[int]],
    tso_controllers: Dict[int, TSOController],
    *,
    default_v_setpoint_pu: float,
) -> None:
    """Record the noisy pre-control TSO packets used by the controllers."""
    for z, zd in zone_defs.items():
        measurement = measurements.get(z)
        controller = tso_controllers.get(z)
        if measurement is None or controller is None:
            continue
        cfg = controller.config

        voltage_bus_ids = list(cfg.voltage_bus_indices)
        voltage = _measurement_values(
            measurement.bus_indices,
            measurement.voltage_magnitudes_pu,
            voltage_bus_ids,
        )
        stats = _finite_min_mean_max(voltage)
        if stats is not None:
            rec.zone_v_meas_min[z], rec.zone_v_meas_mean[z], rec.zone_v_meas_max[z] = stats

        if cfg.v_setpoints_pu is None:
            v_ref = np.full(voltage.shape, default_v_setpoint_pu, dtype=float)
        else:
            v_ref = np.asarray(cfg.v_setpoints_pu, dtype=float)
        valid_v = np.isfinite(voltage) & np.isfinite(v_ref)
        if np.any(valid_v):
            rec.zone_v_rms_err_meas_pu[z] = float(
                np.sqrt(np.mean((voltage[valid_v] - v_ref[valid_v]) ** 2))
            )

        gen_ids = list(cfg.gen_indices)
        q_gen = _measurement_values(
            measurement.gen_indices, measurement.gen_q_mvar, gen_ids
        )
        if q_gen.size:
            rec.zone_q_gen_meas[z] = q_gen
            p_gen = _measurement_values(
                measurement.gen_indices, measurement.gen_p_mw, gen_ids
            )
            gen_vm = _measurement_values(
                measurement.gen_indices, measurement.gen_vm_pu, gen_ids
            )
            q_min, q_max = controller.actuator_bounds.compute_gen_q_bounds(
                p_gen, gen_vm
            )
            rec.gen_q_reserve_meas[z] = _normalised_q_reserve(
                q_gen, q_min, q_max
            )

        der_ids = list(cfg.der_indices)
        q_der = _measurement_values(
            measurement.der_indices, measurement.der_q_mvar, der_ids
        )
        if q_der.size:
            rec.zone_q_der_meas[z] = q_der
            p_der = _measurement_values(
                measurement.der_indices, measurement.der_p_mw, der_ids
            )
            q_min, q_max = controller.actuator_bounds.compute_der_q_bounds(p_der)
            rec.tso_der_q_reserve_meas[z] = _normalised_q_reserve(
                q_der, q_min, q_max
            )

        loading = _measurement_loading_percent(measurement, cfg)
        stats = _finite_min_mean_max(loading)
        if stats is not None:
            (
                rec.zone_line_loading_meas_min_pct[z],
                rec.zone_line_loading_meas_mean_pct[z],
                rec.zone_line_loading_meas_max_pct[z],
            ) = stats

    # A zonal packet meters tie Q at its own endpoint.  Pairs are ordered
    # (zi < zj), so the zi packet already has the record convention:
    # positive Q leaves zi toward zj.
    for pair, line_ids in tie_line_map.items():
        zi, _ = pair
        measurement = measurements.get(zi)
        if measurement is None:
            continue
        tie_q = _measurement_values(
            measurement.tie_line_indices,
            measurement.tie_line_q_mvar,
            list(line_ids),
        )
        finite = tie_q[np.isfinite(tie_q)]
        if finite.size:
            rec.zone_tie_q_meas_mvar[pair] = float(np.sum(finite))


def _record_dso_measurement_snapshot(
    rec: MultiTSOIterationRecord,
    measurements: Dict[str, Measurement],
    dso_controllers: Dict[str, DSOController],
    dso_group_map: Dict[str, str],
) -> None:
    """Record noisy pre-control DSO packets, aggregated by HV group."""
    group_voltage: Dict[str, List[float]] = {}
    group_loading: Dict[str, List[float]] = {}
    group_q_der: Dict[str, List[float]] = {}
    group_q_min: Dict[str, List[float]] = {}
    group_q_max: Dict[str, List[float]] = {}

    for dso_id, measurement in measurements.items():
        if dso_id not in dso_controllers:
            raise KeyError(f"Missing DSO controller '{dso_id}'.")
        if dso_id not in dso_group_map:
            raise KeyError(f"Missing network-group mapping for DSO '{dso_id}'.")
        controller = dso_controllers[dso_id]
        cfg = controller.config
        group_id = dso_group_map[dso_id]

        voltage = _measurement_values(
            measurement.bus_indices,
            measurement.voltage_magnitudes_pu,
            list(cfg.voltage_bus_indices),
        )
        group_voltage.setdefault(group_id, []).extend(
            voltage[np.isfinite(voltage)].tolist()
        )

        loading = _measurement_loading_percent(measurement, cfg)
        group_loading.setdefault(group_id, []).extend(
            loading[np.isfinite(loading)].tolist()
        )

        der_ids = list(cfg.der_indices)
        q_der = _measurement_values(
            measurement.der_indices, measurement.der_q_mvar, der_ids
        )
        p_der = _measurement_values(
            measurement.der_indices, measurement.der_p_mw, der_ids
        )
        q_min, q_max = controller.actuator_bounds.compute_der_q_bounds(p_der)
        if np.any(np.isfinite(q_der)):
            group_q_der.setdefault(group_id, []).append(float(np.nansum(q_der)))
            group_q_min.setdefault(group_id, []).append(float(np.nansum(q_min)))
            group_q_max.setdefault(group_id, []).append(float(np.nansum(q_max)))

        q_iface = _measurement_values(
            measurement.interface_transformer_indices,
            measurement.interface_q_hv_side_mvar,
            list(cfg.interface_trafo_indices),
        )
        rec.dso_controller_group[dso_id] = group_id
        for trafo_idx, q_value in zip(cfg.interface_trafo_indices, q_iface):
            key = f"{dso_id}|trafo_{int(trafo_idx)}"
            rec.dso_trafo_group[key] = group_id
            if np.isfinite(q_value):
                rec.dso_trafo_q_meas_mvar[key] = float(q_value)

    for group_id, values in group_voltage.items():
        stats = _finite_min_mean_max(np.asarray(values, dtype=float))
        if stats is not None:
            (
                rec.dso_group_v_meas_min_pu[group_id],
                rec.dso_group_v_meas_mean_pu[group_id],
                rec.dso_group_v_meas_max_pu[group_id],
            ) = stats
    for group_id, values in group_loading.items():
        stats = _finite_min_mean_max(np.asarray(values, dtype=float))
        if stats is not None:
            (
                rec.dso_group_i_meas_min_pct[group_id],
                rec.dso_group_i_meas_mean_pct[group_id],
                rec.dso_group_i_meas_max_pct[group_id],
            ) = stats
    for group_id, values in group_q_der.items():
        rec.dso_group_q_der_meas_mvar[group_id] = float(np.sum(values))
        rec.dso_group_q_der_meas_min_mvar[group_id] = float(
            np.sum(group_q_min[group_id])
        )
        rec.dso_group_q_der_meas_max_mvar[group_id] = float(
            np.sum(group_q_max[group_id])
        )

def _record_dso_group_and_transformer_data(
    rec: MultiTSOIterationRecord,
    net: pp.pandapowerNet,
    dso_ids: List[str],
    dsocontrollers: Dict[str, DSOController],
    dso_group_map: Dict[str, str],
    last_dso_q_set_mvar: Dict[str, Optional[NDArray]],
    hv_info_map: Dict[str, HVNetworkInfo],
) -> None:
    """
    Write DSO transformer- and network-group-level observables into rec.

    Each DSO may have multiple interface transformers (3 per HV sub-network).
    Per-trafo data is keyed by ``"{dso_id}|trafo_{trafo_idx}"``.
    """
    group_q_der: Dict[str, List[float]] = {}
    group_q_der_min: Dict[str, List[float]] = {}
    group_q_der_max: Dict[str, List[float]] = {}
    group_v_min: Dict[str, List[float]] = {}
    group_v_mean: Dict[str, List[float]] = {}
    group_v_max: Dict[str, List[float]] = {}
    # Sum of squared deviations from the controllers' own voltage setpoints and
    # the bus count, so a group of several controllers pools its buses.
    group_v_sq_dev: Dict[str, List[float]] = {}
    group_v_n: Dict[str, List[int]] = {}

    for dso_id in dso_ids:
        if dso_id not in dsocontrollers:
            raise KeyError(f"Missing DSO controller '{dso_id}'.")
        if dso_id not in dso_group_map:
            raise KeyError(f"Missing network-group mapping for DSO '{dso_id}'.")

        dso_ctrl = dsocontrollers[dso_id]
        dsocfg = dso_ctrl.config
        group_id = dso_group_map[dso_id]

        # Retrieve per-trafo Q setpoints (vector or None)
        q_set_vec = last_dso_q_set_mvar.get(dso_id)

        # Last absolute capability envelope reported upward by this DSO
        # (set by :meth:`DSOController.generate_capability_message`).  May
        # be ``None`` for the very first record before any capability
        # message has been generated.
        cap_min_vec = dso_ctrl._last_capability_q_iface_min_mvar
        cap_max_vec = dso_ctrl._last_capability_q_iface_max_mvar

        rec.dso_controller_group[dso_id] = group_id

        # Per-trafo recording
        for k, trafo_idx in enumerate(dsocfg.interface_trafo_indices):
            trafo_idx = int(trafo_idx)
            trafo_key = f"{dso_id}|trafo_{trafo_idx}"

            rec.dso_trafo_group[trafo_key] = group_id

            if q_set_vec is not None and k < len(q_set_vec):
                rec.dso_trafo_q_set_mvar[trafo_key] = float(q_set_vec[k])
            elif q_set_vec is not None:
                rec.dso_trafo_q_set_mvar[trafo_key] = float(q_set_vec[0])

            if cap_min_vec is not None and k < len(cap_min_vec):
                rec.dso_trafo_q_cap_min_mvar[trafo_key] = float(cap_min_vec[k])
                rec.dso_trafo_q_cap_max_mvar[trafo_key] = float(cap_max_vec[k])
                int_min = getattr(dso_ctrl, "_last_capability_interval_q_iface_min_mvar", None)
                int_max = getattr(dso_ctrl, "_last_capability_interval_q_iface_max_mvar", None)
                if int_min is not None and k < len(int_min):
                    rec.dso_trafo_q_cap_interval_min_mvar[trafo_key] = float(int_min[k])
                    rec.dso_trafo_q_cap_interval_max_mvar[trafo_key] = float(int_max[k])
                fac = getattr(dso_ctrl, "_last_cair_facets", None)
                if fac is not None and k == 0:
                    rec.dso_cair_facets[dso_id] = {
                        "normals": np.round(fac["normals"], 8).tolist(),
                        "lo_abs": [float(x) for x in fac["lo_abs"]],
                        "hi_abs": [float(x) for x in fac["hi_abs"]]}
                    if "ci" in fac:
                        rec.dso_cair_facets[dso_id]["ci"] = {
                            k: (np.asarray(x, dtype=float).round(6).tolist() if np.ndim(x) else float(x))
                            for k, x in fac["ci"].items()}
                    if "opf" in fac:            # dso_cair_mode="opf_ci" (2026-11-21): OPF status, runtime, linear set
                        rec.dso_cair_facets[dso_id]["opf"] = fac["opf"]

            if trafo_idx in net.res_trafo3w.index:
                rec.dso_trafo_q_actual_mvar[trafo_key] = float(
                    net.res_trafo3w.at[trafo_idx, "q_hv_mvar"]
                )
                rec.dso_trafo_p_actual_mw[trafo_key] = float(
                    net.res_trafo3w.at[trafo_idx, "p_hv_mw"]
                )
            if trafo_idx in net.trafo3w.index:
                rec.dso_trafo_tap_pos[trafo_key] = int(
                    net.trafo3w.at[trafo_idx, "tap_pos"]
                )

        # DER and voltage group data
        q_der_total = float(net.res_sgen.loc[dsocfg.der_indices, "q_mvar"].sum())
        vm_pu = net.res_bus.loc[dsocfg.voltage_bus_indices, "vm_pu"].to_numpy(dtype=float)

        # Per-DSO DER reactive power capability (sum over the DSO's DERs).
        # Used by the live plotter to draw a shaded headroom band around the
        # DER Q line. Bounds come from the VDE-AR-N 4120 capability curve in
        # actuator_bounds; they depend on the current active power dispatch.
        der_p = net.res_sgen.loc[dsocfg.der_indices, "p_mw"].to_numpy(dtype=float)
        q_min_arr, q_max_arr = dso_ctrl.actuator_bounds.compute_der_q_bounds(der_p)

        group_q_der.setdefault(group_id, []).append(q_der_total)
        group_q_der_min.setdefault(group_id, []).append(float(q_min_arr.sum()))
        group_q_der_max.setdefault(group_id, []).append(float(q_max_arr.sum()))
        if vm_pu.size > 0:
            group_v_min.setdefault(group_id, []).append(float(np.min(vm_pu)))
            group_v_mean.setdefault(group_id, []).append(float(np.mean(vm_pu)))
            group_v_max.setdefault(group_id, []).append(float(np.max(vm_pu)))
            # Per-bus deviation from the controller's own references (2026-10-16,
            # protocol D1).  Without references there is nothing to deviate
            # from, so the group gets no RMS entry rather than a guessed one.
            if dsocfg.v_setpoints_pu is not None:
                v_ref = np.asarray(dsocfg.v_setpoints_pu, dtype=float)
                if v_ref.shape != vm_pu.shape:
                    raise ValueError(
                        f"{dso_id}: v_setpoints_pu has {v_ref.size} entries for "
                        f"{vm_pu.size} voltage buses"
                    )
                group_v_sq_dev.setdefault(group_id, []).append(
                    float(np.sum((vm_pu - v_ref) ** 2)))
                group_v_n.setdefault(group_id, []).append(int(vm_pu.size))

    for group_id, values in group_q_der.items():
        rec.dso_group_q_der_mvar[group_id] = float(np.sum(values))
    for group_id, values in group_q_der_min.items():
        rec.dso_group_q_der_min_mvar[group_id] = float(np.sum(values))
    for group_id, values in group_q_der_max.items():
        rec.dso_group_q_der_max_mvar[group_id] = float(np.sum(values))
    for group_id, values in group_v_min.items():
        rec.dso_group_v_min_pu[group_id] = float(np.min(values))
    for group_id, values in group_v_mean.items():
        rec.dso_group_v_mean_pu[group_id] = float(np.mean(values))
    for group_id, values in group_v_max.items():
        rec.dso_group_v_max_pu[group_id] = float(np.max(values))
    for group_id, sq in group_v_sq_dev.items():
        n_bus = int(np.sum(group_v_n[group_id]))
        if n_bus > 0:
            rec.dso_group_v_rms_dev_pu[group_id] = float(np.sqrt(np.sum(sq) / n_bus))

    # ── HV-group live-plot aggregates (line loading %, DER P, load P/Q) ─────
    _record_hv_group_observables(rec, net, hv_info_map)


def _record_hv_group_observables(
    rec: MultiTSOIterationRecord,
    net: pp.pandapowerNet,
    hv_info_map: Dict[str, HVNetworkInfo],
) -> None:
    """Populate per-HV-group line-loading %, DER P, and load P/Q on the record.

    Works independently of controller state so it can be called from both
    the OFO and local-DSO paths.
    """
    for group_id, hv in hv_info_map.items():
        valid_lines = [li for li in hv.line_indices if li in net.res_line.index]
        if valid_lines:
            loadings = net.res_line.loc[valid_lines, "loading_percent"].to_numpy(dtype=float)
            rec.dso_group_i_max_pct[group_id]  = float(np.nanmax(loadings))
            rec.dso_group_i_mean_pct[group_id] = float(np.nanmean(loadings))
            rec.dso_group_i_min_pct[group_id]  = float(np.nanmin(loadings))
        if hv.sgen_indices:
            sgens = [s for s in hv.sgen_indices if s in net.res_sgen.index]
            if sgens:
                rec.dso_group_der_p_mw[group_id] = float(
                    net.res_sgen.loc[sgens, "p_mw"].sum()
                )
        if hv.load_indices:
            loads = [l for l in hv.load_indices if l in net.res_load.index]
            if loads:
                rec.dso_group_load_p_mw[group_id]    = float(
                    net.res_load.loc[loads, "p_mw"].sum()
                )
                rec.dso_group_load_q_mvar[group_id]  = float(
                    net.res_load.loc[loads, "q_mvar"].sum()
                )


def _record_local_dso_trafo_data(
    rec: MultiTSOIterationRecord,
    net: pp.pandapowerNet,
    hv_info_map: Dict[str, HVNetworkInfo],
) -> None:
    """Populate per-trafo Q/P actuals and tap positions in local-DSO mode."""
    for group_id, hv in hv_info_map.items():
        for k, trafo_idx in enumerate(hv.coupling_trafo_indices):
            t = int(trafo_idx)
            trafo_key = f"{group_id}|trafo_{t}"
            rec.dso_trafo_group[trafo_key] = group_id
            if t in net.res_trafo3w.index:
                rec.dso_trafo_q_actual_mvar[trafo_key] = float(
                    net.res_trafo3w.at[t, "q_hv_mvar"]
                )
                rec.dso_trafo_p_actual_mw[trafo_key] = float(
                    net.res_trafo3w.at[t, "p_hv_mw"]
                )
            if t in net.trafo3w.index:
                rec.dso_trafo_tap_pos[trafo_key] = int(
                    net.trafo3w.at[t, "tap_pos"]
                )


def _record_zone_live_plot_observables(
    rec: MultiTSOIterationRecord,
    net: pp.pandapowerNet,
    zone_defs: Dict[int, ZoneDefinition],
    tn_zone_map: Dict[int, List[int]],
    tie_line_map: Dict[Tuple[int, int], List[int]],
) -> None:
    """Populate per-zone line loadings, balance aggregates, tie-line Q, shunts.

    Called every step (after PF, regardless of run_tso/run_dso) to keep the
    live plotters fed with plant measurements.
    """
    # Per-zone line loadings + zone balance aggregates
    for z, zd in zone_defs.items():
        valid_lines = [li for li in zd.line_indices if li in net.res_line.index]
        if valid_lines:
            loadings = net.res_line.loc[valid_lines, "loading_percent"].to_numpy(dtype=float)
            rec.zone_line_loading_max_pct[z]  = float(np.nanmax(loadings))
            rec.zone_line_loading_mean_pct[z] = float(np.nanmean(loadings))
            rec.zone_line_loading_min_pct[z]  = float(np.nanmin(loadings))

        if zd.tso_der_indices:
            ders = [s for s in zd.tso_der_indices if s in net.res_sgen.index]
            if ders:
                p_arr = net.res_sgen.loc[ders, "p_mw"].to_numpy(dtype=float)
                q_arr = net.res_sgen.loc[ders, "q_mvar"].to_numpy(dtype=float)
                rec.zone_tso_der_p_mw[z]        = p_arr
                rec.zone_balance_der_p_mw[z]    = float(p_arr.sum())
                rec.zone_balance_der_q_mvar[z]  = float(q_arr.sum())

        if zd.gen_indices:
            gens = [g for g in zd.gen_indices if g in net.res_gen.index]
            if gens:
                rec.zone_balance_gen_p_mw[z]   = float(net.res_gen.loc[gens, "p_mw"].sum())
                rec.zone_balance_gen_q_mvar[z] = float(net.res_gen.loc[gens, "q_mvar"].sum())

        tn_bus_set = set(tn_zone_map.get(z, []))
        if tn_bus_set and len(net.load.index) > 0:
            zone_loads = net.load.index[net.load["bus"].isin(tn_bus_set)].tolist()
            zone_loads = [l for l in zone_loads if l in net.res_load.index]
            if zone_loads:
                rec.zone_balance_load_p_mw[z]   = float(
                    net.res_load.loc[zone_loads, "p_mw"].sum()
                )
                rec.zone_balance_load_q_mvar[z] = float(
                    net.res_load.loc[zone_loads, "q_mvar"].sum()
                )

        if zd.pcc_trafo_indices:
            pccs = [t for t in zd.pcc_trafo_indices if t in net.res_trafo3w.index]
            if pccs:
                rec.zone_balance_tso_dso_p_out_mw[z]   = float(
                    net.res_trafo3w.loc[pccs, "p_hv_mw"].sum()
                )
                rec.zone_balance_tso_dso_q_out_mvar[z] = float(
                    net.res_trafo3w.loc[pccs, "q_hv_mvar"].sum()
                )

        # Shunt states — ZoneDefinition.shunt_bus_indices holds the bus
        # indices where TSO-owned shunts are connected.  Map each bus to
        # its row in net.shunt to read the current step.  Order is
        # preserved so the plot tile stays aligned with the zone's
        # actuator vector.
        if getattr(zd, "shunt_bus_indices", None):
            steps: List[int] = []
            for sb in zd.shunt_bus_indices:
                mask = net.shunt["bus"] == sb
                if mask.any():
                    sh_idx = net.shunt.index[mask][0]
                    steps.append(int(net.shunt.at[sh_idx, "step"]))
            rec.zone_tso_shunt_states[z] = np.asarray(steps, dtype=np.int64)
        else:
            rec.zone_tso_shunt_states[z] = np.array([], dtype=np.int64)

    # Inter-zone tie-line Q flow (positive = Q leaves zi toward zj)
    for (zi, zj), line_ids in tie_line_map.items():
        total = 0.0
        any_val = False
        bus_set_i = set(tn_zone_map.get(zi, []))
        for li in line_ids:
            if li not in net.res_line.index:
                continue
            q_from = float(net.res_line.at[li, "q_from_mvar"])
            fb = int(net.line.at[li, "from_bus"])
            signed = q_from if fb in bus_set_i else -q_from
            total += signed
            any_val = True
            # Per-line flow (signed, leaving the lower-id zone zi), recorded
            # unconditionally post-PF so individual ties (e.g. L14) can be
            # isolated regardless of whether the coordinator is active.
            rec.tie_q_mvar[int(li)] = signed
        if any_val:
            rec.zone_tie_q_mvar[(zi, zj)] = total


def _ledger_feedforward(
    ledger: Dict[int, List[Dict[int, float]]],
    shunt_idx: int,
    old_level: int,
    direction: int,
    interface_ids: List[int],
    dq_model: List[float],
) -> List[float]:
    """Per-coupler interface feedforward of one committed bank step.

    ``ledger[shunt_idx]`` holds one ``{coupler: dQ}`` entry per engaged level.
    An engagement (``direction = +1``) stores and returns ``dq_model``, the
    step as the hosting DSO's pre-switch model evaluates it.  A release
    (``-1``) returns the negated top entry and drops it, so the summed
    offset of a bank is zero again at level 0.  Fails fast if the ledger
    and the bank's level disagree or the coupler set has changed.
    """
    stack = ledger.setdefault(int(shunt_idx), [])
    if len(stack) != int(old_level):
        raise ValueError(
            f"Feedforward ledger of shunt {shunt_idx} holds {len(stack)} "
            f"level(s), the bank was at level {old_level}")
    if direction == 1:
        stack.append(dict(zip((int(t) for t in interface_ids),
                              (float(dq) for dq in dq_model))))
        return [float(dq) for dq in dq_model]
    if direction != -1:
        raise ValueError(f"Bank step direction must be +1 or -1, got {direction}")
    top = stack.pop()
    if set(top) != {int(t) for t in interface_ids}:
        raise ValueError(
            f"Couplers of shunt {shunt_idx} changed between engagement "
            f"({sorted(top)}) and release ({sorted(interface_ids)})")
    return [-top[int(t)] for t in interface_ids]


#: Stacking (merit) order of :attr:`MultiTSOIterationRecord.gen_mix_p_mw`:
#: zero-marginal-cost renewables first, then the commitment order by fuel,
#: the network equivalent last.  Unknown machine types go to "Other".
_GEN_MIX_ORDER: Tuple[str, ...] = (
    "Wind STS", "PV STS", "Wind TS", "PV TS",
    "Hydro", "Nuclear", "Coal", "Other", "Equivalent",
)


def _build_gen_mix_groups(
    net: pp.pandapowerNet, meta,
) -> Dict[str, Tuple[Tuple[str, NDArray], ...]]:
    """Classify every generating element once, before the main loop.

    Returns ``{category: ((res_table, element indices), ...)}`` in
    :data:`_GEN_MIX_ORDER`, omitting empty categories.  Machines are typed by
    ``net.gen.type``; seed generators (``_TEMP``) and boundary equivalents
    (``BOUND_``) are skipped.  An sgen is TS-connected if it is a TSO DER (or
    not in subnet ``DN``), STS-connected if it is a DSO DER (or in ``DN``).
    """
    groups: Dict[str, List[Tuple[str, int]]] = {c: [] for c in _GEN_MIX_ORDER}
    fuel = {"hydro": "Hydro", "nuclear": "Nuclear", "coal": "Coal",
            "equivalent": "Equivalent"}
    for g in net.gen.index:
        if str(net.gen.at[g, "name"]).startswith("_TEMP"):
            continue
        typ = str(net.gen.at[g, "type"]) if "type" in net.gen.columns else ""
        groups[fuel.get(typ.strip().lower(), "Other")].append(("res_gen", int(g)))
    for e in net.ext_grid.index:
        groups["Equivalent"].append(("res_ext_grid", int(e)))
    tso_der = set(int(s) for s in getattr(meta, "tso_der_indices", ()))
    dso_der = set(int(s) for s in getattr(meta, "dso_der_indices", ()))
    has_subnet = "subnet" in net.sgen.columns
    for s in net.sgen.index:
        name = str(net.sgen.at[s, "name"])
        if name.startswith("BOUND_"):
            continue
        if s in tso_der:
            level = "TS"
        elif s in dso_der:
            level = "STS"
        else:
            level = "STS" if has_subnet and str(net.sgen.at[s, "subnet"]) == "DN" else "TS"
        tag = f"{net.sgen.at[s, 'type']} {name}".upper()
        kind = "Wind" if ("WP" in tag or "WIND" in tag) else ("PV" if "PV" in tag else None)
        groups[f"{kind} {level}" if kind else "Other"].append(("res_sgen", int(s)))
    out: Dict[str, Tuple[Tuple[str, NDArray], ...]] = {}
    for cat in _GEN_MIX_ORDER:
        parts = tuple(
            (table, np.array([i for t, i in groups[cat] if t == table], dtype=np.int64))
            for table in ("res_gen", "res_ext_grid", "res_sgen")
            if any(t == table for t, _ in groups[cat])
        )
        if parts:
            out[cat] = parts
    return out


def _sum_res(net: pp.pandapowerNet, table: str, idx, col: str) -> float:
    """NaN-safe sum of a result column (out-of-service rows count as 0)."""
    if len(idx) == 0:
        return 0.0
    return float(np.nansum(getattr(net, table).loc[idx, col].to_numpy(dtype=float)))


def _record_overview_observables(
    rec: MultiTSOIterationRecord,
    net: pp.pandapowerNet,
    *,
    zone_defs: Dict[int, ZoneDefinition],
    tso_controllers: Dict[int, TSOController],
    mix_groups: Dict[str, Tuple],
    tso_shunts: List[Tuple[int, int, str, int, float]],
    dso_zone: Dict[str, int],
) -> None:
    """Write the overview-window observables (plant truth) into ``rec``.

    Generation mix, per-zone reactive injection by source and per-zone
    up/down reactive reserve by source; see the field docstrings on
    :class:`MultiTSOIterationRecord`.  ``tso_shunts`` holds
    ``(shunt_idx, zone, kind, n_levels, q_step_mvar)`` per TSO tertiary bank.
    Must run after the DSO capability and tie-line recorders.
    """
    for cat, parts in mix_groups.items():
        rec.gen_mix_p_mw[cat] = sum(_sum_res(net, t, idx, "p_mw") for t, idx in parts)
    rec.total_load_res_p_mw = float(np.nansum(net.res_load["p_mw"].to_numpy(dtype=float)))

    shunt_inj: Dict[int, float] = {z: 0.0 for z in zone_defs}
    shunt_up: Dict[int, float] = {z: 0.0 for z in zone_defs}
    shunt_dn: Dict[int, float] = {z: 0.0 for z in zone_defs}
    for sh, z, kind, n_lev, q_step in tso_shunts:
        step = int(net.shunt.at[sh, "step"])
        rec.tso_shunt_step[sh] = step
        if z not in shunt_inj:
            continue
        shunt_inj[z] -= float(np.nan_to_num(net.res_shunt.at[sh, "q_mvar"]))
        # Injection reserve at nameplate (V = 1 pu): a capacitor adds Q when
        # stepped up, a reactor when stepped down.
        if kind == "MSC":
            shunt_up[z] += (n_lev - step) * q_step
            shunt_dn[z] += step * q_step
        elif kind == "MSR":
            shunt_up[z] += step * q_step
            shunt_dn[z] += (n_lev - step) * q_step

    sts_up: Dict[int, float] = {}
    sts_dn: Dict[int, float] = {}
    for key, cap_min in rec.dso_trafo_q_cap_min_mvar.items():
        z = dso_zone.get(key.split("|", 1)[0])
        q_now = rec.dso_trafo_q_actual_mvar.get(key)
        if z is None or q_now is None:
            continue
        # Q_PCC is the flow into the coupler (TS -> STS); lowering it is
        # additional injection into the TS.
        sts_up[z] = sts_up.get(z, 0.0) + max(q_now - cap_min, 0.0)
        sts_dn[z] = sts_dn.get(z, 0.0) + max(
            rec.dso_trafo_q_cap_max_mvar[key] - q_now, 0.0)

    has_type = "type" in net.gen.columns
    for z, zd in zone_defs.items():
        bounds = tso_controllers[z].actuator_bounds
        # Synchronous machines, with the network equivalent (G1, a 10 GVA
        # anchor) kept apart so it does not mask the zone's own reserve.
        sg = {"SG": [0.0, 0.0, 0.0], "Equivalent": [0.0, 0.0, 0.0]}  # q, up, dn
        if zd.gen_indices:
            gens = list(zd.gen_indices)
            on = net.gen.loc[gens, "in_service"].to_numpy(dtype=bool)
            q = np.nan_to_num(net.res_gen.loc[gens, "q_mvar"].to_numpy(dtype=float))
            p = np.nan_to_num(net.res_gen.loc[gens, "p_mw"].to_numpy(dtype=float))
            vm = net.gen.loc[gens, "vm_pu"].to_numpy(dtype=float)
            q_lo, q_hi = bounds.compute_gen_q_bounds(p, vm)
            eq = (
                net.gen.loc[gens, "type"].astype(str).str.lower().to_numpy() == "equivalent"
                if has_type else np.zeros(len(gens), dtype=bool)
            )
            for key, mask in (("SG", on & ~eq), ("Equivalent", on & eq)):
                sg[key] = [float(np.sum(q[mask])),
                           float(np.sum(np.maximum(q_hi - q, 0.0)[mask])),
                           float(np.sum(np.maximum(q - q_lo, 0.0)[mask]))]
        der_q = der_up = der_dn = 0.0
        if zd.tso_der_indices:
            ders = list(zd.tso_der_indices)
            on = net.sgen.loc[ders, "in_service"].to_numpy(dtype=bool)
            q = np.nan_to_num(net.res_sgen.loc[ders, "q_mvar"].to_numpy(dtype=float))
            p = np.nan_to_num(net.res_sgen.loc[ders, "p_mw"].to_numpy(dtype=float))
            q_lo, q_hi = bounds.compute_der_q_bounds(p)
            der_q = float(np.sum(q[on]))
            der_up = float(np.sum(np.maximum(q_hi - q, 0.0)[on]))
            der_dn = float(np.sum(np.maximum(q - q_lo, 0.0)[on]))
        q_pcc = (
            _sum_res(net, "res_trafo3w", list(zd.pcc_trafo_indices), "q_hv_mvar")
            if zd.pcc_trafo_indices else 0.0
        )
        ties = 0.0
        for (zi, zj), q_tie in rec.zone_tie_q_mvar.items():
            if zi == z:
                ties -= q_tie
            elif zj == z:
                ties += q_tie
        rec.zone_q_source_mvar[z] = {
            "SG": sg["SG"][0], "TS-DER": der_q, "MSC/MSR": shunt_inj[z],
            "STS": -q_pcc - shunt_inj[z] if zd.pcc_trafo_indices else 0.0,
            "Ties": ties, "Equivalent": sg["Equivalent"][0],
        }
        has_sts = bool(zd.pcc_trafo_indices)
        rec.zone_q_reserve_up_mvar[z] = {
            "SG": sg["SG"][1], "TS-DER": der_up, "MSC/MSR": shunt_up[z],
            "STS": sts_up.get(z, float("nan")) if has_sts else 0.0,
            "Equivalent": sg["Equivalent"][1],
        }
        rec.zone_q_reserve_dn_mvar[z] = {
            "SG": sg["SG"][2], "TS-DER": der_dn, "MSC/MSR": shunt_dn[z],
            "STS": sts_dn.get(z, float("nan")) if has_sts else 0.0,
            "Equivalent": sg["Equivalent"][2],
        }


# =============================================================================
#  Delayed stability analysis helpers
# =============================================================================

def _run_delayed_stability_analysis(
    *,
    config: "MultiTSOConfig",
    time_s: float,
    net,
    coordinator: "MultiTSOCoordinator",
    zone_defs,
    tso_controllers,
    dso_controllers,
    hv_info_map: Dict[str, "HVNetworkInfo"],
    verbose: int,
) -> "MultiZoneStabilityResult":
    """Refresh cross-sensitivities at the current operating point, run
    the multi-zone stability analysis, and save the results (per-zone +
    per-DSO g_w / alpha tables) to a markdown file under
    ``config.result_dir``.  Returns the stability result.
    """
    import os

    if verbose >= 1:
        print()
        print(f"  [stability] Running multi-zone stability analysis at t = {time_s/60.0:.1f} min ...")

    # Refresh the coordinator's cross-sensitivity blocks so the analysis
    # reflects the current operating point (profiles + controller state).
    coordinator.compute_cross_sensitivities()
    coordinator.compute_M_blocks()

    zone_ids_sorted = sorted(zone_defs.keys())
    H_blocks_stab = {k: coordinator.get_H_block(*k)
                     for k in coordinator._H_blocks}
    Q_obj_list = [zone_defs[z].q_obj_diagonal() for z in zone_ids_sorted]
    G_w_list   = [tso_controllers[z].params.g_w for z in zone_ids_sorted]
    actuator_counts = [
        {
            'n_der':  len(zone_defs[z].tso_der_indices),
            'n_pcc':  len(zone_defs[z].pcc_trafo_indices),
            'n_gen':  len(zone_defs[z].gen_indices),
            'n_oltc': len(zone_defs[z].oltc_trafo_indices),
            'n_shunt': len(zone_defs[z].shunt_bus_indices),
        }
        for z in zone_ids_sorted
    ]

    # Build DSO data for C1 analysis
    dso_data_list = []
    for dso_id_key, dso_ctrl in dso_controllers.items():
        dso_cfg_local = dso_ctrl.config
        n_interfaces = len(dso_cfg_local.interface_trafo_indices)
        n_voltage    = len(dso_cfg_local.voltage_bus_indices)
        n_current    = len(dso_cfg_local.current_line_indices)
        q_obj_dso = np.zeros(n_interfaces + n_voltage + n_current)
        q_obj_dso[:n_interfaces] = float(config.g_q)
        if dso_cfg_local.v_setpoints_pu is not None and n_voltage > 0:
            q_obj_dso[n_interfaces:n_interfaces + n_voltage] = float(config.dso_g_v)
        try:
            H_bus_dso = dso_ctrl._build_sensitivity_matrix()
            H_dso = dso_ctrl._expand_H_to_der_level(H_bus_dso)
        except Exception:
            continue
        dso_data_list.append({
            'H': H_dso, 'Q': q_obj_dso,
            'G_w': np.asarray(dso_ctrl.params.g_w).ravel(),
            'id': dso_id_key,
            'alpha': float(dso_ctrl.params.alpha),
            'actuator_counts': {
                'n_der': len(dso_cfg_local.der_indices),
                'n_oltc': len(dso_cfg_local.interface_trafo_indices),
                'n_shunt': len(dso_cfg_local.shunt_bus_indices),
            },
        })

    alpha_tso = tso_controllers[zone_ids_sorted[0]].params.alpha
    stab_result = analyse_multi_zone_stability(
        H_blocks=H_blocks_stab,
        Q_obj_list=Q_obj_list,
        G_w_list=G_w_list,
        zone_ids=zone_ids_sorted,
        zone_names=[f"Zone {z}" for z in zone_ids_sorted],
        actuator_counts=actuator_counts,
        alpha=alpha_tso,
        verbose=(verbose >= 1),
        dso_data=dso_data_list,
        tso_period_s=config.tso_period_s,
        dso_period_s=config.dso_period_s,
    )

    # Write markdown report + machine-readable JSON snapshot
    minutes = int(round(time_s / 60.0))
    md_path = os.path.join(config.result_dir,
                           f"stability_analysis_t{minutes}min.md")
    json_path = os.path.join(config.result_dir,
                             f"tuned_params_t{minutes}min.json")
    try:
        write_stability_analysis_markdown(
            md_path,
            time_s=time_s,
            config=config,
            net=net,
            zone_ids_sorted=zone_ids_sorted,
            zone_defs=zone_defs,
            tso_controllers=tso_controllers,
            dso_controllers=dso_controllers,
            hv_info_map=hv_info_map,
            stab_result=stab_result,
        )
        if verbose >= 1:
            print(f"  Stability report written to: {md_path}")
    except Exception as exc:
        if verbose >= 1:
            print(f"  WARNING: failed to write stability report to {md_path}: {exc}")

    try:
        write_tuned_params_json(
            json_path,
            time_s=time_s,
            zone_ids_sorted=zone_ids_sorted,
            zone_defs=zone_defs,
            tso_controllers=tso_controllers,
            dso_controllers=dso_controllers,
            hv_info_map=hv_info_map,
            stab_result=stab_result,
            pump_result=getattr(coordinator, "_last_pump_result", None),
        )
        if verbose >= 1:
            print(f"  Tuned params snapshot:       {json_path}")
            print(f"  (set config.load_tuned_params_path to this file "
                  f"to skip auto-tune next run)")
            print()
    except Exception as exc:
        if verbose >= 1:
            print(f"  WARNING: failed to write tuned params JSON to {json_path}: {exc}")

    return stab_result
