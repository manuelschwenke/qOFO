# -*- coding: utf-8 -*-
"""
experiments/records.py
======================
Data-classes and helper lambdas shared across the cascade and multi-zone
simulations.
"""
from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from analysis.stability_analysis import MultiZoneStabilityResult
from controller.dso_controller import DSOControllerConfig
from controller.tso_controller import TSOControllerConfig

# ---------------------------------------------------------------------------
#  Array-to-string helpers
# ---------------------------------------------------------------------------

A2S = lambda a: np.array2string(a, precision=2, suppress_small=True)
A3S = lambda a: np.array2string(a, precision=3, suppress_small=True)


# ---------------------------------------------------------------------------
#  Iteration log data-classes
# ---------------------------------------------------------------------------


@dataclass
class ContingencyEvent:
    """
    A scheduled network contingency.

    Parameters
    ----------
    minute : int
        Simulation minute at which the event occurs.
    element_type : str
        Pandapower element table: ``"line"``, ``"gen"``, ``"ext_grid"``,
        or ``"load"`` (for load connection / shedding).
    element_index : int
        Row index in the corresponding ``net.<element_type>`` table.

        For ``"load"`` events three addressing modes are supported by
        :func:`run.contingency.prepare_load_contingencies`:

        1. Pass ``element_index >= 0`` directly → trip / restore the
           existing ``net.load`` row at that index (no dormant load is
           created).  ``"connect"`` is rejected.
        2. Pass ``name=<str>`` → look up the unique row whose
           ``net.load["name"]`` matches.  ``"connect"`` is rejected.
        3. Legacy "create dormant + trip" pattern (default ``element_index = -1``
           and ``name = None``): supply ``bus`` + ``p_mw`` + ``q_mvar``; a
           dormant load is pre-created at the first ``"connect"`` event,
           subsequent ``"trip"`` / ``"restore"`` events at the same
           ``(bus, p_mw, q_mvar)`` triple reuse that load.
    action : str
        ``"trip"`` sets ``in_service = False``;
        ``"restore"`` / ``"connect"`` sets ``in_service = True``.
    name : str | None
        Optional load name for ``"load"`` events.  When set,
        :func:`prepare_load_contingencies` resolves ``element_index`` by
        exact match on ``net.load["name"]``.  Required to be unique.
    bus : int | None
        Bus index for ``"load"`` events (dormant-load mode only).
    p_mw : float
        Active power [MW] of the contingency load (dormant-load mode only).
    q_mvar : float
        Reactive power [Mvar] of the contingency load (dormant-load mode only).
    """

    minute: int
    element_type: str  # "line" | "gen" | "ext_grid" | "load"
    element_index: int = -1
    action: str = "trip"  # "trip" | "restore" | "setpoint_change" | "connect"
    new_setpoint: float = np.nan
    time_s: Optional[float] = None
    """Event time in seconds.  Overrides ``minute`` when set."""
    name: Optional[str] = None
    """Element name for ``"load"`` events; resolved to ``element_index``
    by :func:`prepare_load_contingencies`."""
    bus: Optional[int] = None
    """Bus index for load contingency events (dormant-load mode)."""
    p_mw: float = np.nan
    """Active power [MW] of contingency load (dormant-load mode)."""
    q_mvar: float = np.nan
    """Reactive power [Mvar] of contingency load (dormant-load mode)."""

    @property
    def effective_time_s(self) -> float:
        """Event time in seconds (``time_s`` if set, else ``minute * 60``)."""
        return self.time_s if self.time_s is not None else self.minute * 60.0


@dataclass
class IterationRecord:
    minute: int
    time_s: float = 0.0
    """Simulation time in seconds for this record."""
    tso_active: bool = False
    dso_active: bool = False
    # TSO optimisation variables [Q_DER | Q_PCC_set | V_gen | s_OLTC | s_shunt]
    tso_q_der_mvar: Optional[NDArray[np.float64]] = None
    tso_q_pcc_set_mvar: Optional[NDArray[np.float64]] = None
    tso_v_gen_pu: Optional[NDArray[np.float64]] = None
    tso_oltc_taps: Optional[NDArray[np.int64]] = None
    tso_shunt_states: Optional[NDArray[np.int64]] = None
    tso_objective: Optional[float] = None
    tso_solver_status: Optional[str] = None
    tso_solve_time_s: Optional[float] = None
    # DSO optimisation variables [Q_DER | s_OLTC | s_shunt]
    dso_q_der_mvar: Optional[NDArray[np.float64]] = None
    dso_oltc_taps: Optional[NDArray[np.int64]] = None
    dso_shunt_states: Optional[NDArray[np.int64]] = None
    dso_q_setpoint_mvar: Optional[NDArray[np.float64]] = None  # Q set by TSO
    dso_q_actual_mvar: Optional[NDArray[np.float64]] = (
        None  # actual Q at interface after PF
    )
    dso_objective: Optional[float] = None
    dso_solver_status: Optional[str] = None
    dso_solve_time_s: Optional[float] = None
    # Plant measurements after PF
    plant_tn_voltages_pu: Optional[NDArray[np.float64]] = None
    plant_dn_voltages_pu: Optional[NDArray[np.float64]] = None
    plant_tn_currents_ka: Optional[NDArray[np.float64]] = None  # TN line i_from_ka
    plant_dn_currents_ka: Optional[NDArray[np.float64]] = None  # DN line i_from_ka
    tso_q_gen_mvar: Optional[NDArray[np.float64]] = None  # synchronous gen Q output
    # Penalty terms (computed from plant measurements after PF)
    tso_v_penalty: Optional[float] = None  # g_v * sum((V - V_set)^2)
    dso_q_penalty: Optional[float] = None  # g_q * sum((Q - Q_set)^2)
    # Contingency events that fired this minute: list of (verbose_desc, short_label)
    contingency_events: Optional[List[tuple]] = None


@dataclass
class CascadeResult:
    """Container for all cascade simulation results."""

    log: List[IterationRecord]
    tso_config: TSOControllerConfig
    dso_config: DSOControllerConfig


# ---------------------------------------------------------------------------
#  Multi-TSO / Multi-DSO iteration record
# ---------------------------------------------------------------------------


@dataclass
class MultiTSOIterationRecord:
    """
    One timestep's worth of simulation data for the multi-zone TSO/DSO runner.

    Stores per-zone TSO outputs, plant truth, and controller measurements.
    DSO outputs are stored in the ``dso_*`` fields (indexed by dso_id string).
    """

    step:           int
    time_s:         float
    tso_active:     bool = False
    dso_active:     bool = False

    # Per-zone TSO outputs: zone_id -> array
    zone_q_der:         Dict[int, NDArray] = field(default_factory=dict)
    zone_q_pcc_set:     Dict[int, NDArray] = field(default_factory=dict)
    # Switched-shunt feedforward added to ``zone_q_pcc_set`` on dispatch,
    # parallel to it.  The STS is sent ``zone_q_pcc_set + zone_q_pcc_sh_offset``.
    zone_q_pcc_sh_offset: Dict[int, NDArray] = field(default_factory=dict)
    zone_v_gen:         Dict[int, NDArray] = field(default_factory=dict)
    zone_q_gen:         Dict[int, Any] = field(default_factory=dict)
    zone_p_gen:         Dict[int, NDArray] = field(default_factory=dict)
    zone_oltc_taps:     Dict[int, NDArray] = field(default_factory=dict)
    zone_tso_objective: Dict[int, Optional[float]] = field(default_factory=dict)
    zone_tso_status:    Dict[int, Optional[str]]   = field(default_factory=dict)
    zone_tso_solve_s:   Dict[int, Optional[float]] = field(default_factory=dict)

    # SVR diagnostics at the control call, before applying the new command.
    # Q references use GEN-then-DER order (different from the actuator u);
    # availability/block masks use zone.gen_indices order. Empty for OFO.
    zone_svr_q_level: Dict[int, float] = field(default_factory=dict)
    zone_svr_pilot_error_pu: Dict[int, float] = field(default_factory=dict)
    zone_svr_q_ref_mvar: Dict[int, NDArray] = field(default_factory=dict)
    zone_svr_gen_available: Dict[int, NDArray] = field(default_factory=dict)
    zone_svr_rpr_blocked: Dict[int, NDArray] = field(default_factory=dict)
    zone_svr_saturated: Dict[int, bool] = field(default_factory=dict)
    zone_svr_rvr_p_term_level: Dict[int, float] = field(default_factory=dict)
    zone_svr_rpr_p_term_pu: Dict[int, NDArray] = field(default_factory=dict)
    # OFO form of the SVR loops (variant O0, added 2026-10-06): active sets of
    # the one-input OFO steps.  n_active = number of monitored-bus voltage
    # constraints binding at the regional step; box = the level bound binds;
    # rpr_active = per machine, its capability (output) constraint binds;
    # rpr_box = per machine, its AVR-reference bound binds (the same
    # saturation the integral law applies).  Empty or zero for classical laws.
    zone_svr_ofo_rvr_n_active: Dict[int, int] = field(default_factory=dict)
    zone_svr_ofo_rvr_box_active: Dict[int, bool] = field(default_factory=dict)
    zone_svr_ofo_rpr_active: Dict[int, NDArray] = field(default_factory=dict)
    zone_svr_ofo_rpr_box_active: Dict[int, NDArray] = field(default_factory=dict)

    # Plant voltages per zone (after PF)
    zone_v_min:  Dict[int, float] = field(default_factory=dict)
    zone_v_max:  Dict[int, float] = field(default_factory=dict)
    zone_v_mean: Dict[int, float] = field(default_factory=dict)
    zone_v_rms_err_pu: Dict[int, float] = field(default_factory=dict)
    """Per-zone spatial RMS of ``(V_i - v_setpoint_pu)`` over the zone's
    voltage-observed EHV buses (``zd.v_bus_indices``).  Added for the CIGRE
    per-zone voltage-tracking-error figure (005_CIGRE_MULTI).  Defaulted so
    older pickles load; the plotter falls back to ``|zone_v_mean - v_set|``
    when this dict is empty."""

    bus_vm_pu: Dict[int, float] = field(default_factory=dict)
    """``{pandapower bus index: vm_pu}`` for every voltage-observed EHV bus
    and every DSO-group bus, after the end-of-step solve.

    Added 2026-07-21 for the Gate-E per-bus comparison: ``zone_v_min/max/mean``
    only give an envelope, so a static-vs-RMS voltage plot could not be drawn
    bus-by-bus -- an RMS trace inside the static envelope was unresolvable.
    Defaulted so older pickles load; consumers must treat an empty dict as
    "not recorded" rather than "no buses"."""


    # Noisy, controller-facing TSO measurement snapshot (pre-control).
    # These fields are intentionally separate from the exact post-control
    # plant fields above.  Controller/tracking plots must never silently
    # substitute plant truth when a metered sample is unavailable.
    zone_v_meas_min:  Dict[int, float] = field(default_factory=dict)
    zone_v_meas_max:  Dict[int, float] = field(default_factory=dict)
    zone_v_meas_mean: Dict[int, float] = field(default_factory=dict)
    zone_v_rms_err_meas_pu: Dict[int, float] = field(default_factory=dict)
    zone_q_gen_meas: Dict[int, NDArray] = field(default_factory=dict)
    zone_q_der_meas: Dict[int, NDArray] = field(default_factory=dict)
    zone_line_loading_meas_max_pct:  Dict[int, float] = field(default_factory=dict)
    zone_line_loading_meas_mean_pct: Dict[int, float] = field(default_factory=dict)
    zone_line_loading_meas_min_pct:  Dict[int, float] = field(default_factory=dict)
    zone_tie_q_meas_mvar: Dict[Tuple[int, int], float] = field(default_factory=dict)
    gen_q_reserve_meas: Dict[int, NDArray] = field(default_factory=dict)
    tso_der_q_reserve_meas: Dict[int, NDArray] = field(default_factory=dict)
    # Per-zone stability diagnostic from coordinator
    zone_contraction_lhs: Dict[int, float] = field(default_factory=dict)

    # DSO outputs
    dso_q_der:         Dict[str, NDArray] = field(default_factory=dict)
    dso_q_actual_mvar: Dict[str, Optional[float]] = field(default_factory=dict)
    dso_q_set_mvar:    Dict[str, Optional[float]] = field(default_factory=dict)
    dso_objective:     Dict[str, Optional[float]] = field(default_factory=dict)
    dso_status:        Dict[str, Optional[str]]   = field(default_factory=dict)

    dso_sigma_norm:    Dict[str, float] = field(default_factory=dict)
    """‖σ‖₂ of the DSO MIQP step, per DSO.  Added 2026-07-21: a controller
    that solves and *chooses* a zero step is otherwise indistinguishable
    from one that failed or was constrained, which blocked the Gate-E
    investigation into a 120 s DSO response delay."""

    dso_z_slack_max:   Dict[str, float] = field(default_factory=dict)
    """max |z| over the DSO MIQP slack variables, per DSO.  Non-zero means
    an output soft constraint (voltage / current / capability) is being
    violated and is competing with interface-Q tracking in the objective."""

    # DSO network-group aggregates
    dso_group_q_der_mvar:     Dict[str, float] = field(default_factory=dict)
    dso_group_q_der_min_mvar: Dict[str, float] = field(default_factory=dict)
    dso_group_q_der_max_mvar: Dict[str, float] = field(default_factory=dict)
    dso_group_v_min_pu:       Dict[str, float] = field(default_factory=dict)
    dso_group_v_mean_pu:      Dict[str, float] = field(default_factory=dict)
    dso_group_v_max_pu:       Dict[str, float] = field(default_factory=dict)
    dso_group_v_rms_dev_pu:   Dict[str, float] = field(default_factory=dict)
    """Per-group spatial RMS of ``(V_i - V_i^set)`` over the voltage-observed
    buses of the group's DSO controllers (true plant values after the power
    flow), ``V_i^set`` from ``DSOControllerConfig.v_setpoints_pu``.  The DS
    counterpart of ``zone_v_rms_err_pu``.  Added 2026-10-16 so the DS voltage
    metric can be the per-bus RMS the thesis text describes (protocol
    ``docs/tuning/2026-10-16_protocol_experiment_B_rerun.md``, D1); before it,
    only min/mean/max were recorded.  Defaulted so older pickles load."""

    # Noisy, controller-facing DSO measurement snapshot (pre-control).
    dso_group_q_der_meas_mvar:     Dict[str, float] = field(default_factory=dict)
    dso_group_q_der_meas_min_mvar: Dict[str, float] = field(default_factory=dict)
    dso_group_q_der_meas_max_mvar: Dict[str, float] = field(default_factory=dict)
    dso_group_v_meas_min_pu:       Dict[str, float] = field(default_factory=dict)
    dso_group_v_meas_mean_pu:      Dict[str, float] = field(default_factory=dict)
    dso_group_v_meas_max_pu:       Dict[str, float] = field(default_factory=dict)
    dso_group_i_meas_max_pct:      Dict[str, float] = field(default_factory=dict)
    dso_group_i_meas_mean_pct:     Dict[str, float] = field(default_factory=dict)
    dso_group_i_meas_min_pct:      Dict[str, float] = field(default_factory=dict)

    # Transformer-level DSO interface and OLTC data
    dso_trafo_q_set_mvar:    Dict[str, float] = field(default_factory=dict)
    dso_trafo_q_actual_mvar: Dict[str, float] = field(default_factory=dict)
    dso_trafo_q_meas_mvar:   Dict[str, float] = field(default_factory=dict)
    dso_trafo_tap_pos:       Dict[str, int] = field(default_factory=dict)

    # DSO-reported PCC Q-capability envelope, in absolute Mvar at the HV side
    # of the interface trafo (i.e. q_iface_now + reported delta).  Same key
    # convention as ``dso_trafo_q_set_mvar``.  Used by the cascade live plot
    # to overlay the achievable band behind the setpoint and actual traces.
    dso_trafo_q_cap_min_mvar: Dict[str, float] = field(default_factory=dict)
    dso_trafo_q_cap_max_mvar: Dict[str, float] = field(default_factory=dict)
    # The interval-form CAIR of the same message (absolute, Mvar), recorded
    # also when the joint box is declared (dso_cair_mode="joint_box",
    # 2026-11-20); equal to the two fields above under "interval".
    dso_trafo_q_cap_interval_min_mvar: Dict[str, float] = field(default_factory=dict)
    dso_trafo_q_cap_interval_max_mvar: Dict[str, float] = field(default_factory=dict)
    # Zonotope CAIR (dso_cair_mode="zonotope", 2026-11-20): per STS, the facets of
    # its jointly realisable set in absolute form, {"normals": [[...]],
    # "lo_abs": [...], "hi_abs": [...]}, lo_abs <= N Q_iface <= hi_abs (Mvar,
    # columns in the STS's interface order); empty otherwise.
    dso_cair_facets: Dict[str, Any] = field(default_factory=dict)

    # Explicit grouping metadata for fail-fast plotting
    dso_trafo_group:      Dict[str, str] = field(default_factory=dict)
    dso_controller_group: Dict[str, str] = field(default_factory=dict)

    # Global multi-zone stability snapshot (computed periodically)
    stability_result: Optional[MultiZoneStabilityResult] = None

    # Load-balance aggregates (for live plot)
    total_load_p_mw:    float = 0.0
    total_load_q_mvar:  float = 0.0
    total_sgen_p_mw:    float = 0.0
    total_gen_p_mw:     float = 0.0
    total_gen_q_mvar:   float = 0.0
    residual_load_p_mw: float = 0.0

    # ── Live-plot observables (added for the three-figure rework) ───────────

    # Per-zone line loadings (max / mean / min loading %) over zd.line_indices.
    zone_line_loading_max_pct:  Dict[int, float] = field(default_factory=dict)
    zone_line_loading_mean_pct: Dict[int, float] = field(default_factory=dict)
    zone_line_loading_min_pct:  Dict[int, float] = field(default_factory=dict)

    # Per-zone active-power line loss [MW], ground truth (net.res_line.pl_mw)
    # summed over exactly zd.line_indices -- the SAME EHV line set a zone's
    # TSO loss objective (TSOControllerConfig.g_loss, current_line_indices)
    # targets, so this is the right ground-truth check for "did g_loss lower
    # this zone's own losses" (mirrors total_losses_mw's role at the whole-
    # network level).  Does NOT include the zone's PCC/OLTC transformers or
    # its DSO sub-networks' own HV lines -- those sit outside the objective's
    # current_line_indices.
    zone_losses_mw: Dict[int, float] = field(default_factory=dict)

    # Per-zone TSO DER active power (array, one entry per TSO DER).
    zone_tso_der_p_mw: Dict[int, NDArray] = field(default_factory=dict)

    # Per-zone aggregate P/Q balance terms (all in MW / Mvar).
    zone_balance_der_p_mw:            Dict[int, float] = field(default_factory=dict)
    zone_balance_der_q_mvar:          Dict[int, float] = field(default_factory=dict)
    zone_balance_gen_p_mw:            Dict[int, float] = field(default_factory=dict)
    zone_balance_gen_q_mvar:          Dict[int, float] = field(default_factory=dict)
    zone_balance_load_p_mw:           Dict[int, float] = field(default_factory=dict)
    zone_balance_load_q_mvar:         Dict[int, float] = field(default_factory=dict)
    zone_balance_tso_dso_p_out_mw:    Dict[int, float] = field(default_factory=dict)
    zone_balance_tso_dso_q_out_mvar:  Dict[int, float] = field(default_factory=dict)

    # Inter-zone tie-line Q flow.  Keyed by ordered pair (zone_i, zone_j)
    # with i < j, positive = Q leaves zone i into zone j, summed over
    # all physical boundary lines between the two zones.
    zone_tie_q_mvar: Dict[Tuple[int, int], float] = field(default_factory=dict)

    # Physical reactive flow at each individual tie-line endpoint [Mvar].
    # Monitoring-only: retained for runner helpers and live SBX diagnostics.
    tie_q_mvar: Dict[int, float] = field(default_factory=dict)

    # Per-zone TSO shunt states (MSC/MSR tap positions; empty array if none).
    zone_tso_shunt_states: Dict[int, NDArray] = field(default_factory=dict)
    zone_tso_shunt_g_h: Dict[int, NDArray] = field(default_factory=dict)
    """Per-zone array of the objective gradient along each bank's column,
    ``∇_y f ᵀ H[:, j] / q_step`` [1/Mvar], in the bank order of
    ``zone_tso_shunt_states``.  Written on every TSO iteration that dispatches
    banks.  This is the quantity the step price ``g_w_tso_shunt`` is read
    against: an isolated one-level step lowers the objective iff
    ``|g_H · q_step| > g_w_tso_shunt``."""
    shunt_commits: List[Dict[str, Any]] = field(default_factory=list)
    """Committed bank, direction, new level and interface contribution
    (``zone='local'`` for a commit of the local bank rule, 2026-10-30)."""
    local_tap_moves: List[Dict[str, Any]] = field(default_factory=list)
    """Tap moves of the local TS tap relays (``trafo_idx``, ``direction``,
    ``new_pos``; :mod:`controller.local_rules`, 2026-10-30)."""
    dso_coupler_dip_hold: Dict[str, float] = field(default_factory=dict)
    """STSs whose couplers the dip trigger held at this step, with the measured
    change of the mean TS-side coupler-bus voltage [mpu] that triggered it
    (``sts_coupler_dip_hold_mpu``, 2026-11-12).  Empty when nothing fired."""
    dso_coupler_dip_release: Dict[str, str] = field(default_factory=dict)
    """STSs whose running dip hold a safeguard ended at this step, with the
    reason (``'v_band'`` or ``'der_headroom'``, 2026-11-12)."""
    dso_support_hold: Dict[str, float] = field(default_factory=dict)
    """STSs whose supply hold the dip trigger started at this step, with the
    measured change of the mean TS-side coupler-bus voltage [mpu]
    (``sts_support_hold_mpu``, 2026-11-20).  Empty when nothing fired."""
    dso_support_hold_active: Dict[str, bool] = field(default_factory=dict)
    """STSs whose step at this record was taken under the supply hold."""
    dso_support_hold_end: Dict[str, str] = field(default_factory=dict)
    """STSs whose supply hold ended at this step, with the reason
    (``'setpoint'``, ``'v_band'`` or ``'der_headroom'``)."""
    dso_support_hold_slack_mvar: Dict[str, float] = field(default_factory=dict)
    """Slack of the supply-hold row in the step at this record [Mvar]."""
    dso_q_set_eff_mvar: Dict[str, float] = field(default_factory=dict)
    """Sum over the couplers of the set-point the STS-OFO tracked at this
    step under the interface droop (``sts_iface_droop_mvar_per_pu``,
    2026-11-20) [Mvar]; the parent's set-point stays in ``dso_q_set_mvar``."""
    dso_trafo_q_set_eff_mvar: Dict[str, float] = field(default_factory=dict)
    """Per coupler (key ``"{dso_id}|trafo_{t}"`` as ``dso_trafo_q_set_mvar``),
    the set-point the STS-OFO tracked at this step under the interface droop
    [Mvar]; sums to ``dso_q_set_eff_mvar``. Logging only (2026-11-24)."""
    tso_pcc_rebase_mvar: Dict[int, float] = field(default_factory=dict)
    """Per coupler (trafo3w index), the shift of the parent's interface input
    by the rebase at this dispatch, realised minus commanded [Mvar]
    (``tso_pcc_rebase``, 2026-11-20).  Empty when no rebase acted."""

    # Per-HV-group line loading stats and balance aggregates.
    dso_group_i_max_pct:    Dict[str, float] = field(default_factory=dict)
    dso_group_i_mean_pct:   Dict[str, float] = field(default_factory=dict)
    dso_group_i_min_pct:    Dict[str, float] = field(default_factory=dict)
    dso_group_der_p_mw:     Dict[str, float] = field(default_factory=dict)
    dso_group_load_p_mw:    Dict[str, float] = field(default_factory=dict)
    dso_group_load_q_mvar:  Dict[str, float] = field(default_factory=dict)

    # Per-interface-trafo actual active power (HV side, parallel to
    # existing dso_trafo_q_actual_mvar).
    dso_trafo_p_actual_mw: Dict[str, float] = field(default_factory=dict)

    # ── Comparison metrics (used by 002_M_TSO_M_DSO_COMPARE.py) ──────────────

    total_losses_mw: float = 0.0
    """Sum of res_line.pl_mw + res_trafo.pl_mw + res_trafo3w.pl_mw across the
    whole combined network.  Filled at every step from the converged PF."""

    gen_q_headroom_mvar: Dict[int, NDArray] = field(default_factory=dict)
    """Per-zone array, parallel to ``zone_q_gen``: ``q_max(g) - |q_actual(g)|``
    for each synchronous machine in that zone (positive = remaining
    capability, zero = saturated, negative = capability violated)."""

    gen_q_reserve: Dict[int, NDArray] = field(default_factory=dict)
    """Per-zone array, parallel to ``zone_q_gen``: normalised reactive-power
    reserve of each synchronous machine,
    ``min(q_max - q, q - q_min) / (q_max - q_min)`` from the Milano §12.2.1
    capability band at the current P / terminal V.  Ranges 0 (at a limit)
    to 0.5 (mid-band); NaN where the band has zero width.  Feeds the
    post-run reserve analyses."""

    tso_der_q_reserve: Dict[int, NDArray] = field(default_factory=dict)
    """Per-zone array, parallel to ``zone_q_der``: normalised reactive-power
    reserve of each TSO-connected DER, same definition as
    ``gen_q_reserve`` but using the VDE-AR-N-4120 / STATCOM capability band
    from ``ActuatorBounds.compute_der_q_bounds`` at the current P."""

    # ── Overview observables (added 2026-11-02, live-plot rework) ──────────────
    # Defaulted so older pickles load; an empty dict means "not recorded".
    zone_tso_cost_terms: Dict[int, Dict[str, float]] = field(default_factory=dict)
    """Per-zone plant-level TS objective Φ_TS(y^k, u^k) split by term
    (``TSOController.objective_terms``), on the measurement and linearisation
    point of the TSO step; written on TSO ticks only.  Unlike
    ``zone_tso_objective`` (the step-QP optimum, a predicted change), Φ is the
    cost the steps descend, so its trajectory shows actual improvement."""
    dso_cost_terms: Dict[str, Dict[str, float]] = field(default_factory=dict)
    """Per-DSO Φ_STS split by term (``DSOController.objective_terms``);
    written on DSO ticks only."""

    gen_mix_p_mw: Dict[str, float] = field(default_factory=dict)
    """System active-power infeed by generation type [MW], plant truth.
    Synchronous machines by ``net.gen.type``; the network equivalent (G1 and
    any ext_grid) as ``"Equivalent"``; wind / PV split into TS-connected and
    STS-connected units.  Insertion order is the merit order (renewables,
    Hydro, Nuclear, Coal, Equivalent) and is the live plot's stacking order;
    absent types have no key."""
    total_load_res_p_mw: float = float("nan")
    """Σ ``net.res_load.p_mw`` after the power flow (voltage-dependent load
    included, unlike ``total_load_p_mw`` which sums the set values)."""

    zone_q_source_mvar: Dict[int, Dict[str, float]] = field(default_factory=dict)
    """Per-zone reactive injection into the TS by source [Mvar, generator
    convention, plant truth]: ``"SG"``, ``"TS-DER"``, ``"MSC/MSR"`` (TSO
    tertiary banks), ``"STS"`` (−Σ Q_PCC at the EHV side minus the tertiary
    banks, i.e. the sub-transmission exchange including coupler losses),
    ``"Ties"`` (net import over inter-zone tie lines) and ``"Equivalent"``
    (machines typed ``Equivalent``, i.e. the G1 network anchor, kept out of
    ``"SG"``)."""
    zone_q_reserve_up_mvar: Dict[int, Dict[str, float]] = field(default_factory=dict)
    """Per-zone remaining capability to INCREASE reactive injection into the
    TS [Mvar], by source: ``"SG"`` (Milano capability at current P, V_set),
    ``"TS-DER"`` (grid-code capability at current P), ``"MSC/MSR"``
    (switchable nameplate steps), ``"STS"`` (from the capability interval
    the DSOs last reported, NaN when none is reported) and ``"Equivalent"``
    (the network anchor, separate because it dwarfs the zone's own units)."""
    zone_q_reserve_dn_mvar: Dict[int, Dict[str, float]] = field(default_factory=dict)
    """Same as ``zone_q_reserve_up_mvar`` for DECREASING injection
    (absorbing more)."""
    tso_shunt_step: Dict[int, int] = field(default_factory=dict)
    """``{net.shunt index: step}`` for every TSO tertiary bank, read from the
    plant in every shunt dispatch mode (``zone_tso_shunt_states`` is empty
    unless the banks are MIQP-dispatched)."""

    # ── Slack-Q saturation diagnostic (added 2026-05-02) ────────────────────────
    # Populated post-PF in run_multi_tso_dso() to expose slack saturation in
    # pickled logs.  Defaults keep older logs loadable.
    # -- Case-2 metric inputs (2026-10-27) ---------------------------------
    # Directional synchronous capability at the step's operating point (the
    # bound the TSO-MIQP enforces, ActuatorBounds.compute_gen_q_bounds), and
    # which machine each column is, so the reserve R+/R- and u_q can exclude
    # the network equivalent and tripped machines.  Ordered as
    # zone_def.gen_indices, like zone_q_gen.
    gen_q_min_mvar: Dict[int, NDArray] = field(default_factory=dict)
    gen_q_max_mvar: Dict[int, NDArray] = field(default_factory=dict)
    # Plant excitation limiter (2026-11-11, config.plant_gen_oel): per machine
    # +1 held at the OEL, -1 at the UEL, 0 free.  Empty without the limiter.
    gen_plant_q_held: Dict[int, NDArray] = field(default_factory=dict)
    zone_gen_idx: Dict[int, NDArray] = field(default_factory=dict)
    zone_gen_in_service: Dict[int, NDArray] = field(default_factory=dict)
    zone_gen_is_slack: Dict[int, NDArray] = field(default_factory=dict)
    # Unit commitment of the run (set on step 1 only, 2026-11-07): the
    # ``net.gen`` indices kept off-line, and the scheduled events voided
    # because they act on one of them, as (time_s, gen index, action).
    uc_offline_gens: Tuple[int, ...] = ()
    uc_void_events: Tuple[Tuple[float, int, str], ...] = ()
    # Per-unit sub-transmission IBG data, every mode, with the capability of
    # the plant's own law (der_qv_local_loop._qv_capability), so u_q,STS is
    # computed with ONE capability function for every variant.  Keyed by
    # HV net_id, ordered as hv.sgen_indices (dso_der_idx).
    dso_der_idx: Dict[str, NDArray] = field(default_factory=dict)
    dso_der_p_mw: Dict[str, NDArray] = field(default_factory=dict)
    dso_der_q_mvar: Dict[str, NDArray] = field(default_factory=dict)
    dso_der_q_min_mvar: Dict[str, NDArray] = field(default_factory=dict)
    dso_der_q_max_mvar: Dict[str, NDArray] = field(default_factory=dict)
    # The plant just after an event and BEFORE any controller of this step
    # acts (post-contingency power flow); empty on steps without an event.
    # The baseline e(t_e+) of eq:case3:epost and the event impact.
    pre_control_bus_vm_pu: Dict[int, float] = field(default_factory=dict)
    pre_control_zone_v_rms_err_pu: Dict[int, float] = field(default_factory=dict)
    pre_control_trafo_q_mvar: Dict[str, float] = field(default_factory=dict)
    events_fired: List[str] = field(default_factory=list)
    # Loop gain lambda_max of each acting controller, on the first record only.
    controller_lambda_max: Dict[str, float] = field(default_factory=dict)
    # Factor applied to the central controller's g_w (1 = unscaled), first record.
    central_gw_kappa: float = float("nan")

    slack_p_mw: float = 0.0
    slack_q_mvar: float = 0.0
    slack_q_at_limit: bool = False

    # ── Voltage-stability reachability margin (added 2026-06-08) ────────────────
    # Populated post-PF in run_multi_tso_dso() when config.enable_reachability_guard
    # is set, by analysis.reachability.ReachabilityMonitor.check_step().  Records
    # the per-step nose-curve margin so the full trajectory is available even when
    # no violation occurs.  Defaults keep older logs loadable.
    reach_sigma_min_J: Optional[float] = None
    """Smallest singular value of the full power-flow Jacobian (nose proximity)."""
    reach_lambda_min_JR: Optional[float] = None
    """Minimum real eigenvalue of the reduced Q-V Jacobian; positive on the
    stable upper branch, non-positive at/beyond the saddle-node."""
    reach_critical_bus: Optional[int] = None
    """Pandapower bus index with the largest participation in the critical
    (minimum-eigenvalue) voltage-stability mode."""
