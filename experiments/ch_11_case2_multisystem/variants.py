"""
experiments/ch_11_case2_multisystem/variants.py
===============================================

The compared variants of Case Study 2 (thesis ``ch:case3``, table
``tab:case3:variants``), resolved on ONE base configuration, and the guard that
every controlled step changes only its own mechanism.

Base
----
``run_case1.base_config``: ``make_config()`` + DSO_3 x2 (the Chapter-8 batch
network) + the selected Chapter-9 paramset + horizon, no live plots.  Two
things are then fixed here rather than inherited:

* **Events.**  ``make_config()`` carries the interactive runner's own event
  list, which has drifted from the thesis reference period (a 7th load event
  since c23e67b, 2026-10-21) and is edited for other campaigns.  A Case-2 run
  therefore starts with NO events and receives its schedule explicitly from
  the producer (``ref/scenarios.py``, the MC draw, the step battery).
* **Noise.**  The measurement-noise model (accuracy class "minimum") covers
  every controller -- the classical SVR (``apply_to_svr``) and the droop's own
  terminal-voltage reading (``apply_to_der_voltage``) included -- so no variant
  reads plant truth.  ``noise_seed`` selects the realisation, so a campaign can
  give every episode its own realisation while all variants of that episode
  share it (author decision 2026-10-27).
* **Coupler hold after a sudden dip** (author decision 2026-11-12).  Every
  STS-OFO holds its couplers for :data:`DIP_HOLD_STEPS` STS steps (three TS
  periods) when the mean measured TS-side voltage of its couplers falls by
  more than :data:`DIP_HOLD_MPU` in one STS step, released early if an STS
  voltage leaves its band or the upward DER headroom falls below 5 % of the
  range (``MultiTSOConfig.sts_coupler_dip_hold_*``).  It acts only where an
  STS-OFO exists (S2, O3); the local relays of L2, S1, O2 and the central M
  are unaffected.  Being in the base, S2 and O3 keep one STS layer, as the
  2x2 design needs.  Tested on R2 (E2) in qOFO_rerun_dip runs 0002-0004
  (hold 9/18/27): coupler operations 75 -> 39, reversals 17 -> 5 at 27.

Variants
--------
==== ============================================== =====================
L2   local q(v) at both layers, taps held, no banks  floor
S1   integral RVR + RPR + safeguard (Case 1's S1)    classical, no access
S2   S1 with the couplers in the alignment law;     classical, with access
     the STS-OFOs track the resulting references
O2   TS-OFO, STS under local q(v)                    OFO, no access
O3   TS-OFO + interface set-points + STS-OFO         proposed cascade
M    one OFO on the coupled model, every step        centralised reference
==== ============================================== =====================

``M`` runs at the selected weights, with :data:`M_STS_G_V_FACTOR` times the
paramset's ``dso_g_v`` on the STS buses, and dispatches the banks through the
same holding-time / mutual-exclusion / rank-1 machinery as the zones.  Its
transmission taps and banks keep the cascade's timescale: after a switch they
are locked as long as in the cascade (:func:`ts_equivalent_cooldown`, 15 min),
the banks' own 30-min holding time on top.  The loop gain is counted over the
continuous actuators, the discrete ones being rate-limited.  Adopted
2026-10-28 (author) after the comparison of four tunings in
``results/ch_11_case2_multisystem/ref/0007_*_m_tuning`` -- the earlier uniform
scaling of all weights to the design's loop gain (kappa 2.42) slowed every
continuous actuator to tame a mode the taps and banks of all areas create when
they may move every 20 s, and left M worse than O3.

Weights of M since 2026-11-10 (author; screen and evaluation in the daily log
2026-11-10g_cen_rule_screen.md), two construction rules and one tuned factor:

* block-wise loop gain (``central_kappa_scope="blocks"``): the continuous TS
  block (AVRs, TS-IBGs) to the selected ``lambda_max_B``, the STS block (STS
  IBGs) to the STS layer's ``design_lambda_max_B_sts``, then one common factor
  back to the joint ``lambda_max_B``;
* per-switch weight of the owner (``central_switch_g_w_rule="owner"``): a tap
  or bank costs M as much, relative to its voltage effect, as it costs the
  TS-OFO of its zone (both evaluated on M's full-network model);
* since 2026-11-22 (author: "Adopt it") the same rule for the couplers
  (``central_coupler_g_w_rule="owner"``): a coupler step costs M as much,
  relative to its voltage effect, as it costs the STS-OFO of its STS at that
  controller's own voltage weight.  Before, the couplers kept
  ``g_w_dso_oltc`` x kappa_all against a quarter of the STS voltage weight,
  4-5.5x the STS-OFO's price, and M moved none (R2/R3 test runs
  ``ref/_cen_cpl_20261122``: e_v 9.37 -> 8.59 / 6.33 -> 6.18 mpu).  The old
  coupler weighting is variant ``Mkap``;
* since 2026-11-22 (author: "yes, add dip hold") the coupler hold after a
  sudden voltage dip of the STS-OFOs (``central_coupler_dip_hold``, same
  trigger, length and release as :data:`DIP_HOLD_MPU` / :data:`DIP_HOLD_STEPS`),
  so that the couplers keep the cascade's rate limits;
* the STS voltage weight :data:`M_STS_G_V_FACTOR` (tuned on R2, held fixed in
  every other scenario).  The TS : STS weight ratio has no counterpart in the
  cascade, whose TS and STS voltage weights are selected in different layers.

Author: Manuel Schwenke / Claude Code (2026-10-27)
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterable, List, Optional, Tuple

from configs.config import MultiTSOConfig
from configs.paramsets import load_paramset
from experiments.ch_10_case1_svr import run_case1 as _rc1

PARAMSET = _rc1.PARAMSET

#: Coupler hold after a sudden dip (2026-11-12): trigger [mpu per STS step]
#: and length [STS steps = 3 TS periods]; see the module docstring.
DIP_HOLD_MPU = 20.0
DIP_HOLD_STEPS = 27

#: Thesis labels the Case-2 producers report under.
TARGET = "ch:case3"

_O_STS_LABELS = dict(local_der_mode="qv", tso_q_mode="qv", dso_q_mode="qv")

VARIANTS: Dict[str, Dict[str, Any]] = {
    "L2": dict(_rc1.VARIANTS["L2"]),
    "S1": dict(_rc1.VARIANTS["S1"]),
    # S1 with access: the couplers of each area's child STS join the
    # alignment law between their neutral point and the CAIR interval edges,
    # and the STS-OFOs track the references (design note 2026-10-27, approved).
    "S2": dict(_rc1.VARIANTS["S1"], dso_mode="ofo", svr_sts_access=True),
    "O2": dict(_rc1.VARIANTS["O2"]),
    # The runner default is the cascade.  ``local_der_mode`` is only a
    # provenance label in dso_mode="ofo"; it is set as in O2 so that O2 -> O3
    # differs in ``dso_mode`` alone.
    "O3": dict(tso_mode="ofo", dso_mode="ofo", **_O_STS_LABELS),
    # One MIQP over every actuator and measurement, fired every step: it
    # replaces the 20 s STS layer as well as the 180 s TS layer, so pinning it
    # to 180 s would make the "bound" nine times slower than the scheme it
    # bounds (measured 2026-09-02, superseded ladder).  The selected weights,
    # unscaled; the transmission taps and banks keep the cascade's timescale
    # (cooldown set in ``resolved``) and the loop gain is checked over the
    # continuous actuators (author decision 2026-10-28, candidate "M_rate").
    "M": dict(control_scope="central", tso_mode="ofo", dso_mode="local",
              local_sensitivities_tso=False, local_sensitivities_dso=False,
              central_period_s=None, central_lambda_rule="continuous",
              central_kappa_scope="blocks", central_switch_g_w_rule="owner",
              central_coupler_g_w_rule="owner", central_coupler_dip_hold=True,
              **_O_STS_LABELS),
}
#: Msel: run 0026 (E2) under this name, when M was capped at 0.90 and Msel at the
#: selected design's lambda_max_B; since 12:15 that day M is the latter, so Msel = M.
#: M090: M at M_LAMBDA_FALLBACK, for a scenario in which M at the selected lambda runs
#: a period-2 cycle (author 2026-11-06: "I would at least try 1.405 since it is the
#: better argument, but if it does not work, take a lower lambda").
VARIANTS["Msel"] = dict(VARIANTS["M"])
VARIANTS["M090"] = dict(VARIANTS["M"])
#: Mkap: M as before 2026-11-22, couplers at g_w_dso_oltc x kappa_all and no coupler dip
#: hold (the CEN runs of record up to then).  Mcpl: the 2026-11-22 test runs, coupler
#: owner rule without the dip hold.
VARIANTS["Mkap"] = dict(VARIANTS["M"], central_coupler_g_w_rule="kappa",
                        central_coupler_dip_hold=False)
VARIANTS["Mcpl"] = dict(VARIANTS["M"], central_coupler_dip_hold=False)

#: Registered variants that must not enter a run of record yet.
NOT_READY: Dict[str, str] = {}

#: First wave of the reference run (S2 and M join later on the same run).
WAVE_1: List[str] = ["L2", "S1", "O2", "O3"]

_SVR_FIELDS = set(_rc1._SVR_FIELDS)

#: What each controlled step may change.  Enforced on RESOLVED configs.
STEP_ALLOWED: Dict[Tuple[str, str], set] = {
    ("L2", "S1"): _SVR_FIELDS,
    # The access step under the classical law.
    ("S1", "S2"): {"dso_mode", "svr_sts_access"},
    # The law step with the access held (objective and discrete devices too).
    ("S2", "O3"): _SVR_FIELDS | {"tso_oltc_mode", "install_tso_tertiary_shunts",
                                 "shunt_dispatch", "svr_sts_access"},
    # The law step: SVR -> OFO, which brings the MT taps and the banks.
    ("S1", "O2"): _SVR_FIELDS | {"tso_oltc_mode",
                                 "install_tso_tertiary_shunts",
                                 "shunt_dispatch"},
    # The access step under the OFO law.
    ("O2", "O3"): {"dso_mode"},
    # Information, not a rung: one controller, full model, every step --
    # a centralised reference at equal weights and equal device rate limits,
    # not a bound (author 2026-10-28).
    ("O3", "M"): {"control_scope", "dso_mode", "local_sensitivities_tso",
                  "local_sensitivities_dso", "central_period_s",
                  "central_dso_g_v", "central_lambda_target",
                  "central_lambda_rule", "central_ts_discrete_cooldown",
                  "central_kappa_scope", "central_lambda_target_sts",
                  "central_switch_g_w_rule", "central_coupler_g_w_rule",
                  "central_coupler_dip_hold"},
    # The two loop-gain rules for the centralised reference.
    ("M", "Msel"): set(),
    ("M", "M090"): {"central_lambda_target"},
    ("M", "Mkap"): {"central_coupler_g_w_rule", "central_coupler_dip_hold"},
    ("M", "Mcpl"): {"central_coupler_dip_hold"},
}


def base_config(minutes: int, events: Iterable[Any] = (),
                noise_seed: Optional[int] = None) -> MultiTSOConfig:
    """Case-1 base + the given events (none inherited) + the noise seed."""
    cfg = _rc1.base_config(minutes)
    noise = dataclasses.replace(cfg.measurement_noise, apply_to_svr=True,
                                apply_to_der_voltage=True)
    if noise_seed is not None:
        noise = dataclasses.replace(noise, seed=int(noise_seed))
    return dataclasses.replace(cfg, contingencies=list(events),
                               measurement_noise=noise,
                               sts_coupler_dip_hold_mpu=DIP_HOLD_MPU,
                               sts_coupler_dip_hold_steps=DIP_HOLD_STEPS)


def resolved(name: str, minutes: int, events: Iterable[Any] = (),
             noise_seed: Optional[int] = None) -> MultiTSOConfig:
    """The config the runner receives for variant ``name``."""
    if name not in VARIANTS:
        raise KeyError(f"unknown Case-2 variant {name!r}; "
                       f"valid: {sorted(VARIANTS)}")
    cfg = base_config(minutes, events, noise_seed)
    cfg = dataclasses.replace(cfg, **VARIANTS[name])
    if name in ("M", "Msel", "M090", "Mcpl", "Mkap"):
        # M weights the STS buses with M_STS_G_V_FACTOR times the STS-OFOs'
        # weight (the paramset's dso_g_v), not with the dataclass default 2e4,
        # which was ~9x the selected value.  Its continuous TS block and joint
        # loop gain are capped at the selected design's lambda_max_B, the
        # cascade's own ceiling (M090: at M_LAMBDA_FALLBACK), its STS block at
        # the STS layer's design ceiling (runner, central_kappa_scope="blocks").
        cfg = dataclasses.replace(
            cfg, central_dso_g_v=M_STS_G_V_FACTOR * float(cfg.dso_g_v),
            central_lambda_target=(M_LAMBDA_FALLBACK if name == "M090"
                                   else selected_lambda_max()),
            central_lambda_target_sts=selected_lambda_max_sts(),
            central_ts_discrete_cooldown=ts_equivalent_cooldown(cfg))
    return cfg


def ts_equivalent_cooldown(cfg: MultiTSOConfig) -> int:
    """Lock of a transmission tap or bank in M, in central steps, equal in
    time to the cascade's.

    A device that switches at controller iteration k is locked until
    iteration ``k + 1 + c`` (``BaseOFOController``), with c the TS layer's
    lock ``tso_int_cooldown`` (``int_cooldown`` if unset).  The TS-OFO
    iterates every ``tso_period_s``, so in the cascade it can move again
    ``(1 + c) * tso_period_s`` after the switch (15 min since 2026-10-30, 18
    before).  M iterates every ``dt_s``; with its lock ``k + 1 + n`` the same
    time needs ``n = (1 + c) * tso_period_s / dt_s - 1`` (44).  The banks'
    own holding time (``shunt_t_dwell_s``) applies in both on top.
    """
    ratio = float(cfg.tso_period_s) / float(cfg.dt_s)
    if abs(ratio - round(ratio)) > 1e-9:
        raise ValueError("tso_period_s must be a multiple of dt_s")
    c = cfg.int_cooldown if cfg.tso_int_cooldown is None else cfg.tso_int_cooldown
    return int((1 + int(c)) * round(ratio) - 1)


#: M's fallback ceiling over the continuous actuators (variant M090).  In REF E (run 0019)
#: M at the selected design's lambda_max_B (1.405) ran a period-2 cycle of its TS-IBG and
#: AVR set-points between the opening of 9-39 and the load step: with the plant's
#: post-disturbance sensitivities its mismatch loop gain is 3.12 at that cap (shared notes
#: cen_mismatch.py); at 0.90 the cycle is gone (run 0024).  M was capped at 0.90 from
#: 09:44 to 12:15 on 2026-11-06 (runs 0024, 0025/M); on E2 the two caps differ by
#: <= 0.4 mpu per stage, and the selected lambda is the better argument (author).
M_LAMBDA_FALLBACK = 0.90

#: Factor on M's STS voltage weight (``central_dso_g_v = factor * dso_g_v``),
#: the one tuned weight of M (author 2026-11-10: "manually tune ... a little to
#: have less weight on the STS voltages"): the largest of {1, 0.5, 0.25} at
#: which M's e_v in R2 lies below that of every other variant, fixed before the
#: screen; held fixed in every other scenario.  R2 screen at the final rule
#: (daily log 2026-11-10g_cen_rule_screen.md): e_v 11.23 / 10.26 / 9.37 mpu at
#: 1 / 0.5 / 0.25, O3 9.84 on the same code, so 0.25.
M_STS_G_V_FACTOR = 0.25


#: ``lambda_max_B`` of the selected weights at the 1.00 pu terminal start of the
#: rerun base: the v5 lambda bank (192 points) re-evaluated with the weights
#: unchanged (gate 2026-11-10 15:41, daily log 2026-11-10f "Gate result",
#: F:\qOFO_screens\2026-11-10_lambda_gate_new_start\lambda_gate.json).  The
#: paramset's ``provenance.lambda_max_B`` (1.5301) is the selection-time value at
#: the former 1.03 pu start and stays as that record; the file is not edited, so
#: every rerun of the campaign records the same paramset (author 2026-11-10: "we
#: should have a uniform 1.452 now").
LAMBDA_MAX_B_GATED = {"ch9_selected_nr_2026_11_v5": 1.4523628862957012}


def selected_lambda_max() -> float:
    """``lambda_max_B`` of the selected design on the code of record: the gated
    value of :data:`LAMBDA_MAX_B_GATED`.

    M's loop-gain ceiling (the cascade's own); :data:`M_LAMBDA_FALLBACK` for M090.
    """
    if PARAMSET not in LAMBDA_MAX_B_GATED:
        raise KeyError(f"paramset {PARAMSET!r} has no lambda_max_B at the 1.00 pu "
                       f"start; re-run the lambda gate (daily log 2026-11-10f)")
    prov = load_paramset(PARAMSET).get("provenance") or {}
    if prov.get("lambda_max_B") is None:
        raise KeyError(f"paramset {PARAMSET!r} records no lambda_max_B; "
                       f"M has no loop gain to match")
    return float(LAMBDA_MAX_B_GATED[PARAMSET])


def selected_lambda_max_sts() -> float:
    """``design_lambda_max_B_sts`` of the selected design (paramset provenance):
    the STS layer's ceiling, the target of M's STS block."""
    prov = load_paramset(PARAMSET).get("provenance") or {}
    lam = prov.get("design_lambda_max_B_sts")
    if lam is None:
        raise KeyError(f"paramset {PARAMSET!r} records no design_lambda_max_B_sts; "
                       f"M's STS block has no loop gain to match")
    return float(lam)


def assert_case2_controlled(minutes: int = 10,
                            events: Iterable[Any] = (),
                            noise_seed: Optional[int] = None) -> None:
    """Raise if a step changes more than the mechanism it isolates.

    Every pair is resolved on the same base, events and noise seed, so a
    difference in any field outside the step's allowed set -- including a
    stray event or seed -- aborts the run before anything is simulated.
    """
    events = list(events)
    problems: List[str] = []
    for (a, b), allowed in STEP_ALLOWED.items():
        ca = resolved(a, minutes, events, noise_seed)
        cb = resolved(b, minutes, events, noise_seed)
        for f in dataclasses.fields(MultiTSOConfig):
            k = f.name
            if k in allowed or k in ("result_dir", "verbose"):
                continue
            va, vb = getattr(ca, k, None), getattr(cb, k, None)
            try:
                same = bool(va == vb)
            except Exception:
                same = repr(va) == repr(vb)
            if not same:
                problems.append(f"  {a}->{b}: {k}  {a}={va!r}  {b}={vb!r}")
    if problems:
        raise RuntimeError("Case 2 is NOT controlled:\n" + "\n".join(problems))
