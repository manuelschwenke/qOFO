# 2026-11-20 – STS supply hold, parent re-base and interface droop (test only)

Branch `res/sts-support-hold-2026-11-20`, branched from 3adc51b (`res/coupler-dip-hold-2026-11-12`, the code of the
Ch 10 R2 runs of record for SVR+/OFO+, run 0005_2026-11-12_123242_run_ref_v5rb_E2_dip27). Local worktree:
`C:/Users/Manuel Schwenke/qOFO_runs/qOFO_support_hold`. Nothing committed yet; every option is off by default.

## Why

- Ch 10 R2 (E2), OFO+: after the 600 Mvar load step at 91:40 the area-2 STS droops supply +271 Mvar before any
  controller acts. The STS-OFOs track the set-point dispatched at 90:00 and withdraw it to +84 Mvar within 60 s
  (Δe^post_2 = 30.2 mpu, W = 175 Mvar·min). The parent's next set-point (93:00) asks for +212 Mvar in total, less than
  the droops gave on their own; the supply regains the droop-only level only at about 96:20.
- Two causes: (a) the STS tracks a set-point the parent chose before the event; (b) the TS-OFO steps its interface
  input from its own last command (`k_t_avt = 0` in the multi-TSO runner), not from the realised flow.
- Author decision 2026-11-20: build (a) a supply hold after a sudden dip and (b) a hand-over (re-base) default-off and
  test them on R2; also examine the interface droop (remedy 3 of ch:case3:discussion).

## What changed

- **`controller/base_controller.py`**
  - New hook `_extra_output_rows(measurement, H, y)`: `None` by default (problem unchanged). A subclass may return
    `(h, y, y_lower, y_upper, g_z)` rows that `step()` appends to H, y, the limits and the slack weights of this
    step's MIQP only. `y_predicted` and `z_slack` keep the controller's own layout; the extra slacks go to
    `self._last_extra_slack`.
  - With hard own rows (all g_z = 0), the extra rows are passed with g_z = 0 too, because the solver makes every row
    soft as soon as one weight is positive.
- **`controller/dso_controller.py`**: `set_supply_hold(active, g_z)`, `supply_hold_active`; override of
  `_extra_output_rows`: one row = sum of the interface-Q rows of H, value and upper limit = measured summed flow, no
  lower limit. So the step may not raise the summed interface flow (load convention: no withdrawal of supply). The
  tracking term is unchanged.
- **`configs/config.py`** (MultiTSOConfig, validated in `validate_integrator_mode`):
  - `sts_support_hold_mpu` (0 = off): same rate trigger as the coupler dip hold (mean measured TS-side coupler-bus
    voltage of one STS against the previous STS step, dips only), own state.
  - `sts_support_hold_g_z` (1e4 per Mvar²): slack weight of the hold row. Equilibrium slack z = g_q |e| / g_z, so at
    g_q = 0.4 and |e| = 300 Mvar about 0.012 Mvar per step.
  - `tso_pcc_rebase` ∈ {off, after_hold, always}: before the TS MIQP, the PCC entries of u(k) are set to the realised
    value Q_meas − q_itf_sh_offset (bank feedforward off, like the CAIR band anchor).
  - `sts_iface_droop_mvar_per_pu` (0 = off): interface droop D per STS; the STS-OFO tracks
    Q_set,j + (D/n_c)(V_TS,j − anchor_j), anchor at the first STS step after the parent's dispatch.
- **`experiments/runners/_multi_tso_helpers.py`**: `rebase_pcc_inputs(ctrl, meas, trafos, offsets)`.
- **`experiments/runners/multi_tso_dso.py`**:
  - Re-base before `coordinator.step` (OFO parent only; the RVR of S2 has no per-STS state).
  - Expiry of every running supply hold at each parent dispatch (`run_tso`), before the STS loop.
  - In the STS loop, after the dip hold: trigger (not in a dispatch step: that set-point already saw the event),
    the two dip-hold safeguards (STS band, 5 % upward DER headroom), `set_supply_hold`; then the interface droop
    (base = the set-point just received, anchor one STS step later).
- **`experiments/helpers/records.py`**: `dso_support_hold`, `dso_support_hold_active`, `dso_support_hold_end`,
  `dso_support_hold_slack_mvar`, `dso_q_set_eff_mvar`, `tso_pcc_rebase_mvar` (all default empty).
- **`tests/test_sts_support_hold.py`**: config defaults/validation, the hold row, the blocked withdrawal (stiff row
  and the slack formula at g_z = 1e4), unchanged step when inactive, re-base with offsets/order/missing couplers.
  114 passed, 1 skipped together with the hold and controller suites.

## Natural interface response (R2, OFO+, pre-control at 91:40)

| STS | Δ supply [Mvar] | measured coupler-bus dip [mpu] | ratio [Mvar/pu] |
|---|---|---|---|
| 1 | 67.5 | 41.9 | 1612 |
| 2 | 81.7 | 51.7 | 1580 |
| 3 | 121.7 | 38.9 | 3129 |

So D = 2000 Mvar/pu per STS is close to the droops' own response; D = 6000 is three times stiffer.

## Runs

Smoke runs (8 min, all ok): `0001_..._smoke_hold` (O3, S2; trigger 0.3 mpu so it fires on normal steps, rebase
after_hold) and `0002_..._smoke_droop` (O3, D = 2000, rebase always).

R2 matrix (360 min, scenario E2): see results below.

Additional option added during the tests: `tso_pcc_rebase='droop'` (helper `shift_pcc_inputs`): with the interface
droop, the droop share in force, (D/n_c)(V_TS,j − anchor_j), is ADDED to the parent's last command instead of
replacing the command by the measured flow. Reason: `'always'` erodes the STS-3 request (see below).

## Results (R2, E2, 360 min; script and full output: `2026-11-20_support_hold_compare.py/.out`)

Runs (all in `results/ch_11_case2_multisystem/ref/`, uncommitted tree, `code_state.diff` in each):
0003 shbase (O3, all off), 0004 sh20 (O3, S2), 0005 sh20_rbhold, 0006 rball, 0007 drp2000_rball, 0008 drp6000_rball,
0009 drp2000 (no rebase), 0010 drp2000_rbdroop. References: 0005_2026-11-12 (O3, S2), CEN 0004_2026-11-10 on Z:.

Identity: O3 with every option off is bit-identical to the run of record (max |Δe_2| = 0, max |Δ supply| = 0).

| O3 unless noted | Δe^post_2 | peak e_2 | RMS e_2 91.7–152.3 | ē_v run | ē_v,2 | cpl ops / rev | STS V_min |
|---|---|---|---|---|---|---|---|
| record 0005 | 30.2 | 73.5 | 22.3 | 9.75 | 14.5 | 39 / 5 | 0.925 |
| hold | 0.3 | 48.8 (95:40) | 22.0 | 9.71 | 14.4 | 44 / 11 | 0.949 |
| hold + rebase(after_hold) | 0.3 | 43.5 | 15.8 | 8.81 | 12.8 | 32 / 2 | 0.964 |
| rebase(always) | 30.5 | 74.8 | 21.1 | 9.99 | 14.8 | 27 / 6 | 0.933 |
| droop 2000, no rebase | 1.6 | 45.0 | 22.6 | 9.76 | 14.5 | 45 / 11 | 0.958 |
| droop 2000 + rebase(always) | 1.7 | 45.7 | 18.1 | 9.49 | 13.9 | 24 / 2 | 0.973 |
| droop 6000 + rebase(always) | −7.2 | 37.3 | 15.6 | 9.27 | 13.6 | 44 / 12 | 0.973 |
| droop 2000 + rebase(droop) | 1.7 | 44.4 | 17.9 | 9.08 | 13.2 | 31 / 0 | 0.965 |
| S2 record / S2 hold | 29.3 / 2.8 | 78.0 / 62.0 | 23.1 / 23.6 | 13.18 / 13.29 | 16.8 / 16.9 | 82/24 / 84/26 | 0.934 / 0.955 |
| CEN record | – | 30.1 | 15.3 | 9.37 | 13.5 | 0 / 0 | 0.988 |

Errors in mpu. Area-2 stage RMS after the G3 return (152.3–241 / 241–360): record 12.9 / 15.4, hold+rebase 12.7 / 15.1,
rebase(always) 13.3 / 16.7, droop 2000 + rebase(droop) 12.5 / 15.2.

Findings:
- The hold without a hand-over only moves the withdrawal past the next dispatch: the parent's 93:00 set-point
  (−233 Mvar for STS 1–3) lies below the held −347, the STS withdraws after 93:00, the peak moves to 95:40, and the
  scarcity RMS barely changes. Same for the droop without rebase and for S2 (the RVR has no per-STS state).
- Hold + rebase(after_hold): the 93:00 set-point builds on the held supply (−501 instead of −288 Mvar); scarcity RMS
  15.8 mpu (CEN 15.3), run ē_v 8.81 mpu (below CEN 9.37). Later the STS supply exceeds CEN's (−549 vs −493 Mvar at
  120:00; Ū_Q^STS 0.62).
- rebase(always) erodes the STS-3 request: STS 3 cannot realise the per-transformer split, the parent adopts the
  realised flow each dispatch; STS-3 tracking error 18 → 1.4 Mvar but supply 229 → 182 Mvar after 241 min, area-2
  error up. Not neutral in normal operation on this benchmark.
- Interface droop: removes the withdrawal (Δe^post 1.7 mpu at D = 2000). Between dispatches the STS's own voltage
  rise, while it moves towards a new set-point, lowers its own target (supply plateau about −422 instead of −486 Mvar
  after 93:00), so it trails hold+rebase at the event. With the droop-share hand-over: run ē_v 9.08 mpu, zero coupler
  reversals, slightly better than the record in normal operation after 152 min, no STS-3 erosion.
- D = 6000 (rebase always): closest to CEN at the event (scarcity RMS 15.6), but more interaction in normal
  operation (stage 30.7–91.7: 5.9 vs 5.2 mpu, banks 10 vs 8, coupler reversals 12, Δe^post at the G3 trip 2.3 mpu).
- Δe^post at the other events stays ≤ 2.3 mpu in every variant (record ≤ 0.2).

Open: D = 6000 with the droop-share hand-over; D proportional to each STS's capability and a dead band (author to
decide); the parent's model does not contain D; one scenario only (no MC); SVR+ could get the droop-share hand-over
through its participation law (not built).

## Follow-ups (author 2026-11-20: droop variants, interaction with the coupler dip hold, chi_OLTC = 1)

New options: `sts_iface_droop_scale` ('uniform' | 'rating': D_m = D S_m / mean S, S_m = summed IBG rating of the
STS; gives 1600/1600/3200/1600 Mvar/pu for STS 1–4 at D = 2000, against the measured natural response 1612/1580/3129
of STS 1–3) and `sts_iface_droop_deadband_pu`. Runs 0012–0018 (`*_rbdroop`, `*_nodip`, `*_chi1`); compact table:
`2026-11-20_support_hold_followups.out`. Reference without the dip hold: Z: run 0001_2026-11-10_155856 (O3).

| O3, R2 | ē_v | Δe^post_2 | RMS e_2 scarcity | cpl ops / rev | area-2 ops / rev 91.7–135 | area-2 tap-sum min | STS V_min | f_V |
|---|---|---|---|---|---|---|---|---|
| record 0005 (dip hold) | 9.75 | 30.2 | 22.3 | 39 / 5 | 13 / 0 | −2 | 0.925 | 14.0 |
| without dip hold (0001_11-10) | 9.84 | 34.6 | 23.5 | 75 / 17 | 54 / 9 | −21 | 0.932 | 14.3 |
| record config, chi_OLTC = 1 | 9.60 | 29.7 | 22.0 | 860 / 589 | 107 / 42 | 0 | 0.936 | 15.5 |
| hold + rebase(after_hold) | 8.81 | 0.3 | 15.8 | 32 / 2 | 12 / 0 | 0 | 0.964 | 13.9 |
| same, dip hold off | 8.82 | 1.5 | 16.7 | 53 / 17 | 30 / 9 | −10 | 0.974 | 13.9 |
| droop 2000 + share | 9.08 | 1.7 | 17.9 | 31 / 0 | 10 / 0 | 0 | 0.965 | 14.3 |
| same, dip hold off | 9.13 | 2.6 | 18.5 | 50 / 15 | 28 / 9 | −9 | 0.975 | 14.4 |
| same, chi_OLTC = 1 | 8.97 | 3.4 | 17.6 | 897 / 692 | 119 / 87 | 0 | 0.975 | 19.8 |
| droop 6000 + share | 8.93 | −8.8 | 15.2 | 97 / 50 | 13 / 0 | 0 | 0.984 | 14.3 |
| droop rating + share | 9.14 | −0.3 | 17.8 | 34 / 3 | 10 / 0 | −1 | 0.966 | 13.9 |
| droop rating + db 0.01 + share | 8.92 | 4.3 | 17.5 | 32 / 2 | 8 / 0 | 0 | 0.960 | 14.3 |
| CEN record | 9.37 | – | 15.3 | 0 / 0 | – | – | 0.988 | 17.4 |

Area-2 stage RMS 30.7–91.7 min (normal operation before the load step): record 5.20, droop rating + db 5.20,
droop 2000 + share 5.33, droop 6000 + share 7.08. Δe^post at the G3 trip: record 0.17, droop + db 0.17, droop without
db 1.1–1.2, droop 6000 2.3 mpu.

Findings:
- **chi_OLTC = 1 is not usable at the present tap weights**: 860–900 coupler operations with about 600–700
  reversals in 6 h (tap hunting), although the interface error falls (RMS 6.5 → 3.0 Mvar). chi_OLTC = 0
  (voltage-only taps) stays. A tap weight retuned for chi = 1 would need the weight procedure of ch:timescales.
- **The dip hold is complementary, not replaced.** Without it, the down-and-up excursion of the area-2 couplers
  returns under both remedies (tap-sum minimum −9 / −10, 9 reversals in 91.7–135 min), smaller than without any
  remedy (−21). With both, 0–2 reversals and the best errors. No adverse interaction seen.
- **D = 6000 is too stiff**: best at the event (scarcity RMS 15.2, CEN 15.3) but 97 coupler operations / 50
  reversals and a worse normal-operation error (7.1 vs 5.2 mpu before the load step).
- **Rating scaling** changes little against uniform D = 2000 and is the principled form (proportional to the IBG
  fleet, matches the natural response).
- **Dead band 0.01 pu** makes the droop silent in normal operation (stage before the load step and the G3-trip
  Δe^post identical to the record) and gives the lowest run error of the droop variants (8.92 mpu), at a larger
  Δe^post_2 (4.3 mpu) than without dead band.
- Hold + rebase(after_hold) remains best at the event (scarcity 15.8 vs 17.5). The droop trails because the STS's own
  voltage rise lowers its target between dispatches (parent does not model D).

## run_multi_system_ofo.py: R2/R3 selection and the remedies (author request 2026-11-20)

- `experiments/ch_11_case2_multisystem/ref/scenarios.py`: the R3 entries `P2R_B03B15_L_Q4S` and `P2R_B03B15_L_Q4M`
  (300 Mvar at bus 4 at 271:00, R3 of record) committed. They existed only as an uncommitted edit in the
  `qOFO_rerun_dip` worktree.
- `experiments/run_multi_system_ofo.py`:
  - Constants `R2 = "E2"`, `R3 = "P2R_B03B15_L_Q4M"`; `SCENARIO = R2` preselected (VARIANT "O3").
  - `scenario_config` now applies the scenario's load ramps (`profile_ramps`), as `ref/run_ref.py` does; before,
    R3 would have run without its ramps.
  - `TRIAL_ON_SCENARIO = False`: the trial paramset (`trial_061d_v4_run0008`) is no longer put on top of a scenario,
    so R2/R3 run with the weights of record (`ch9_selected_nr_2026_11_v5`).
  - `REMEDY` (`none` | `hold_rebase` | `droop_2000` | `droop_rating_db`, default `droop_rating_db`) and `REMEDIES`
    (config overrides).
  - `build_config()` factored out of `main()`; prints scenario, weights and remedy.
- Check: for R2 and R3, with remedy `none` and `droop_rating_db`, `build_config()` equals the config `run_ref` builds
  for O3 field by field (except live plots, verbose, result_dir). Headless 6-min smoke of R2 + droop_rating_db: ok.
- Console output contains non-cp1252 characters (e.g. "→"); a piped run needs `PYTHONUTF8=1`, as run_ref sets it.

## MC test of the rating droop (author request 2026-11-20)

- Branch `res/mc-droop-2026-11-20` = MC code of record 455441f (`res/mc-dip27-2026-11-12`, campaign
  `mc/0004_2026-11-12_154150_run_mc_v5rb_dip27`) merged with `res/sts-support-hold-2026-11-20` (merge 9a308e2, no
  conflicts; 55 tests pass). Local worktree `C:/Users/Manuel Schwenke/qOFO_runs/qOFO_mc_droop`.
- `mc/run_mc.py`: `--config-set KEY=VALUE` (applied in `_config` to the runs of the call's `--variants`, not to the
  prescreen; passed to the workers through `PART3_MC_CONFIG_SET` / `PART3_MC_CONFIG_SET_VARIANTS`; recorded in the
  campaign parameters) and `--prescreen-from CAMPAIGN` (copies that campaign's prescreen JSONs first, so the
  episodes are exactly its episodes).
- Cost: OFO+ in the record campaign took 16.6 CPU-h on e5power (107 episodes, median 8.3 min, max 19.5 min); run
  locally with 5–6 workers (RAM-limited).

## R3 with the rating droop (2026-11-20)

Runs (laptop, branch at ae38246; mirrored with all of today's runs to
`results/ch_11_case2_multisystem/ref/_support_hold_2026-11-20/`): 0019 base (all options off), 0020 rating droop
(mean D 2000 Mvar/pu, dead band 0.01 pu, droop-share hand-over). Reference: R3 of record
`0008_2026-11-12_144210_run_ref_screen_Q4M_dip27` (local `qOFO_rerun_dip`). Script and output:
`2026-11-20_r3_droop_compare.py/.out`.

- Identity: 0019 is bit-identical to the record (max |Δe_2| = 0, max |Δ supply| = 0).
- The droop is silent before the load step at 271:00 (0 % of the records; every stage RMS up to 271 min identical to
  the record, including the ramps): the dead band absorbs the drift within a dispatch interval.
- At the 300 Mvar load step: Δe^post_2 7.4 → 3.1 mpu, W 168.5 → 75.0 Mvar·min, area-2 peak after the step
  26.7 → 22.4 mpu, area-2 RMS 271–360 min 8.6 → 7.9 mpu; supply of STS 1–3 at 274:00 −269 → −317 Mvar.
- Run: ē_v 6.84 → 6.76 mpu, ē_v,2 6.18 → 5.95; coupler ops/reversals 22/9 → 19/5; STS V_min 0.986 → 0.996 pu;
  AVR travel and banks unchanged.

## MC moved to e5wimi (author 2026-11-20)

The MC test runs on e5wimi directly from the shared checkout `Z:\Python_Projekte\qOFO` (author: same checkout on all
machines). Handover rewritten accordingly (`experiments/ch_11_case2_multisystem/mc/HANDOVER_mc_droop.md`, copy at
`Z:\Python_Projekte\HANDOVER_mc_droop_2026-11-20.md`). The Z: checkout was switched from `res/trial-v5-2026-11-09` to
`res/sts-support-hold-2026-11-20` and fast-forwarded to the MC branch head; the author's two uncommitted trial-v5
files (incl. the 27-min warm-up `evaluate_mc.py`) are in `git stash`.
