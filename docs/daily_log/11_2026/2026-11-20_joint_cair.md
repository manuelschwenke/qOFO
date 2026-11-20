# 2026-11-20: joint CAIR (jointly realisable capability box), experiment on R2

Branch `res/joint-cair-2026-11-20` from 3adc51b (= f851457, the R2 code of record, plus a daily log). Worktree
`C:\Users\Manuel Schwenke\qOFO_runs\qOFO_joint_cair`. **Not committed** (author decides after the results). The run
folder holds `code_state.diff`; the new files are intent-to-add, so they are in the diff.

## Reason

The thesis CAIR (per coupling transformer) treats the interfaces of one STS as independent. Every IBG feeds all
three transformers, so a setpoint vector inside every interval can be unreachable. In R2 (Ch 10, OFO+), STS 3 fell
short by 12–17 Mvar from about 120 min.

The AC check of the same day (`qOFO_runs/r2_capture_20261120`) showed three things:
- STS 3's vector was undeliverable at every dispatch from 120 min on;
- the binding limits were IBG bounds only;
- the requested total was always deliverable.

The author asked for a closed-loop test with a jointly realisable declaration.

## What changed

- **`controller/joint_cair.py` (new), `joint_capability_box(S, dn, up)`:** the largest box around the present flows
  whose 2^n corners are each realisable by a DER change within the headroom box. "Largest" means maximum volume,
  i.e. the maximum sum of log half-widths, with an offset of 0.1 Mvar.
  - Solved with cvxpy/Clarabel.
  - Units without headroom are dropped, and the problem is scaled to 100 Mvar.
  - Same information as the interval form: open-loop S, DER bounds, present DER Q. No voltage rows.
  - The set S·box is convex, so the whole box is realisable to first order.
  - `interval_box` gives the old form, for comparison.
- **`controller/dso_controller.py`:**
  - `DSOControllerConfig.cair_mode` takes `"interval"` (default, unchanged) or `"joint_box"`.
  - In `generate_capability_message`, the interval deltas are kept as `_last_capability_interval_*`. Under
    `"joint_box"` the joint deltas replace them; a failed solve falls back to the interval form.
  - Counters `_joint_cair_fallbacks` and `_joint_cair_status_counts` record the outcome of each solve.
- **`configs/config.py`:** `MultiTSOConfig.dso_cair_mode` (default `"interval"`).
- **`experiments/runners/multi_tso_dso.py`:** passes `cair_mode=config.dso_cair_mode` to the STS controllers.
- **Records** (`experiments/helpers/records.py`, `_multi_tso_helpers.py`): `dso_trafo_q_cap_interval_min/max_mvar`
  hold the interval box also in joint mode.
- **The TS MIQP is unchanged.** It bounds Q_PCC,set by the declared deltas, as before
  (`tso_pcc_capability_on_output=False`).

## Tests

- **Unit test** (W6/W2 sensitivity of STS 2, from the K3 data):
  - the interval form reproduces the stored CAIR exactly;
  - joint box at W6: import 9.6 / 57.7 / 42.6 Mvar, export 19.8 / 57.6 / 28.9 Mvar. The AC-OPF joint box of
    the same day gave 10.7 / 58.7 / 48.9 and 18.7 / 44.3 / 29.4; the difference is the voltage band, which the
    AC-OPF includes;
  - all 8 corners are realisable (linprog);
  - 15–35 ms per solve.
- **Smoke tests** (`2026-11-20_joint_cair_smoke.py`, full 360-min horizon stopped after 10 min):
  - `interval` reproduces the R2 log of record (max |dQ coupler| 4.8e-10 Mvar);
  - `joint_box` runs without fallback. STS 3 had 1 of 31 solves at "optimal_inaccurate" after the column
    dropping; before it, 13 of 31.
- **Note:** a 10-min horizon does not reproduce R2, because the start-up setup depends on the horizon.

## Run

- **Folder:** `results/ch_11_case2_multisystem/ref/0001_2026-11-20_154945_run_ref_v5rb_E2_dip27_jointcair`.
- **Command:** `run_ref --variants O3 --scenario E2 --minutes 360 --config-set dso_cair_mode=joint_box`.
- **Runtime:** 14.1 min.

## Results (`qOFO_runs/r2_joint_cair_compare/compare.out`, `extra.out`; run of record = 0005 ..._dip27 O3)

- **TS:**
  - ē_v (RMS over areas) 9.75 → 9.81 mpu;
  - area 2 e_v 14.47 → 14.58 mpu;
  - worst and t_out unchanged;
  - Δe_post after the load step 30.18 → 30.18 mpu;
  - AVR travel and TS taps unchanged.
- **Interface tracking** (median summed error at the end of each dispatch interval, whole run):
  - STS 1: 3.8 → 1.7 Mvar;
  - STS 2: 5.5 → 2.8 Mvar;
  - STS 3: 13.1 → 2.0 Mvar (after 241 min: 17.4 → 2.2);
  - STS 4: 1.8 → 0.5 Mvar.
- **Delivered support of the STSs:** almost unchanged. Area-2 STSs −475.1 → −471.4 Mvar time mean. The TS now
  requests what the STSs can deliver; STS 3 at 360 min: T1 setpoint −47.2 instead of −71.2, delivered −46.9
  vs −45.1 Mvar.
- **STS voltages:**
  - f_V,STS slightly lower (−0.06 to −0.40 mpu);
  - STS 2 records > 1.08 pu: 5 → 1 (v_max 1.0852 → 1.0800);
  - coupler taps: STS 2 13 → 11, STS 3 10 → 8.
- **Declared joint boxes:** median 29 % of the interval width (5–95 %: 9–48 %). 6 of 4,320 STS records are equal
  to the interval box (fallback or coincidence).

## Open (author decision)

- **Adopt or outlook.** Adoption needs re-runs of R2 (SVR+ too, if the STS declares one form for both laws), R3 and
  the MC ensemble, plus Ch 5 and Ch 11 text and figure changes.
- **Not yet tested:** R3 and an MC subset (scarce episodes, where narrower boxes might limit access more).
- **Code:** commit and merge only on the author's decision.

## MC branch and handover (later the same day)

- **Branch:** `res/joint-cair-mc-2026-11-20` from 055d911 (dip27 code `455441f` + droop options off +
  `run_mc --config-set/--prescreen-from`), with the same joint-CAIR patch.
  - The patch applied cleanly.
  - New `tests/test_joint_cair.py`: 5 tests. Together with `test_sts_support_hold.py` and `test_merge_mc_variants.py`,
    31 pass.
- **MC smoke** (`--smoke --variants O3 --config-set dso_cair_mode=joint_box`): config-set reaches O3, 3 runs ok.
- **Local campaign A:** started at 16:16 and stopped by the author (the MC must not run on the laptop). Partial
  results stay local and are not used.
- **Handover for e5wimi:** `experiments/ch_11_case2_multisystem/mc/HANDOVER_mc_jointcair.md`, copy on Z:. Two
  campaigns to choose from: A = joint CAIR only, B = interface droop + joint CAIR.
- **Evaluation (wu27, paired with dip27 O3):** `results/ch_11_case2_multisystem/mc/_jointcair_eval/compare_mc.py`,
  with `evaluate_mc_wu.py` taken from `stash@{0}`. It reproduces the dip27 wu27 `episodes.csv` exactly.
