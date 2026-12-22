# Codebase cleanup for thesis reproducibility: proposal

- **Date:** 2026-12-18. **Status (2026-12-21):** Phase 0 done (merges `971c8cf`, `22d57dc`; item 3a = `8636ad9`;
  `main` and tag `pre-cleanup-2026-12-18` pushed). Decisions D1–D8 answered. Phase 1 done on branches
  `cleanup/phase1` (batch 1, module deletion) and `cleanup/phase1-b2` (D6, D7), local only. Phase 1 passed the
  gate: 14 of 14 golden jobs identical to `golden_g3a`, and no test failures beyond the 3 of the baseline. See
  `docs/daily_log/12_2026/2026-12-20_cleanup_phase1.md`. Phases 2 and 3 approved on 2026-12-22 (Section 4a).
- **Base:** qOFO `main` = daaa8af (2026-11-29), thesis `Z:\latex_diss_clone` = 02b48ddb (2026-11-29).
- **Goal:** a codebase that contains what the methods and results of the thesis need, is easy to read, and
  reproduces every result of record.
- **Files here:**
  - `inventory.md`: generated lists (unreachable modules, config fields).
  - `analysis/`: the scripts and the list of entry points, so the check can be repeated after the merges of Phase 0.
  - `style_reference/README.md`: how the style edit works. The reference is the real file
    `optimisation/miqp_solver.py` in the Z: checkout.

## 1. How the check was done

1. **Thesis → results.** I read the RESULT PROVENANCE blocks (10 blocks, in Ch 8, 9 and 11), the
   figure-data folders that the current chapters read (`graphics/Ch7`–`Ch11/data`, with their READMEs and
   `setup_*.py`), and the DATA comments in `Chapter08.tex`.
2. **Results → code.** I took every entry script named there (`analysis/entries.txt`) and built a static
   import graph of `main` plus the K3 branch (`analysis/import_graph.py`). It counts AST imports and module
   names written as strings.
3. **Configuration.** I compared 743 `config.json` files of runs since 2026-11-01 with the defaults of
   `MultiTSOConfig()` on `main` (`analysis/config_usage.py`). The set includes superseded runs, so the values
   it lists as used are a superset of the thesis runs.

**Limits:**
- The import graph misses modules loaded by a computed name.
- The config check misses fields that variant code sets after `config.json` is written.

Every deletion below is therefore gated by tests and regression runs (Section 5), not by this analysis alone.

## 2. Findings (established facts)

### 2.1 Thesis code that was not on `main` (two pieces merged in Phase 0, a third found during Phase 0)

| Result | Thesis label | Code of record | On `main` |
|---|---|---|---|
| Case 1: A180 and K1-REF | `ch:case_svr` | fd8f3ba, 5c2d8b0, a00fe71 | yes |
| Case 2: R2, R3, MC, CAIR arms, SVR gain test (plant OEL/UEL rerun) | `ch:case3` | 6d334aa | yes |
| K3-TERT (OEL rerun) | `ch:case_sts` | `main` | yes |
| Weight selection v5, deadband | `ch:timescales` | b8f30f0 (deadband run 0003 was "dirty, 1 file": `SELECTED_PARAMSET = "ch9_selected_nr_2026_11_v5"`, on `main` since) | yes |
| **Experiment A, modal analysis on the resynced PowerFactory model** | `ch:timescales:plant` | 89d472a **plus an uncommitted working tree** in `F:\qOFO_pf_resync`: 7 modified files, 4 new ones (`pf/resync_structure_20261127.py`, `pf/validity_window_20261127.py`, `pf/relax_governors_20261127.py`, `export/runner_snapshots.py`) | yes since Phase 0: `6716166`, merge `971c8cf` |
| **K3-SWP2, K3-SWP2-B, K3-ROB, K3-CAP/COST, K3-GV** | `ch:case_sts` | `res/ch11-k3-2026-11-09`, `res/ch11-k3-gv-2026-11-26`: 56 commits, 15 scripts, 9 test files | yes since Phase 0: merge `22d57dc` |
| **MC evaluation (warm-up 27 min, `--osc-observation`) and \bar{U}_Q^{IBG}** (`eq:setup:metrics:uqibg`) | `ch:case3`: the MC table and the \bar{U}_Q^{IBG} rows of the reference-window tables | `metrics_case2.py` +97 lines (`ts_ibg_*`, `vde4120_v2_q_bounds`), uncommitted in `F:\qOFO_cen_eval` (detached at 89d472a); `evaluate_mc.py` with `--warmup-min` in `stash@{0}` of Z:, then extended on 2026-11-24 and kept only as `results/ch_11_case2_multisystem/mc/_jointcair_eval/evaluate_mc_wu.py` (git-ignored) | **no** (found 2026-12-18) |

**The K3-GV merge has one conflict,** an add/add conflict in
`experiments/ch_12_case3_sts_support/opf_rect.py`.
- `main`'s version is the K3 version plus an optional `band_by_bus` argument. Its default reproduces the K3
  behaviour.
- Resolution: take `main`'s version.

**The other 17 unmerged branches** have nothing that a current figure or table uses:
- `res/trial-v5` was superseded by the ae17 completion. Exception: its last commit `9846eb5` (2026-11-19) holds
  an earlier version of the \bar{U}_Q^{IBG} functions. The `F:\qOFO_cen_eval` version supersedes it (row above).
- `res/mc-scarce` (K2-SCARCE) and `res/profile-turn-fallback` (off by default) are not in the thesis.
- The rest are the `case2/ref*` branches, the three `claude/cen-tuning-*` branches and similar.

### 2.2 Size and reachability

| | Lines |
|---|---:|
| Code on `main` (332 files, without tests and `docs/`) | 136,762 |
| Consolidated `main` after Phase 0 (`22d57dc`: plus K3 and the modal resync) | 147,676 |
| Tests (141 files on daaa8af, plus 9 from K3) | 24,501 + 783 |
| **Unreachable from every thesis entry script** (consolidated `main`; with `analysis/simbench_hv_benchmark.py` as an entry since 2026-12-18) | **43,110 (29 %)** |
| Reached only through a package `__init__` re-export: the single-system cascade runner on the TU Darmstadt network and its config, reserve observer and plots | about 4,300 |
| SBX-V (`sbx_v/`): reachable, but never switched on (no run sets `coordination_mode="sbx_v"`). **Kept, author 2026-12-18** | 3,883 |
| SBX-H (`sbx_h/`): switched on by default in every run (see 2.4) | 3,097 |

**Largest unreachable blocks** (full lists in `inventory.md` §A):
- **`analysis/`, 11.2k lines:**
  - 14 `deadband_*` scripts, superseded by `ch_9_4_deadband.py`;
  - `observer/`, `tap_engagement/`, `profile_turn_dry/`;
  - the SimBench benchmarks;
  - `result_comparison.py`.
- **`pf/`, 8.4k lines:**
  - `probes/`;
  - the RMS plant, replay and playback;
  - the gate diagnostics;
  - the WECC introspection.
- **`experiments/`, 18.8k lines:**
  - the SBX demos and `CIGRE_2026`;
  - the RMS co-simulation;
  - Case 2 `ladder/` and `step/` (the STEP campaign is no longer in the thesis);
  - superseded Ch 8 scripts;
  - the K3 check scripts.
- **Smaller blocks:**
  - `optimisation/ac_opf_reference.py`, which `opf_rect.py` replaced;
  - `core/pf_adapter.py`, `core/results_storage.py`;
  - five `tuning/` modules;
  - `_oel_rerun/`, `_weekend/`.

### 2.3 Configuration (`configs/config.py`: 257 fields, 2,861 lines)

> **Correction, 2026-12-20: the counts below are wrong for variant-specific fields.**
> - They come from the top-level `config.json` of each run, which records only the base configuration.
> - The variant overrides (`variants.py`, `run_case1.VARIANTS`) are stored per variant in
>   `<run>/<variant>/config_repr.txt`, and those files were not read.
> - Examples of fields the thesis uses but §C2 lists as never switched on: `svr_sts_access` (SVR+),
>   `central_coupler_dip_hold` and `central_lambda_target` (CEN), the SVR gains of Case 1.
> - The interactive script `run_multi_system_ofo.py` switches on further §C2 features: the live plots,
>   `run_stability_analysis`, `warmup_s`.
> - §C is being recomputed from the per-variant files (`config_usage_variants.py`). No §C2 feature was deleted.

| | Fields |
|---|---:|
| Set away from the default by at least one run (including `result_dir`, `verbose`) | 57 |
| Never set away from the default | 200 |
| ...of which switched-off features that no run switches on | 90 |

**Features no run switches on** (`inventory.md` §C2):
- adaptive weights (`adapt_g_w_*` → `controller/g_w_adapter.py`);
- the numerical H (`numerical_h` → `sensitivity/numerical_h.py`);
- the run-time stability analysis;
- live plots (`visualisation/live_*.py`);
- SBX-V;
- RMS export;
- load steps;
- Q_PCC schedules;
- `zone_*` overrides;
- per-area STS weights;
- SVR P-terms;
- several `central_*` options;
- the IBG reserve and loss terms (`tso_g_res_der`, `tso_g_loss`).

**The defaults differ from the thesis.** Every run sets these fields to the same value, which is not the
default:
- `local_sensitivities_tso`/`_dso = True`;
- `tie_boundary_equivalent = "thevenin"`;
- `use_profiles = True`;
- `install_tso_tertiary_shunts = True`;
- `sts_coupler_hold_after_bank = 1`;
- the 1.03 pu zone setpoints;
- the STS band 0.92/1.08 pu;
- DSO_3 ×2;
- `g_v`, `g_q`, `dso_g_v`.

`MultiTSOConfig()` alone is therefore not the thesis base case.

#### 2.3a §C2 recomputed per variant (2026-12-20): decision table

Source: 1,307 `config_repr.txt` files of the variants run since 2026-11-01 (Z: and the F: worktrees), plus a
code search for every place that sets a field.

- 8 of the 90 fields are switched on by thesis variants; they stay.
  - CEN: `central_coupler_dip_hold`, `central_lambda_target`, `central_lambda_target_sts`,
    `central_ts_discrete_cooldown`.
  - SVR: `svr_sts_access`, `svr_pilot_buses`, `svr_rpr_voltage_priority`, `mt_setpoint_relay`.
- 82 fields appear in no recorded variant. Grouped:

| Group | Fields | Evidence | Recommendation |
|---|---|---|---|
| A. Adaptive movement weights | `adapt_g_w_*` (6), `g_w_adapt_*` (4) | research feature, not in the thesis; `controller/g_w_adapter.py` appears in pickles of record | delete the fields and the runner/controller hooks; keep the module's classes so old pickles load |
| B. Per-zone and per-area weight overrides | `zone_g_v`, `tso_g_v_bus`, `zone_g_w_scale`, `zone_g_w_class`, `zone_g_z_voltage`, `zone_v_max_pu`, `dso_gamma_oltc_q_per_area`, `dso_g_q_per_area` (in a param set), `dso_g_v_per_area`, `dso_v_relief_factors`, `zone_tso_g_res_sg`, `zone_tso_g_res_der`, `tso_g_res_der`, `tso_g_loss`, `zone_tso_g_loss`, `tso_g_q_pcc`, `g_z_current`, `g_z_interface`, `g_z_warmup_s` | objective terms at zero. Some belong to terms the method chapter describes (reserve term `eq:ofo_reserve_term`, losses) | author: keep the terms the thesis describes, delete the per-zone override plumbing |
| C. Set-point injection and test harness | `q_pcc_setpoint_schedule_per_dso`, `q_pcc_injection_with_ofo_parent`, `q_pcc_setpoints_mvar_per_dso`, `dso_ids_to_run`, `load_step_*` (3), `hold_profiles`, `profiles_csv`, `load_tuned_params_path` | the schedule is set by the Experiment C protocol (`ch_9_1_ninner_isolated_sts.py`); `dso_ids_to_run` by `sts_boundary.py` (K3) | keep what Experiment C and K3 set; author for `load_step_*`, `hold_profiles`, `profiles_csv`, `load_tuned_params_path` |
| D. Interactive and diagnostic tools | `live_plot_*` (5, plus `live_plot_sbxv`), `run_stability_analysis`, `stability_analysis_at_s`, `warmup_s`, `debug_central_curvature`, `numerical_h` | switched on by `run_multi_system_ofo.py` or used for checks | keep |
| E. SBX-H / SBX-V | `zone_v_min_pu`, `sbx_support_intervals`, `sbx_warmup_s`, `sbxv_config`, `sbx_v_std_schedule_path`, `refresh_shared_jac_on_tso` | demos and decisions D2 / SBX-V | keep |
| F. Converter local-control overrides | `der_q_mode_overrides`, `der_qv_{vref,slope,deadband}_pu_overrides`, `der_qv_deadband_override_pu`, `disable_qv_seed`, `seed_der_anchor_to_local_v`, `der_cosphi_overrides`, `der_cosphi_sign_overrides`, `der_q_capability_override_pu` | set nowhere | delete |
| G. Single options | `svr_k_p_rvr`, `svr_k_p_rpr` (set to 0.0 by the Case 1 variants: integral-only SVR), `svr_rvr_p_every_step`, `svr_v_ref_pu`, `central_period_s`, `precondition_g_w` (CIGRE script), `dispatch_slack_gen_v_ref`, `enable_avr_saturation_mode`, `ofo_oltc_cooldown_s`, `tso_shunt_msr_coupling_pos`, `sts_coupler_dip_hold_release_v_margin_pu`, `tso_pcc_capability_on_output`, `rms_export_qv_internals`, `rms_profile_settle_s` (read by the kept `pf/plant.py`) | — | author, per field; the SVR proportional gains are an alternative the thesis may mention |
| H. Reference-period and K3 network variants | `dso_load_q_profile_base_mvar`, `dso_line_std_type` | set by `characterise_reference_period.py` (Ch 7) and `sts_variants.py` (Ch 11); those scripts write no `config_repr` | keep |

### 2.4 SBX-H

The default `coordination_mode = "sbx_h"` is active in every run. The runner builds the `SBXRunnerAdapter`,
which applies corridor-terminal voltage schedules at every TS step (`multi_tso_dso.py`, about line 4826).

**Hypothesis:** the schedules equal the common 1.03 pu references (your Case 2 decision of 2026-10-27), and
Appendix F presents the contract as a proposal that no result exercises. If so, `coordination_mode="none"`
gives identical results. This is **not yet tested**.

### 2.5 Structure and readability

- **Experiment folders carry the chapter numbers of 2026-10-23.**

  | Folder | Thesis chapter |
  |---|---|
  | `ch_08_setup` | Ch 7 `ch:setup` |
  | `ch_09_parameter_selection` | Ch 8 `ch:timescales` |
  | `ch_10_case1_svr` | Ch 9 `ch:case_svr` |
  | `ch_11_case2_multisystem` | Ch 10 `ch:case3`, and K3-TERT of Ch 11 |
  | `ch_12_case3_sts_support` | Ch 11 `ch:case_sts` |

- **Superseded versions are layered.** The weight-selection procedure of record (v5, `ch_9_17`) imports v4
  (`ch_9_14`), which imports v3 (`ch_9_11`), which imports v2 (`ch_9_8`), which imports `ch_9_6`. The
  superseded versions cannot simply be deleted.
- **Two files are very large.** One runner has 6,601 lines (`experiments/runners/multi_tso_dso.py`, plus
  1,472 in `_multi_tso_helpers.py`), and the config has 2,861 lines.
- **Style varies.**
  - 1,330 code lines carry dated decision history.
  - 186 files have an `Author:` header.
  - Docstrings use numpy sections in 64 files and Google style in none.
- **Clutter.**
  - At the root: `_oel_rerun/`, `_weekend/`, `prompt.txt`, `AGENTS.md`.
  - `HANDOVER_*.md` files sit inside `experiments/.../mc/`.
  - `docs/` has 526 tracked files, including LaTeX build artefacts.

## 3. Proposal: five phases, each closed by the gate of Section 5

### Phase 0: Consolidate (prerequisite)

1. Commit the modal-resync working tree of `F:\qOFO_pf_resync` on `res/pf-resync-2026-11-27` and merge it
   into `main`.
2. Merge `res/ch11-k3-gv-2026-11-26` into `main`. For `opf_rect.py`, take `main`'s version.
3. Leave the other 17 branches untouched.
3a. (Found during Phase 0; done 2026-12-20 as `8636ad9`, approved by the author.) Commit the MC evaluation code to `main`:
   - the `metrics_case2.py` addition from `F:\qOFO_cen_eval`;
   - `evaluate_mc_wu.py` as the new `evaluate_mc.py`. It is a superset of `main`'s version: its defaults
     (warm-up 0, no `--osc-observation`) keep the old behaviour, plus the \bar{U}_Q^{IBG} columns.
   - Checked on 2026-12-18 without committing: `main` plus these two files reproduces
     `_record_20261129_oel/evaluation_wu27_osc` byte for byte (all 11 files and the printed output), evaluated on a
     copy of the record set (`F:\qOFO_cleanup_gate\eval_check`).
   - The two \bar{U}_Q^{IBG} tests of `9846eb5` are not taken over: they test the definition used before 2026-11-23
     (|Q| plus reserve), not the VDE-AR-N 4120 v2 law of the code of record.
4. Baseline:
   - run the full pytest suite;
   - record the golden runs of Section 5;
   - create `cleanup/thesis-repro` from `main`;
   - switch the Z: checkout to it.

### Phase 1: Delete what no thesis result uses (deletion only)

Delete:
- the modules in `inventory.md` §A;
- the cascade family of §B;
- the never-used features of §C2, including the code branches they gate;
- the 6 test files that test only deleted code;
- the root clutter.

**Exception, author 2026-12-18: SBX-V stays.** This covers:
- `sbx_v/` and the `coordination_mode="sbx_v"` path in the runner;
- the config fields `sbxv_config` and `live_plot_sbxv`;
- `visualisation/plot_sbxv.py`;
- the demos `018_SBXV_E1.py`, `019_SBXV_E2.py`, `demonstrate_sbxv.py`;
- the SBX-V tests.

SBX-V imports exactly one function from SBX-H, `sbx_h.fail.rep1`.

### Phase 2: Make the thesis configuration the default

- Set the defaults to the values every run uses, and delete the alternatives no run uses.
- **SBX-H:** run the golden set with `coordination_mode="none"`. If the results are identical, delete `sbx_h/`
  and its hooks. If not, keep a minimal corridor-reference function.
- Merge the weight-selection version chain into one module for the procedure of record.

**Estimate for Phases 1 and 2:** about 50–60k of 147k lines removed. This is a hypothesis; the gate decides
each item.

### Phase 3: Restructure (decisions D3–D5)

```
core/            measurement, noise, plant, profiles, messages, actuator bounds
network/         IEEE 39 and STS builders, zones, scenarios (rural_700_north_res, wind_replace)
sensitivity/     Jacobian, network reduction, index helper, updater
optimisation/    MIQP solver; the AC-OPF used by CAIR (opf_ci) and K3
controller/      TS (OFO), STS (OFO), central (CEN), SVR, local rules, CAIR, shunt banks, limits
simulation/      the runner, split: build, initialise, time loop, coordination, recording
configs/         MultiTSOConfig with thesis defaults; only the paramsets of record
powerfactory/    dynamic model, parity check and modal-analysis chain (today pf/)
experiments/     one folder per thesis label: setup/, timescales/, case_svr/, case3/, case_sts/; thesis_runs.py
analysis/        what remains (modal observability, annual PQ characterisation)
tests/
```

**Documentation:**
- **Each package** gets a `README.md` of at most one page: purpose, then a table of file, purpose and thesis
  label, then entry points.
- **The root `README.md`** gets: installation, then a reproduction table (thesis label, command, run of record,
  file with the expected numbers).

**Pickles constrain every move.**
- Run outputs of record pickle their classes by module path, for example:
  - `configs.config.MultiTSOConfig` in `config.pkl`;
  - the record classes in `experiments.helpers.records`;
  - `analysis.stability_analysis.MultiZoneStabilityResult`.
- The thesis-side scripts in `graphics/*/data` import qOFO modules and unpickle these outputs.

So a module moves only together with an entry in one compatibility table (old path → new path) that every
loader uses.

### Phase 4: Style (after your review of the reference file)

1. You check and edit `optimisation/miqp_solver.py` in the Z: checkout (the original is blob `0ebdae30`).
2. I write `docs/STYLE.md` from your differences, and you confirm it.
3. I apply it package by package, one commit each. The changes cover form only: comments, docstrings, layout
   and names, with no logic changes. The gate runs after each package.

Style comes last, so it is applied only to code that survives Phases 1–3.

## 4. Decisions needed

| # | Decision | Recommendation | Author's answer |
|---|---|---|---|
| D1 | Phase 0: commit the resync working tree, merge K3-GV | yes | yes (2026-12-18) |
| D2 | Delete SBX-H if the gate shows identical results (`rep1` then moves into `sbx_v`, which the author keeps) | yes (Appendix F keeps the contract as text) | **keep SBX-H, minimal as it is**: preparation for a more sophisticated horizontal coordination (2026-12-20) |
| D3 | Name experiment folders by thesis label instead of by number | yes; result folders of record keep their names, mapping in the README | by thesis label (2026-12-20) |
| D4 | Split the 6,601-line runner into `simulation/` | yes, as the last step of Phase 3: the largest readability gain and the highest risk | split (2026-12-20) |
| D5 | Keep flat top-level packages, or wrap them in one `qofo/` package | keep flat (a wrapper changes every pickled path) | keep flat (2026-12-20) |
| D6 | Delete mode values used only in exploratory runs (`tso_pcc_rebase` `"always"`/`"after_hold"`, 4 and 3 runs) | delete; keep every `dso_cair_mode` of the CAIR validation (interval, C+I, joint box, zonotope, OPF) | delete (2026-12-20) |
| D7 | `docs/`: keep `daily_log/`; move old handovers, prompts and LaTeX artefacts to `docs/_archive/` | yes | move to `docs/_archive/` (2026-12-20) |
| D8 | A formatter (ruff format with your line length) as well as the style guide | your call after the style edit | style guide only, no formatter (2026-12-20) |
| S1 | Dated history comments (about 1,330 lines) | keep only the current reason in code; history to `docs/daily_log` | keep only the why; dated notes stay only where a past result depends on them (2026-12-20) |

The author approved autonomous work overnight on 2026-12-20 ("continue the plan now autonomously through the
night"). The Z: checkout is not changed by Phases 1–3 until the author has reviewed the branch: thesis-side
scripts import from it.

### 4a. Decisions of 2026-12-22

| Topic | Author's answer |
|---|---|
| Style guide | author line as in the template; underlined block headers; code names in inline comments and Greek letters in docstring formulas; single quotes for keys, double quotes for messages |
| Style phase | restyle `optimisation/` first as a sample; the other packages after the author's check |
| Scripts to delete | `ch_9_1_actuator_location_sweep.py` with its test, `tuning/coupled_spectral_radius.py`; the SBX-H demos `014`, `017` and `comparison_none_vs_sbxh.py` |
| Scripts to keep | `pf/replay.py`, `pf/plant.py` and their 4 helper modules; `experiments/CIGRE_2026/005_CIGRE_MULTI.py` |
| §C2 groups A and F | delete both; the classes of `controller/g_w_adapter.py` stay importable for old pickles |
| §C2 group B | delete 17 of 19; keep `dso_g_q_per_area` (two parameter sets) and `zone_v_max_pu` (counterpart of `zone_v_min_pu`) |
| §C2 groups C and G | delete `load_step_*` (3), `hold_profiles`, `load_tuned_params_path`, `svr_v_ref_pu`, `dispatch_slack_gen_v_ref`, `enable_avr_saturation_mode`, `ofo_oltc_cooldown_s`, `tso_pcc_capability_on_output`, `sts_coupler_dip_hold_release_v_margin_pu`; keep the rest |
| Phases | 2 and 3 approved; Phase 3 starts only if Phase 2 passes the gate |
| Z: checkout | switches once, after Phase 3 and the author's review, with a list of the changed import paths |
| Push | `cleanup/thesis-repro`, `cleanup/phase1`, `cleanup/phase1-b2` |

Facts behind the §C2 answers, checked on 2026-12-22 in the live chapters of `Z:\latex_diss_clone`:
- The reserve term `eq:ofo_reserve_term` covers the SGs only. Its weight `tso_g_res_sg` is set by the sweep of
  `ch:case_sts:tertiary` and stays. No script sets the per-zone and IBG variants.
- Network losses appear only in the outlook.

**Open point:** Chapter 5 takes the corridor factors ξ_c (`THEVENIN_K_PER_CORRIDOR`) from the scripts `007b`, `007f`
and `007h` of `experiments/CIGRE_2026/`. They were removed from the repository on 2026-10-22 (`2609c8e`) and exist
only in git history (added in `5266850`).

## 5. Regression gate (end of every phase)

- **pytest:** the full suite.
- **Golden runs,** recorded on consolidated `main` before Phase 1, on e5wimi, with fixed Gurobi threads:
  - R2 (scenario E2), first 60 min: LOC, SVR, SVR+, OFO, OFO+, CEN;
  - Case 1 A180, first 60 min: SVR⁻, OFO-SVR, OFO-c;
  - one MC episode;
  - one CAIR arm per mode;
  - one K3-SWP2 Layer B cell.

  **Criterion:** identical records (maximum absolute difference 0; ≤ 1e-9 only where a solver tolerance
  explains it).
- **Thesis-side scripts:** every qOFO module they import still imports, and a run output of record still
  unpickles.

## 6. Risks and open points

- **Gurobi determinism.** Identical results are expected for the same input, version and thread count on the
  same host, not across hosts. The gate therefore runs on one host.
- **What "reproduce" means after the cleanup.**
  - Either check out the commit of record, which is always possible.
  - Or run the clean code. Its equivalence is shown on the golden windows, not by full reruns; the MC
    campaigns would take days on e5power.
- **The powerfactory/ and K3 parts need PowerFactory 2026 SP4, Ipopt and Gurobi.** They can be gated only on
  e5wimi.
- **Ch 8 Experiment C: its code is on `main`** (checked 2026-12-18).
  - The data are in `qOFO_2027/results/THESIS_ch8_D_settling_20260929`. Its README gives the code as
    `781a819` plus an uncommitted patch and two new files, and `code_sha256.txt` hashes them.
  - All three hashed files are byte-identical to their versions in `c23e67b` (2026-10-21), an ancestor of `main`.
  - Not on `main`: the 14 commits on `weights-reset-2026-09-10` (the `qOFO_2027` clone, 2026-10-21/22). They are
    docs only, with no `.py` file: shunt-method rewrite, fold-acceptance evidence, a manifest of the untracked
    results tree. 10 of their files also changed on `main`, so merging them needs conflict resolution
    (related to D7).
- **`analysis/simbench_hv_benchmark.py` is a thesis entry script** (checked 2026-12-18). Appendix B
  (`ch:app_benchmarks:dso`) names it in a `% SOURCES` comment as the source of `tab:app:dso:simbench`. It is now in
  `entries.txt`. `simbench_hv_generation_benchmark.py` is cited nowhere.
- **Method gap.** The entry scripts came from the provenance blocks and the figure-data folders. `% SOURCES`
  comments in chapters and appendices can name further scripts. All 90 `.py` names in `Chapters/*.tex` and
  `Appendices/*.tex` were checked against the inventory: `simbench_hv_benchmark.py` was the only one listed as
  unreachable. The others are thesis-side scripts, live in results folders, or are reachable.
