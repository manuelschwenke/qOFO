# 2026-12-20 — Cleanup Phase 1 (deletion), D6, D7, style template

**Why:** on 2026-12-20 the author answered D2–D8, finished the style template `optimisation/miqp_solver.py`, and
approved autonomous work overnight ("continue the plan now autonomously through the night"). Phase 1 of the
proposal deletes what no thesis result uses; D6 and D7 are small author decisions that need no further input.

**Where (the Z: checkout is not changed, because thesis-side scripts import from it):**

| Branch | Worktree | Commits |
|---|---|---|
| `cleanup/thesis-repro` | Z: checkout | `2057f9c` style template; `31f7e23` CLAUDE.md; `2008213` cleanup docs |
| `cleanup/phase1` | `F:\qOFO_cleanup` | `919f90e` batch 1 (module deletion) |
| `cleanup/phase1-b2` | `F:\qOFO_cleanup_b2` | `ade0083` D6; `cad9cc6` D7; docs (this log, STYLE.md) |

## Style template (`2057f9c`, on `cleanup/thesis-repro`)

- **The author's edit is kept.** It adds a contents list to the module docstring, says "contains" instead of
  "encapsulates", and explains why α = 1 in the dissertation.
- **The two `CLAUDE:` notes are answered.** References now cite the dissertation (Ch. 4) and the Cigré Energy
  Forum 2026 paper (C2, paper 10182; the thesis bib lists the author alone). `MIQPProblem` refers to
  `eq:ofo_miqp`, `eq:ofo_qp` and `eq:ofo_step_partition`, and states that α = 1 and g_u = 0, as in every thesis
  run, give exactly `eq:ofo_miqp`. The runner passes `alpha=1.0` and `g_u=np.zeros_like(...)` to all
  controllers. The tap rate limit and holding time reach the solver through `u_lower` and `u_upper`
  (`base_controller.py`, lines 551–574).
- **Also corrected in the template:**
  - the backend is Gurobi, with SCIP as fallback;
  - the linear term is ∇fᵀw; there is no H̃ in it, and the variable Δs is gone;
  - the `time_limit_s` default is 30 s;
  - typos;
  - the dated solver history is reduced to its reason (S1).
- **Code unchanged:** the AST without docstrings is identical.
- `docs/STYLE.md`: a draft derived from the template. Items marked "(confirm)" need the author.

## Phase 1, batch 1 (`919f90e`): 169 files, −40,009 lines

- **Deleted:**
  - 150 modules that no thesis entry script reaches (inventory §A, 34.7k lines);
  - the cascade family of §B: `experiments/runners/cascade.py`, `configs/cascade_config.py`,
    `controller/reserve_observer.py`, `network/split_tn_dn_net.py`, `visualisation/plot_cascade.py`, plus their
    re-exports in three `__init__.py` files;
  - 10 test files of deleted code (amendment3, timescale separation, step metrics, observer ×2 and its
    `__init__`, pf_adapter, ref remote driver, rms co-simulation, k3_swp).
- **Moved, not deleted:** three tests of kept code (`sts_variants`, `sts_boundary`) went from
  `test_k3_swp.py` to `test_sts_variants.py`.
- **Kept although unreachable:**
  - SBX-V demos (author 2026-12-18), and the SBX-H demos `014`, `017`, `comparison_none_vs_sbxh.py` (D2: SBX-H
    kept);
  - `experiments/CIGRE_2026/005_CIGRE_MULTI.py`, until the author decides;
  - scripts named in figure-data folders the thesis still references:
    - `_launch_pinned.py`, the launcher in the K3 commands of Ch 11;
    - `_oel_rerun/oel_audit.py`, the record audit of `2026-11-29_k3_tert_oel`;
    - `ch_9_1_actuator_location_sweep.py`, `pf/replay.py`, `pf/plant.py`, `tuning/coupled_spectral_radius.py`,
      named in `Ch8/data/2026-09-10_batch_update`, which Chapter 8 cites as its "data synchronisation
      2026-09-10";
    - what those import: `pf/live_view.py`, `plot_pages.py`, `profile_playback.py`, `result_export.py`;
  - `__init__.py` files of packages that keep modules.
- **§B checked by name, kept:** `experiments/helpers/{contingency,plant_io,utils}.py`, which `core/plant.py`,
  the runner and `records.py` use through the package; and `network/build_tuda_net.py`, the fixture of
  `test_jacobian.py` and `test_network.py`. `network/ieee39/scenarios/scarcity.py` defines the `*_no939`
  scenarios and belongs to Phase 2.
- **Checks before the commit:**
  - Pickles of record: 308 sampled pickles, from the golden runs, the MC and K3 records, the R2 view and the Z:
    results of Ch 7–11. They name 16 qOFO modules, all kept.
  - Thesis-side scripts: all 82 qOFO import names in `graphics/**/*.py` still import. Two fail on `main` as
    well: `experiments.ch_9_parameter_selection._ch9_selected_design` (the old folder name) and
    `tuning.objectives_v2` (deleted in `45f4e14`).
  - Names in figure-data READMEs: the 162 candidate names were searched in the thesis text files; every hit
    is handled above.
  - All files compile; pytest collects 1,186 tests.

## D6 (`ade0083`) and D7 (`cad9cc6`)

- **D6:** `tso_pcc_rebase` accepts `'off'` and `'droop'`.
  - Removed: the `'always'`/`'after_hold'` branch of the runner, `rebase_pcc_inputs`, the `hold_rebase` preset
    of `run_multi_system_ofo.py` and three tests.
  - The removed values are rejected, which is tested. `test_sts_support_hold.py`: 19 passed.
- **D7:** 41 files moved unchanged to `docs/_archive/` (handovers, prompts, LaTeX artefacts, `status/`), with
  an index README. Docs that code links to stay in place.

## §C2 (never-used features): not deleted, the analysis was wrong

- **What went wrong:** §C was computed from the top-level `config.json` of each run, which holds only the base
  configuration. The variant overrides are stored in `<run>/<variant>/config_repr.txt`.
- **Fields listed as never on that the thesis variants set:**
  - `svr_sts_access`, set for S2 (SVR+);
  - `central_coupler_dip_hold`, `central_lambda_target`, `central_period_s` and others, set for M (CEN);
  - the SVR gains `svr_k_p_rvr`/`svr_k_p_rpr`, `mt_setpoint_relay` and `svr_pilot_buses`, set in Case 1;
  - `dso_load_q_profile_base_mvar` and `dso_line_std_type`, set in Ch 7 and K3;
  - `dso_g_q_per_area`, set in a param set.
- **Interactive use:** `run_multi_system_ofo.py` switches on the live plots, `run_stability_analysis` and
  `warmup_s`.
- **Recomputed (00:00):** 1,307 per-variant `config_repr.txt` files since 2026-11-01
  (`docs/architecture/2026-12-18_cleanup/analysis/config_usage_variants.py`).
  - 8 of the 90 fields are switched on by thesis variants: the CEN dip hold, the λ targets and the discrete
    cool-down; the SVR STS access, pilot buses, RPR priority and the set-point relay.
  - 82 fields appear in no variant. Several of them are still set by scripts that write no `config_repr`
    (Ch 7, K3, the Experiment C protocol) or are used interactively.
- The decision table by group (A–H) with recommendations is §2.3a of the proposal.

## Gate

- Baseline: golden canons re-recorded on `8636ad9` (`golden_g3a`), because `area_metrics` now also returns the
  15 IBG keys.
- Results: (filled in below when the runs end).

## Open for the author

1. Confirm `docs/STYLE.md`: author line, block headers, Greek letters vs code names, quotes.
2. Keep or delete:
   - `experiments/CIGRE_2026/`;
   - the Ch 8 scripts of 2026-09 listed above;
   - the SBX-H demos.
3. §C2, per feature group, from the corrected list.
4. When the Z: checkout moves to the cleaned branch.
