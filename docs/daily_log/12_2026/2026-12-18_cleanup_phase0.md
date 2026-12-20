# 2026-12-18 — Cleanup Phase 0: code of record consolidated on `main`, regression baseline

**Why:** Phase 0 (D1) of the cleanup proposal (`docs/architecture/2026-12-18_cleanup/README.md`), approved by the
author on 2026-12-18. Before any code is removed, all thesis code must be on one commit, and the later phases need a
baseline (tests and golden runs) to be compared against.

**What (no qOFO code changed; only commits, merges, a tag, a branch and a gate outside the repo):**
- SBX-V is kept (author's decision). The proposal lists it as an exception in Phase 1. D2 now says that `rep1` moves
  into `sbx_v` if SBX-H is deleted, because SBX-V uses only `sbx_h.fail.rep1` from SBX-H.
- Commit `6716166` on `res/pf-resync-2026-11-27` (worktree `F:\qOFO_pf_resync`) holds the uncommitted Experiment A
  modal resync tree of 2026-11-27, unchanged:
  - 7 modified files: `analysis/modal_observability.py`, `ch_9_1_modal_shunt_inputs.py`, `pf/modal_campaign.py`,
    `pf/modal_window.py`, `pf/pf_sync.py`, `pf/pin_profile_sources_to_loadflow.py`, `pf/tap_ctrl.py`;
  - new: `export/runner_snapshots.py`, `pf/relax_governors_20261127.py`, `pf/resync_structure_20261127.py`,
    `pf/validity_window_20261127.py`, `export/snapshots_2026-11-27/` (runner snapshots W1–W6, 2 reports),
    `docs/daily_log/11_2026/2026-11-27_pf_resync.md`.
- Local `main`, in the new worktree `F:\qOFO_main`:
  - merge `971c8cf`: `res/pf-resync-2026-11-27`, no conflicts;
  - merge `22d57dc`: `res/ch11-k3-gv-2026-11-26` (K3 campaigns SWP2, SWP2-B, ROB, CAP/COST, GV).
    - The add/add conflict in `experiments/ch_12_case3_sts_support/opf_rect.py` was resolved to `main`'s version:
      the K3 version plus the optional `band_by_bus` argument of `6fa9155`, identical to the blob in `daaa8af`.
  - The K3 run-of-record commits (`626dbf5`, `71ac285`, `7a29bc0`, `cfe38cf`, `1a80001`, `a344c13`, `acc3891`,
    `175d57b`, `a019855`) and `6716166` are ancestors of `22d57dc`.
- Annotated tag `pre-cleanup-2026-12-18` on `22d57dc`.
- Branch `cleanup/thesis-repro` at `22d57dc`. The Z: checkout was switched to it. It still carries two uncommitted
  changes: `.claude/claude.md` and the author's edit of the style reference `optimisation/miqp_solver.py`.
- Inventory regenerated for `22d57dc`: 43,110 of 147,676 code lines (29 %) are unreachable from every thesis entry
  script.
  - The 44,073 of the first pass dropped because `analysis/simbench_hv_benchmark.py` became an entry: Appendix B
    names it as the source of `tab:app:dso:simbench`.
  - All 90 `.py` names cited in `Chapters/*.tex` and `Appendices/*.tex` were checked against the inventory.
- Regression gate in `F:\qOFO_cleanup_gate`, outside the repo (see its `README.md`):
  - `gate.py` with `run`, `canon` and `compare`;
  - 14 golden jobs of 60 min each, with the config-sets of the runs of record, run twice;
  - the canon holds built-in types and numpy arrays only, and is compared exactly.

**Result:**
- Full pytest on `22d57dc`: 3 failed, 1230 passed, 22 skipped. It ran 1 h 34 min on CPUs 36–37. All three failures
  were there before the merges of today:
  - `tests/experiments/test_ch9_procedure_v2.py::test_engagement_bounds` and
    `::test_the_largest_rho_within_the_margins_is_chosen` failed in the same way on `daaa8af`
    (`_oel_rerun/pytest_full.out`).
  - `tests/experiments/test_k3_swp2_blocks.py::test_task_list_skips_unequal_for_coupler_variants` is a stale test.
    - `044d704` (2026-11-16) added the tap offset `s` to the tuples of `k3_swp2.task_list`, which now have 6
      elements instead of 5.
    - The test, written in `1a80001` (2026-11-13), still unpacks 5, so it raises
      `ValueError: too many values to unpack`.
    - Test and module are identical on the K3 branch tip and on `main`, so the merge did not cause it.
- Golden runs, pass 1: 13 of 14 jobs returned 0.
  - Wall times: R2 389–2156 s, CAIR 265–365 s, K3 Layer B 3626 s, C1 A180 5473 s.
  - The MC job was defined without `--n-o3 1`. When OFO+ (O3) is among the variants, `run_mc` prescreens until it has
    `max(n + buffer, n_o3)` valid seeds, and the default is `N_VALID_O3 = 300`. That means 376 draws in series,
    about 9 h.
  - The job was stopped after 59 draws (PIDs 178412, 130204). Its output was moved to `aborted/`.
  - Both job files now pass `--n-o3 1`. Pass 2 used the corrected file. The pass-1 MC job was rerun on its own on
    CPU 36.
- **Determinism, pass 1 against pass 2: all 14 golden jobs identical.** Pass 2 ran 13:13–14:45 with the same
  wall times.
  - The first comparison differed in two jobs, only in values that are not results:
    - MC: the `wall_s` column of `outcomes_per_episode.csv`;
    - K3 Layer B: the written path `settled_path`, 24 memory addresses (pandas `_id`/`_references` in the
      pickled net), `net._ppc["et"]` (pandapower's power-flow wall time) ×3, and the `wall_s` column of
      `swp2_real.csv`.
  - `gate.py` now drops wall-clock columns in CSV files and `_ppc/et`, masks addresses in reprs, and writes the
    run folder as `<run>`.
  - All 28 canons were recomputed: 14 of 14 identical (`F:\qOFO_cleanup_gate\determinism_v2.log`).
- Ch 8 Experiment C (settling, `ch_9_1_ninner_isolated_sts.py`): its code is on `main`.
  - The bundle `qOFO_2027/results/THESIS_ch8_D_settling_20260929` records `781a819` plus an uncommitted patch.
    `code_sha256.txt` hashes `ch_9_1_ninner_isolated_sts.py`, `ch_8_D1_settling_screen.py` and
    `tuning/settling_predictor.py`.
  - All three are byte-identical to their versions in `c23e67b` (2026-10-21), an ancestor of `22d57dc`. The
    hashes were compared with CRLF line endings, because `qOFO_2027` has `core.autocrlf=true`.
  - Not on `main`: the 14 docs-only commits on `weights-reset-2026-09-10` (`c23e67b..17a9227`, no `.py` file).
    10 of their files also changed on `main`.
- **Not on `main`: the code of the Ch 10 MC evaluation and of \bar{U}_Q^{IBG}** (`eq:setup:metrics:uqibg`,
  Ch 10 tables at lines 150, 525 and 636 of `Chapter10.tex`). Three places hold it, none of them on `main`:
  - `metrics_case2.py` with `vde4120_v2_q_bounds`, `ts_ibg_series`, `ts_ibg_metrics` and `ts_ibg_pooled` (+97
    lines):
    - uncommitted in `F:\qOFO_cen_eval`, detached HEAD `89d472a` (2026-11-22, an ancestor of `main`), file time
      2026-11-23 17:02;
    - `main`'s file equals `89d472a`'s, and the patch applies cleanly to `main`;
    - an earlier version (+68 lines, without `vde4120_v2_q_bounds`) is `9846eb5` (2026-11-19) on
      `res/trial-v5-2026-11-09`. That is the only commit on any ref that ever contained `def ts_ibg_metrics`.
  - `evaluate_mc.py` with `--warmup-min` (2026-11-19):
    - only in `stash@{0}` of the Z: repo ("WIP 2026-11-19 on res/trial-v5-2026-11-09 (evaluate_mc warm-up, ...)");
    - later extended by `--osc-observation` and `interface_metrics_eff` (2026-11-24);
    - the extended version exists only as
      `Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\_jointcair_eval\evaluate_mc_wu.py` (git-ignored,
      2026-11-24 22:56).
  - The record evaluation `F:\qOFO_oel_rerun\results\ch_11_case2_multisystem\mc\_record_20261129_oel\
    evaluation_wu27_osc` (the Ch 10 MC table) was produced with that script, run with `PYTHONPATH F:/qOFO_cen_eval`
    (log 2026-11-28, 06:54 and 08:07).
  - The thesis-side `graphics/Ch10/data/2026-11-29_case3_ref_oel/ts_ibg_util.py` imports
    `metrics_case2.ts_ibg_metrics`. Its header names `Z:/Python_Projekte/qOFO` as the PYTHONPATH, but no branch
    of the Z: checkout since 2026-11-20 had that function.
- **Check of item 3a (13:41–13:49, nothing committed): `main` plus the two files reproduce the Ch 10 MC
  evaluation exactly.**
  - Code: `git archive 22d57dc`, plus the `F:\qOFO_cen_eval` patch of `metrics_case2.py` (applies cleanly; the
    result equals the `cen_eval` file), plus `evaluate_mc_wu.py` as `evaluate_mc.py`.
  - Data: a copy of `_record_20261129_oel` (845 runs: JSON and `log.pkl`; prescreen; config) in
    `F:\qOFO_cleanup_gate\eval_check\record`.
  - Command: `evaluate_mc <copy> --jobs 2 --warmup-min 27 --osc-observation`, CPUs 36–37, 470 s.
  - All 11 output files are byte-identical to the record's `evaluation_wu27_osc`: `episodes.csv`, `events.csv`,
    `failures.csv`, `paired.csv`, `recruited.csv`, `summary.json` and 5 `tikz/*.dat` tables. The printed output
    equals `evaluate_mc_wu27_osc.out`, apart from line endings.
  - The 2 \bar{U}_Q^{IBG} tests of `9846eb5` fail against the code of record; the other 9 in the file pass.
    - On 2026-11-23 the author changed Q_lim to the VDE-AR-N 4120 variant-2 law at the present P and the park's
      S_n (`TS_IBG_SN_MVA`, the north layout: W_N 1500 MVA in area 1, W_3 508 MVA in area 3).
    - `9846eb5` and its tests use |Q| plus the recorded reserve.
    - So those tests cannot be taken over unchanged.
- Golden determinism, MC job: pass 1 and pass 2 differed only in the `wall_s` column of
  `outcomes_per_episode.csv` (195 s vs 313 s).
  - `gate.py` now drops the dropped names as CSV columns as well. CSV files used to enter as whole lines.
  - With the fix, the MC canons are identical: 130,253 keys.
  - The other 10 jobs finished by 13:50 were identical in both passes.
- Other uncommitted code in the `F:\qOFO_*` checkouts, outside `results/`, that the thesis does not cite:
  - `F:\qOFO_step`: 5 modified files (`svr_controller.py`, `multi_tso_dso.py`, `_multi_tso_helpers.py`, step
    scripts) and 3 new step scripts;
  - `F:\qOFO_net`: `figure_scarcity_sld.py`;
  - `F:\qOFO_iface_log`: `_pulled/*.py`, record-set assembly;
  - `F:\qOFO_oel_base`: `_oel_basecheck/gate_mc.py`;
  - `F:\qOFO_weekend`: `_smoke/*.py`.
  - The base commits of these checkouts are all ancestors of `main`.

**2026-12-20, item 3a (the author chose "Commit 3a and push"):**
- Before the commit, everything was checked unchanged since 2026-12-18: `main`, `cleanup/thesis-repro` and the tag
  at `22d57dc`; `F:\qOFO_main` clean; the two sources with their November timestamps; GitHub `main` still at
  `daaa8af`.
- Commit `8636ad9` on `main`, made in `F:\qOFO_main`: 3 files, +279/−11.
  - `metrics_case2.py`: +97 lines.
  - `evaluate_mc.py`: replaced by `evaluate_mc_wu.py`.
  - `docs/daily_log/11_2026/2026-11-19_evaluate_mc_warmup.md`: added.
  - Every staged blob equals the file verified in `F:\qOFO_cleanup_gate\eval_check`, apart from line endings.
    The blobs are LF, as the repo; the check copy of `metrics_case2.py` had CRLF from `git apply` with
    `autocrlf=true`.
- Tag `pre-cleanup-2026-12-18` moved from `22d57dc` to `8636ad9`. It was local only and never pushed.
- `cleanup/thesis-repro` fast-forwarded to `8636ad9` in the Z: checkout.
  - The untracked copy of the warm-up log, identical to the committed one, was moved to the scratchpad first,
    because it would have blocked the merge.
  - The author's uncommitted `.claude/claude.md` and `optimisation/miqp_solver.py` are unchanged (sha256 before
    and after).

**Open:**
- Spot check of two golden jobs (R2_O3, MC_O3) on `8636ad9`, then the push of `main` and the tag.
- The author's go-ahead for Phase 1, and decisions D2–D8.
- The author's edit of the style reference.
- Fix the stale K3 test, either in Phase 1 or now.
