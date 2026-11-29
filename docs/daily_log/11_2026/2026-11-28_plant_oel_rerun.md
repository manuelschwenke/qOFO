# 2026-11-28 — Plant OEL/UEL rerun (R2, R3, Case-2 MC, Ch 11 reserve study)

Handover: `Z:\Python_Projekte\HANDOVER_plant_oel_rerun_2026-11-28.md` (thesis session, laptop).
Author, 17:20: "just use 30 cores anyway on e5power and 30 on e5wimi, take high priority. rsteppan will
hopefully end soon. start now". At that time rsteppan's PyCharm pools (since 26.11 09:10) held 16 threads
on e5wimi (20 cores / 40 threads) and 30 of 36 cores on e5power.

## Code

Branch `res/oel-rerun-2026-11-28`, worktree `F:\qOFO_oel_rerun` (e5wimi), clone
`F:\qOFO_runs\qOFO_oel_rerun` (e5power, from `qOFO_ifacelog` + bundles in `F:\qOFO_runs\_bundles\`).

| Commit | What |
|---|---|
| 95cdb48 | base (MC S2/O3 of record) |
| c9fc130 | merge `res/cen-coupler-owner-2026-11-22` (89d472a), clean |
| c383fa3 | merge `res/ch11-tert-civ-2026-11-21` (1482e0a), clean |
| c1b78a5 | merge `res/oel-2026-11-11` (fd8f3ba): no conflicts; the merge adds exactly a00fe71..fd8f3ba (10 files, 537+/17-) |
| **6d334aa** | merge `res/cair-arms-2026-11-21` (d5b4340) for the OPF-C+I arm of A3 (not named in the handover, but run 0006 needs `dso_cair_mode=opf_ci`). Two conflicts, side-by-side additions, both kept: `configs/config.py` (`dso_cair_voltage_rows` + `opf_cair_accept`), `controller/dso_controller.py` (the base's C+I call with voltage rows + the arms' `_last_cair_inputs`). Everything it adds acts only under `opf_ci`. |

Tests: `test_gen_capability_limit.py`, `test_reachability.py`, `test_cair_voltage_rows.py` 23 passed on 6d334aa.
Full suite on 6d334aa (`_oel_rerun/pytest_full.out`, 2 h 12 min): 1180 passed, 19 skipped, 2 failed, both in
`tests/experiments/test_ch9_procedure_v2.py` (`test_engagement_bounds`,
`test_the_largest_rho_within_the_margins_is_chosen`). The file passes alone on 6d334aa and on 95cdb48 (3 passed,
1 skipped) and the merge touches neither the test nor `experiments/ch_09_parameter_selection`: an order
dependence of the full run, unrelated to the limiter.

## Making sure the limiter is on

- Every production command passes `--config-set plant_gen_oel=True`. `run_ref` applies `--config-set` last
  (after variant, paramset, scenario); `run_mc` hands it to the workers of the listed variants through the env.
  After the merge `make_config` defaults to True as well.
- `_oel_rerun/oel_preflight.py` builds every worker configuration as run_ref / run_mc do and asserts
  `plant_gen_oel=True` and `enforce_q_lims_plant=True` (without the second, the limiter writes limits no solve
  enforces): OK on e5wimi and e5power (6d334aa); `--off` OK for the G1 flag sets.
- `run_mc --config-set` never reaches the prescreen, and the merged prescreen would run with the limiter: all
  prescreens are copied (108 from mc/0014; O3 to 300 from mc/0018, 376 prescreens).
- Console line of every run: `[10.3] OEL/UEL: 5 machines held on their capability curve (plant)`.
  `_oel_rerun/oel_audit.py` checks the flag, the line and (`--pkl`) `gen_plant_q_held` in the records.

## Pitfalls met

- `run_ref --minutes 60` changes the unit commitment (window = horizon): the first G1 pieces differed from the
  360-min records by 503 MW in `zone_p_gen` (`uc_offline_gens` differ). The G1 pieces therefore pin
  `unit_commitment_window_s=21600.0` (as scenario A180 does).
- `run_mc --also-seeds` accepts only seeds among the first screened ones; the MC part of G1 runs run_mc's own
  `variant_task` on the chosen (seed, variant) pairs (`_oel_rerun/gate_mc.py`).
- Windows does not pass the HIGH class on to pool workers: `_oel_rerun/prio_keeper.py` raises every python
  process under the clone to HIGH every 15 s.
- Gates of c1b78a5 (17:30) stopped at 17:48 for the arms merge; their folders are in
  `_oel_rerun/gates/_aborted_c1b78a5/`.

## Schedule

`_oel_rerun/slot_runner.py`: jobs in order, at most 30 worker slots per host (cap in `_oel_rerun/cap.txt`).

- e5power (started 17:58, provisional until the gates pass): MC LOC+OFO (20 workers, mc/0019), SVR+ (10,
  mc/0020), then OFO+ to 300 (10, mc/0021), then the 103 Ch 11 OFO+ jobs (C1).
- e5wimi (after the gates): MC SVR (14 workers, mc/0022), CEN (13, mc/0023, from 20:59 once 13 slots were free),
  R2/R3 per variant, the four CAIR arms, then the 20 Ch 11 OFO runs (C2).
- Run numbers: placeholders mc 0018 (e5power), 0021 (e5wimi), 0023 (Z:), ref 0200 (e5power). The e5power host
  check took ref 0201, so the C1 runs number from 0202. The Z: placeholder mc/0023 reserves 0019-0023 there:
  0019-0021 are the e5power campaigns (LOC+OFO, SVR+, OFO+), 0022-0023 the e5wimi ones (SVR, CEN); they are
  mirrored to Z: under their own names.

## Production log

- 20:35 e5power: **MC SVR+ mc/0020 done** (108 runs, 2 h 37 min on 10 workers). Audit: 108/108 worker logs with
  the OEL line (5 machines), 108/108 records with `gen_plant_q_held`. Outcomes vs mc/0017: one change,
  **20261079 fail_abort -> fail_osc** (no longer aborts with the limiter); otherwise the same 103 ok,
  20261014/018/100 fail_osc, 20261074 fail_abort.
- 20:36 e5power: **MC OFO+ mc/0021** started (10 workers), prescreens copied from mc/0018: 300 runs, seed list
  20261007..20261312 **equal to mc/0018's**, all 376 prescreen files byte-identical.
- 23:10 e5power: **MC LOC+OFO mc/0019 done** (216 runs, 5 h 12 min on 20 workers); the 103 Ch 11 OFO+ jobs (C1)
  start in the freed slots.
- 00:46 e5wimi: **phase A done**: 16 runs, ref 0007-0022 of the worktree, every one exit 0 and 1080/1080 records
  (360 min). Audit (`oel_audit.py --pkl`): 16/16 with the OEL/UEL line (5 machines) and `gen_plant_q_held` in
  every record. R2 LOC (0011) is bit-identical to gate G2 (0001), as it must be (same code, host and command).

  | Run | Variant | Wall (min) | Held by the plant limiter |
  |---|---|---|---|
  | 0011 R2 | LOC | 112 | G3 at OEL 79.3 min (279.3-358.3) |
  | 0007 R2 | SVR | 228 | G3 at OEL 88.0 min (271.3-359.0) |
  | 0013 R2 | OFO | 88 | G3 at OEL 1.3 min (300.0-301.0) |
  | 0016 R2 | SVR+ | 36 | none |
  | 0018 R2 | OFO+ | 36 | none |
  | 0009 R2 | CEN | 79 | none |
  | 0012, 0008, 0014, 0017, 0019, 0010 R3 | LOC, SVR, OFO, SVR+, OFO+, CEN | 100, 224, 114, 33, 39, 86 | none |
  | 0015, 0020, 0021, 0022 R2 arms | OPF-C+I, joint, interval, zonotope (OFO+) | 66, 29, 24, 25 | none |

  Replay against the curve (`oel_check_g3.py`, tolerance 1e-4 Mvar, `_oel_rerun/replay_phaseA.out`): no machine
  beyond its curve in 14 runs (OFO largest 6.4e-5 Mvar). R2 LOC: one step, G3 279.3 min, 0.025 Mvar (as in G3).
  R2 SVR: G3 above the curve by more than 1e-4 Mvar in 137 of its 264 held steps, max **0.045 Mvar** (90 steps
  > 1e-3, 27 > 1e-2, none > 0.1), all while held at the OEL. By the limiter's acceptance rule a held machine ends a
  solve that far off its curve only after `n_tight` = 25 re-solves, when the loose 0.5 Mvar applies (by design); against a curve of about
  460 Mvar that is 1e-4 relative.
- 01:00 Z:: phase-A and gate runs mirrored to `Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\ref\_oel_20261128\`
  (gates in `_gates\`), 272 files, 226 MB, byte count equal to the worktree.
- 01:30 **C1 consistency check** (C1 `E2 g0 O3 n20261027`, e5power ref 0267, vs phase-A R2 OFO+, e5wimi ref 0018):
  e_v 8.9690 mpu and area 2 13.0592 mpu in both (record pair: 8.97 / 13.06). The configurations differ only in
  `result_dir` and `tso_g_res_sg=0` vs `0.0`. The series are not bit-identical: they drift apart from the
  first step at the host level (total generator Q up to 0.14 Mvar at 360 min; the reserve diagnostics
  `zone_q_reserve_dn_mvar` up to 164 Mvar at single steps). As found in G1, the two hosts differ, so the pair
  crosses hosts. Same-host check queued on e5power: R2 OFO+ in the phase-A form (`X_E2_O3_hostcheck`, tag
  `oel_E2_O3_hostcheck`) starts when the e5power runner ends.
- 02:00 **Phase A against the records** (`gate_compare.py`, limiter ON vs the e5wimi records, limiter OFF):
  R2 and R3 **OFO+** (vs `_civ_20261121/0003`, `/0004`) and **CEN** (vs `_cen_dip_20261122/0005`, `/0006`) are
  identical to 3.4e-13 over all fields: neither the box of the records nor the curve binds there. **SVR+** (vs
  0030, 0031, f6032ea): states within 1e-8 (e_v within 6e-13), diagnostics `dso_cair_facets` and reserves up to
  0.05 (a logging field that follows the 1e-8 drift; the drift probably comes from the limiter's control pass in
  each solve, not verified). LOC, SVR, OFO change: in the records the +-0.5 S_n box held G3 below its curve (plant_oel_check
  `box_r23.out`: R2 LOC 85 min, SVR 126 min, OFO 19 min; R3 SVR 61 min); now the curve holds it (R2 LOC 79 min,
  SVR 88 min, OFO 1.3 min; R3 none).
- 02:00 thesis data: views `_views/2026-11-29_v5rb_E2_oel` and `_views/2026-11-29_v5rb_P2R_B03B15_L_Q4M_oel`
  (every variant from `_oel_20261128`), data folders `graphics/Ch10/data/2026-11-29_case3_*_oel` by
  `graphics/Ch10/data/setup_2026-11-29_oel.py` (copy of `setup_2026-11-23_cendip.py`).
- 02:26 e5wimi, C2 at g_res = 0 (OFO, seed 20261027): **TERT_U1** ok, G3 held at its UEL 204.3 min (156-360; record:
  below the UEL 204.3 min by up to 46 Mvar). **TERT_K1** ok, G3 at its OEL 54.7 min (241-295). **TERT_K3 FAILS**
  (ref 0024): `LoadflowNotConverged` at step 288 (96.0 min), 288 records; the runner's exit file says 0 (run_ref
  exits 0 when a variant fails: status.json is the evidence, not the exit code). Record `_tert/0006` O2 completes
  (no divergence in its console). Course: at the 600 Mvar connection (91.7 min) the first post-event solve with Q
  limits diverges, the warm re-solve ("via no Q limits, Q limits, Q(V) loops active") converges to another state
  (G3 264 vs 290 Mvar in the record; the record's post-event OLTC tap-rate limit on 11 transformers does not
  appear); steps 279-287 diverge every step and converge only with the Q(V) loops held; at 96.0 min, the TS
  dispatch at which the record's G3 and G7 go 9.7 / 9.5 Mvar beyond their curves, every fallback fails (singular
  Jacobian). No machine is held before the failure (G7 288.6 of 289.9 Mvar at 93.7 min). In this over-excited
  case the curve is tighter than the box (G3 about 331 vs 400 Mvar, G7 290 vs 350 Mvar).
  All 103 C1 OFO+ runs on e5power: status ok, 1080 records each.
- 02:35 e5power, diagnosis: `X_K3_O2_off` (TERT_K3 g0 OFO, limiter OFF, 6d334aa: does the merged code complete as
  the record?) and `X_K3_O2_on` (limiter ON on the other host: does it fail the same way?), tags
  `k3diag_off_...`, `k3diag_on_...`.
- 02:50 R2/R3 thesis data regenerated (43 scripts, exit 0; ts_ibg_util with the plant-law wrapper and PYTHONPATH
  F:/qOFO_cen_eval, as setup_2026-11-23_ts_ibg_plantlaw.py). `tab:case3:ref` (e2_derived.out): LOC e_v
  31.81 -> 31.69, SVR 28.29 -> 28.01 (t_out 68.4 -> 67.4 %, couplers 174 -> 173), OFO 24.28 -> 24.25 (taps
  27 -> 26, couplers 137 -> 135); SVR+, OFO+, CEN unchanged. R3 (r3q_table.out): only SVR changes (e_v^p
  3.82 -> 3.34, t_out 68.3 -> 68.7 %, area 2 t_out 16.1 -> 23.7 %, banks 3 -> 4, couplers 29 -> 30).
- 02:55 **CAIR arms**: interval (0021), joint (0020), zonotope (0022), OPF-C+I (0015) identical to their records
  (`_cair_arms_20261121/0002`, `0032`, `_cair_arms_20261121/0003`, `/0006`) to 3.4e-13, so
  `2026-11-21_case3_cair_arms` stands unchanged. The C+I arm without voltage rows (0030, not in the rerun list)
  reaches neither the curve (replay at tolerance 0) nor the box (largest |Q| 47.5 % of 0.5 S_n): unchanged too.
- 02:56 e5power: **MC OFO+ mc/0021 done** (300 runs, 6 h 20 min on 10 workers); the runner ended, the same-host
  check started.
- 03:22 **C1 consistency check, same host:** R2 OFO+ in the phase-A form on e5power (`X_E2_O3_hostcheck`, ref
  0307) and C1 `E2 g0 O3 n20261027` (ref 0267) are **bit-identical** (max |diff| 0 over all fields and steps).
  The cross-host pair differs only by host arithmetic.
- 03:00 **TERT_K3 OFO with the limiter on e5power** (`X_K3_O2_on`, ref 0306): fails the same way, at step 288
  (96.0 min), 288 records; e5power vs e5wimi over the 288 steps max |diff| 5.2e-6 (host level). The failure is
  not a host artefact. `X_K3_O2_off` (limiter OFF) still running.
- 03:25 pulled from e5power to `_oel_rerun/pulled/`: mc/0019, mc/0020 (1588 files, 1847 MB), the 103 C1 runs
  (`tert_oel/`, 1236 files, 1452 MB), refs 0267, 0306, 0307; file counts and bytes equal to e5power.
- 03:40 audit of the pulled e5power results (`_oel_rerun/audit_pulled_e5power.out`): 427 runs with the OEL/UEL
  line, 0 problems: mc/0019 216/216 and mc/0020 108/108 worker logs (5 machines) and records with
  `gen_plant_q_held`; the 103 C1 OFO+ runs all with the held-field, **no machine held in any of them**.
- 04:00 **Ch 11 OFO+ table** (`k3_tert_sweep_eval.py` on the 103 C1 runs ->
  `graphics/Ch11/data/2026-11-29_k3_tert_oel/tert_runs_oel_ofop.csv`) against `2026-11-21_k3_tert_civ/
  tert_runs_civ.csv` (e5wimi records): all 103 rows ok; 62 runs agree to 1e-4 over all 160 numeric columns, 89 to
  1e-2; e_v within 0.0065 mpu everywhere; the largest differences are area-2 reserve minima / percentiles in a few
  U1 / K1 / K2 runs (U1 g100 n29: 2.5 Mvar in rm_p5_a2, e_v 6.6e-4 mpu). No machine is held in any C1 run: the differences are small numerical drift (records e5wimi, rerun e5power;
  plus the 1e-8 effect of the limiter's solve pass seen in R2 SVR+), amplified through discrete decisions; no
  limit binds.
- 03:45 **TERT_K3 OFO diagnosis, result.** `X_K3_O2_off` (6d334aa, limiter OFF, e5power, ref 0305): ok, 1080
  records, equal to the record `_tert/0006` O2 within 5.2e-6 (host level) over all 1080 steps, G3 / G7 beyond
  their curves by 9.7 / 15.5 Mvar as in the record. With the limiter ON it fails on both hosts at step 288.
  **So the limiter causes the failure, not the merge or the host.** Mechanism, as far as the logs show:
  with the limiter the solves right after an event enforce the Q limits from the first attempt
  (`_q_post_event`, runner l. 2628 / 4330, design of 2026-11-11 for Case 1); without it the first attempt is
  unconstrained. At the 600 Mvar connection (step 275) the constrained attempt diverges (singular Jacobian)
  although no machine is at its curve (record state: G3 290 of 336, G7 258 of 294 Mvar); the warm staged
  re-solve converges to another state (G3 264 Mvar) and no post-contingency tap move is clamped (the record
  clamps 11 transformer taps there); from step 276 the relays and the post-profile tap-rate limit move four
  trafo3w taps every step, from step 279 every plant solve diverges and converges only with the Q(V) loops held,
  and at step 288 (TS dispatch, where under the box G3 and G7 go beyond the curve) nothing converges.
  **Open:** a true loss of an operating point under the curve (tighter than the box here: G3 ~331 vs 400, G7
  ~290 vs 350 Mvar) or a weakness of the constrained post-event path. Telling them apart needs a code switch
  (constrained post-event solves without the limiter's limits, or the limiter with the legacy unconstrained first
  attempt); not done here (no code changes beyond the merges) -> author.
- 03:50 the 103 C1 runs mirrored to `Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\ref\_tert_oel\` (1236 files,
  1 522 981 013 B, equal to the pulled copy).
- 04:20 pulled mc/0021 (1581 files, 2 176 651 206 B, equal to e5power); audit: 300/300 worker logs with the OEL
  line (5 machines); records with the held-field in 297 (the three runs that stop after one record, 20261150 /
  155 / 192, fail at step 1 as in the record and have no record after the limiter's first solve).
  **Outcomes against the records:**
  - OFO+ on 300 (vs `_record_20261124_civ_cendip_iface`): 20261079 fail_abort(456) -> **ok**; 20261264
    fail_abort(453) -> **ok**; the other non-ok runs as in the record: 20261074 fail_abort(108), 20261100
    fail_osc, 20261150/155/192 fail_abort(1), 20261217 fail_abort(369), 20261236 fail_abort(277), 20261255
    fail_osc.
  - LOC (mc/0019 vs mc/0014): 20261079 fail_abort(456) -> **ok**; no other non-ok run.
  - OFO (mc/0019 vs mc/0014): 20261079 fail_abort(456) -> **ok**; 20261074 fail_abort(99) as in the record.
  - SVR+ (mc/0020 vs mc/0017): 20261079 fail_abort(456) -> fail_osc (an observation).
  - So 20261079, where every variant aborted at the same step in the record, becomes feasible with the limiter.
- 04:25 e5power, classification of the OFO+ failure at an event step beyond the window (20261236, as
  `merged_from_classify_20261125.json`; 20261264 needs none any more, OFO+ completes it): LOC, OFO (`K_plain`) and
  SVR+ (`K_s2`) with the limiter via `gate_mc.py` -> `_oel_rerun/classify/`; SVR and CEN follow on e5wimi when
  slots are free.
- 04:26 mc/0019, 0020, 0021 mirrored to Z: `results/ch_11_case2_multisystem/mc/` (1010 / 578 / 1581 files, bytes
  equal to the pulled copies).
- 04:40 MC record set `results/ch_11_case2_multisystem/mc/_record_20261129_oel` (e5wimi worktree): base = mc/0021
  (OFO+ on 300, prescreens of mc/0018, 1581 files), merge_mc of mc/0019 `--variants L2,O2` (216 runs) and
  mc/0020 `--variants S2` (108 runs), no prescreen mismatch, no task_crash. SVR (mc/0022) and CEN (mc/0023)
  follow when they end.
- 06:38 / 06:46 MC SVR (mc/0022, 13+1 workers, 11.3 h wall, mean 83 min per run) and MC CEN (mc/0023, 9.8 h,
  mean 60 min per run) ended, both rc 0. Audit (`_oel_rerun/audit_mc_S1_M.out`): 216/216 worker logs with the OEL
  line (5 machines), every record with `gen_plant_q_held`, 0 problems.
  **Outcomes against the record set** (`_record_20261124_civ_cendip_iface`, 106 per variant; 20261117/118 are new):
  - SVR: 107/108 ok; 20261079 fail_abort(456) -> **ok**; 20261100 fail_abort (156 min, 4.7 min after the trip
    of G6) -> **ok**; 20261038 fail_osc as in the record.
  - CEN: 107/108 ok; 20261079 fail_abort(456) -> **ok**; 20261074 fail_abort (31 min) as in the record.
- 06:49 merge_mc of mc/0022 `--variants S1` and mc/0023 `--variants M` into `_record_20261129_oel`: no prescreen
  mismatch, no task_crash. The record set now holds LOC, SVR, OFO, SVR+, CEN 108 runs each and OFO+ 300.
- 06:50 classification of 20261236 on e5power ended at 04:17 / 04:23 (pulled to `_oel_rerun/pulled/classify/`,
  12 files, bytes equal; audit 3/3 with the OEL line and held-field): LOC and OFO fail_abort at record 277 as in
  the record (`merged_from_classify_20261125.json`); **SVR+ now completes it (ok, 540 records; record:
  fail_abort 277)**. So 20261236 is no longer an episode on which all six fail. SVR and CEN on it started on
  e5wimi 06:52 (`prod/K_S1M.bat`, `gate_mc.py`, prescreen of the record set, 2 workers, HIGH) ->
  `_oel_rerun/classify/mc_S1M`.
- 06:54 first evaluation pass of the record set (evaluate_mc_wu.py --warmup-min 27, with and without
  --osc-observation, PYTHONPATH F:/qOFO_cen_eval; unpickling of the new logs checked with that checkout); to be
  repeated once SVR / CEN on 20261236 are merged.
- 08:02 SVR / CEN on 20261236 (e5wimi, `classify/mc_S1M`): both fail_abort (SVR 281 records, ValueError in the
  single-slack Jacobian copy; CEN 277, LoadflowNotConverged); audit 2/2 with the OEL line and held-field. Merged with
  the three e5power runs into the record set (`merged_from_classify_20261129.json`; prescreen sha256 equal in all
  sources). Record set: LOC, SVR, SVR+, OFO, CEN 109 runs each, OFO+ 300.
- 08:05 all C2 jobs ended (runner "all jobs ended" 08:05:30). **TERT_K3 OFO at g_res = 100 and 300 fail too**
  (step 288 / 306, `LoadflowNotConverged`), like g_res = 0; g_res = 1000 / 3000 complete and equal the record
  (no machine beyond the curve there in the record either). Every other C2 run ok (1080 records).
- 08:07 **evaluate_mc_wu.py on the complete record set** (`evaluate_mc_wu27.out`, `evaluate_mc_wu27_osc.out`):
  - with --osc-observation: window 20261007..20261111, replaced [20261074] (record: ..20261113, replaced 20261074,
    079, 100); classes 46 / 33 / 21 (unchanged); **infeasible: none** (record 20261079, 20261236, 20261264).
    Failures: LOC, SVR, SVR+ 1 of 109; OFO, CEN 2 of 109; OFO+ 6 of 300 (CP95 0.039; record 8 of 300, 5 of 297
    without the infeasible, CP95 0.035).
  - without: window ..20261116, replaced 20261014, 018, 038, 074, 079, 100.
- 08:14 MC thesis data `graphics/Ch10/data/2026-11-29_case3_mc_oel_wu27/` (`setup_2026-11-29_mc_oel_wu27.py`, copies
  of 2026-11-24_case3_mc_osc_wu27 with the record set path changed; 16 scripts exit 0; `side_by_side/*.diff`,
  `mc_numbers_side_by_side.out`).
- 08:11 **replay of every MC and Ch 11 run against the plant curve** (`_oel_rerun/oel_replay_all.py` ->
  `replay_all.csv` / `.out`, 968 runs): MC 845 runs, largest excess 0.042 Mvar (CEN), held in 9 runs (OFO+ 4,
  SVR 3, CEN 2); C1 none held, none beyond. C2: beyond by more than 0.5 Mvar in U1 (G3, 204.3 min, 16.5 Mvar) and
  U4 (G3, 41.0 min, 13.0 Mvar), **exactly in the steps held at the UEL**. Cause: the replay (as plant_oel_check)
  evaluates the curve at `zone_v_gen` = `net.gen.vm_pu`, the AVR set-point (runner l. 6354), the limiter at the
  solved terminal voltage; the UEL scales with v^2. Inverting the UEL line for the held steps gives a terminal
  voltage of 0.953-0.977 pu (set-point 0.950-0.970), at which Q is on the curve exactly. The records carry no
  terminal voltage of the machines (`bus_vm_pu` has no generator buses), so this is a consistency argument, not an
  independent check. The same set-point voltage enters the logged TSO band `gen_q_min/max_mvar`, so
  k3_tert_sweep_eval's r goes below -1 at a held UEL (U1 -1.056, U4 -1.053).
- 08:19 Ch 11 data `graphics/Ch11/data/2026-11-29_k3_tert_oel/` (merge_ofo.py, compare_oel.py, make_tikz_tert*,
  k3_tert_taps; README): OFO+ trends, the compact K3 figure and the tap table within 0.5 Mvar of 2026-11-21;
  selection rule unchanged; App C.4.7 range 0.013-0.033 pu on the record baselines.
- 08:20 prio_keepers stopped on both hosts (`prio_keeper.stop`).
- 08:21 **Z: full.** The mirror of mc/0022, 0023, the C2 and the classification runs to Z: stopped with
  "There is not enough space on the disk" (ERROR 112) after about 205 MB, although Windows shows 189 GB free:
  Z: is `\e5server\homefolders$\mschwenke`, so a quota on the home folder. The partial copies (created
  08:20:36-08:22:03 by the mirror; sources complete on F:) were removed, which freed the space for the data
  commit and the report. **Not mirrored:** mc/0022, mc/0023, the 20 C2 runs, the 5 classification runs
  (1.35 GB together); they stay on e5wimi F: until the quota allows.
- 08:33 coupler set-point statistic of App C.2 (no script in the thesis data): one fixed definition, old and new
  record set alike (`2026-11-29_case3_mc_oel_wu27/coupler_setpoint_changes.py`): OFO+ 266 -> 269 events, >= 2 in
  the same direction 92 -> 91 %, one 7 -> 8 %, opposite 1 -> 1 (the text's 193 / 80 % / 19 % / 1 not reproduced,
  definition unknown).
- 08:50 report `Z:\Python_Projekte\REPORT_plant_oel_rerun_2026-11-29.md`. Thesis data committed in
  `Z:\latex_diss_clone` main **f93dd589** (no `.tex` text; not pushed). This log, the `_oel_rerun` tools and their
  audit / replay outputs on `res/oel-rerun-2026-11-28` (55b1eb2 and the next commit; not pushed). Open for the
  author: TERT_K3 OFO failures, the Z: quota (mirror of mc/0022, 0023, C2, classification runs), App B reference
  windows (script missing), the App C.2 coupler statistic definition; superseded runs not archived.
- 10:38 **Old runs deleted on Z:** (author: "can you delete old results we no longer need? not the second recent
  ones"; list confirmed with "Delete, then mirror"). `_oel_rerun/cleanup_20261129/cleanup_z_old_runs.py` (manifest
  and log in the same folder; note `results/ch_11_case2_multisystem/CLEANUP_2026-11-29.md` on Z:). Deleted were
  `runs/` of mc/0001, 0002, 0003, 0004, 0007, 0009, 0011 and 0013 and of step/0002, plus the whole folders mc/0006,
  0008, 0010 (smoke tests) and ref/_tert_adopt: 28.48 GB, 19,715 files, 10:38-10:41. The campaigns keep README,
  config, prescreen, logs, evaluation and summary tables, plus a `RUNS_DELETED_2026-11-29.txt` note. Kept: the OEL
  rerun, the 11-24 record (mc/0014, 0016-0018), mc/0005 K2-SCARCE, mc/0015, ref/_tert, _tert_civ, all R2/R3 runs.
- 10:42-10:55 mirror rerun (`cleanup_20261129/mirror_rest.ps1`, log `mirror_20261129b.log`): mc/0022, mc/0023, the
  20 C2 runs -> `ref/_tert_oel/`, the classification runs -> `mc/_classify_20261129_oel/`. Check
  `mirror_check.py --hash`: 25 pairs, 1,416 files, 1.416 GB, all SHA-256 equal.

## Gates

Comparison: `_oel_rerun/gate_compare.py` (every numeric field of every record, timing fields skipped),
summary `_oel_rerun/gate_g1.py`.

**G1 (limiter OFF, 6d334aa on e5wimi), state 18:35:**

| Piece | Record (host) | Result |
|---|---|---|
| R2 60 min SVR+ | ref/0030 (e5wimi) | bit-identical |
| R2 60 min OFO+ | ref/_civ_20261121/0003 (e5wimi) | bit-identical |
| R2 60 min CEN | ref/_cen_dip_20261122/0005 (e5wimi) | bit-identical |
| TERT_K3 60 min OFO | ref/_tert/0006 (e5wimi, 50ca57a) | bit-identical |
| MC LOC 20261007/008 | mc/0014 | bit-identical (metrics and series) |
| R2 60 min LOC / SVR / OFO | ref/0001 (e5power, 5c2d8b0) | max 6.6e-9 / 8.9e-9 / 5.2e-6 (P, Q totals) |
| MC OFO 007/008 | mc/0014 (e5power) | series max 9.2e-9, metrics max 2.7e-8 |
| MC SVR+ 007/008/084 | mc/0017 (e5power) | metrics max 6.4e-8 (series not on Z:) |
| MC OFO+ 007/008 | mc/0018 (e5power) | metrics max 9.9e-7 |

Every piece whose record was computed on e5wimi is bit-identical; every difference is against a record from
e5power (Intel Xeon 6154 vs AMD EPYC 9475F), at the level of power-flow and solver tolerances (largest in the
optimiser variants). Later also: MC CEN 007/008/084 bit-identical (mc/0016, e5wimi); MC LOC 084
bit-identical; MC SVR 007/008 vs mc/0014 (e5power) 4e-8.

Two checks that settle it (both done by 19:16):

- **(a) Same code on e5power** (`_oel_rerun/gates_host/` and ref 0201 in the e5power clone): 6d334aa reproduces
  the e5power records **bit-identically**: R2 60 min LOC / SVR / OFO vs ref/0001, MC OFO 007/008 vs mc/0014,
  MC SVR+ 007/008 vs mc/0017, MC OFO+ 007/008 vs mc/0018 (metrics and every series, max |diff| 0).
  The same code on the two hosts differs (OFO+ series up to 6e-3 in one field, metrics up to 1e-6).
- **(b) Unmerged base 95cdb48 on e5wimi** (`F:\qOFO_oel_base`, detached worktree): bit-identical to the merged
  branch on e5wimi for R2 60 min LOC / SVR / OFO and MC SVR+ / OFO+ 007/008.

**G1 PASS:** with the limiter off the merge changes nothing; the differences to e5power records are host
arithmetic. Consequence for the campaign: as in the record set, results are host-specific at the 1e-6 level,
so each variant's ensemble runs on one host (e5power: LOC, OFO, SVR+, OFO+, Ch 11 OFO+; e5wimi: SVR, CEN, R2/R3,
CAIR arms, Ch 11 OFO). The C1 consistency check (TERT E2 g0 OFO+ vs A1 R2 OFO+) crosses hosts and will therefore
show host-level differences, not bit-identity.

e5wimi production started 19:18 (runner, cap 28 until G2 and the last MC gate run end; cap 30 from 19:44).

**G2 PASS** (R2 LOC 360 min, limiter ON, ref 0001 in the worktree, 103.6 min on e5wimi): console
`[10.3] OEL/UEL: 5 machines held on their capability curve (plant)`; `gen_plant_q_held` in 1080/1080 records;
G3 above 400 Mvar from 276 min for 84 min, max 457.2 Mvar at 358 min (curve 406–467 Mvar), held at its OEL
79 min; no other machine held; no post-event fallback line ("post-contingency PF with Q limits ...").

**G3 PASS** (`_oel_rerun/oel_check_g3.py`, the replay of `plant_oel_check_2026-11-28/oel_check.py` with the
rerun code and tolerance 1e-4 Mvar): beyond the curve by more than 1e-4 Mvar in one step only, G3 at
279.3 min by 0.025 Mvar (held at the OEL; the step took 12.5 s, i.e. more than `n_tight` = 25 re-solves, after
which the limiter accepts within its loose tolerance of 0.5 Mvar by design). All other steps <= 1e-4 Mvar
(largest 9.7e-5). At 0.5 Mvar: no exceedance.
