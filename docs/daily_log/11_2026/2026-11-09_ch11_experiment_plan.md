# 2026-11-09 — Ch 11 (`ch:case_sts`) experiment plan drafted

**Time:** 08:10. **Session:** "Ch 11 experiment planning" (Claude), in parallel with "Thesis structure
analysis and cuts" (Z:\latex_diss_clone).

**What:** planning only, no code changed, nothing launched. Plan:
`docs/architecture/2026-11-09_ch11_case_sts_experiment_plan.md`.

**Content:** the six campaigns of Chapter11.tex (K3-CAP, -COST, -SWP, -LINK, -TIME, -TERT) as run
matrices with counts and CPU-h, three tiers (≈ 125 / 330 / 460 CPU-h), the script layout under
`experiments/ch_12_case3_sts_support/`, and the order of work.

**Inventory facts used:**
- No producer for Ch 11 exists. A PF-only isolated-STS builder with stiff 345 kV sources exists
  (`network/ieee39/analysis/probe_dso_boundary_conditions.py`, north_res code line), no controller loop.
- `dso_ids_to_run` freezes excluded STS taps after initialisation (runner comment, multi_tso_dso.py
  ≈ l. 1531); K3-LINK needs a mixed mode (excluded STSs in O2 local mode).
- Reserve term `g_res_sg` exists in the TS-OFO only; `controller/central_controller.py` has none.
- Wall times of 180-min runs from Case-2 MC 0002 (F:\qOFO_res, 30-way load): O3 median 838 s, O2 1289 s,
  M 2698 s, S1 2900 s, L2 2613 s.

**Reason:** author request to plan Ch 11 simulations before the structure session finishes its cut.

**08:15 update:** the structure session proposed Ch 11 at 6 pages / 3 figures (Tier 1 without K3-LINK,
K3-TIME to the outlook; not yet approved by the author). Plan § 0 sizes it as "Tier 1c": 13 one-factor
variants incl. IBG location, K3-TERT O3 only, ≈ 3 250 runs, ≈ 97 CPU-h, ≈ 5 days of new experiment code,
no controller or runner change.

**~08:30 author decisions:** "yes, start" (the fixed-boundary harness, step H0); K3-SWP is to run in
full ("dont save too much in advance in K3-SWP ... run it full if feasible from computation times, and
decide later what to keep or drop"). Plan § 0 updated (≈ 5 850 runs, ≈ 141 CPU-h); structure session
informed.

## Code: fixed-boundary harness (H0), ~08:40–09:20

- **Where:** new worktree `F:\qOFO_k3`, branch `res/ch11-k3-2026-11-09`, created from
  `res/tuning-v5-2026-11-08` @ 583c24c (north_res network). Not committed yet.
- **What:** `experiments/ch_12_case3_sts_support/sts_boundary.py` (new).
  - `capture_op(cfg, sts_id, anchor_s)`: runs the coupled benchmark through
    `run_multi_tso_dso` with `pre_loop_hook` (keeps references to `net` and `dso_controllers`) and
    `STEP_HOOK` (deep-copies both at the anchor step and ends the run with an `EarlyStop` subclass).
    No runner change.
  - `isolate(snapshot)`: copy of the captured net; every bus outside the STS out of service except
    the 345 kV primary of each coupler, which gets an ext_grid at the captured |V|∠θ. Indices are
    unchanged, so `measure_zone_dso`, `writes_from_dso` and the controller's index lists work as in
    the runner. Banks held at the captured step.
  - `run_request(snapshot, dq, horizon_s, noise_seed, freeze_taps, boundary_shift_pu)`: delivers
    `Q_set = Q_base + dq` once (`SetpointMessage`, held), then per `dt_s` exactly the runner's STS
    step: measurement → `MeasurementNoiseModel.apply` → capability message (recorded every TS period)
    → `apply_qw_reset` → `step` → `writes_from_dso` → `PandapowerStaticPlant.advance`
    (distributed slack off). Records interface P/Q, STS voltages, taps, IBG P/Q, line and winding
    loading, bank Q, solver status, slack. A non-converged PF ends the test as an outcome.
  - `freeze_taps` pins the controller's tap range to the captured tap (the controller knows) and
    drops the plant write.
- **Key structural facts:** `make_config` sets `local_sensitivities_dso=True`, so the STS controller's
  cached model is its own sub-network with the coupler primaries as virtual slack; the fixed boundary
  matches that model assumption. The runner's existing frozen-parent mode
  (`q_pcc_injection_with_ofo_parent`, Ch 8 N_inner) is not a fixed boundary (TS AVRs still respond)
  and is not used.
- **Reason:** basis of K3-CAP, K3-COST and K3-SWP; built first because every tier needs it.
- **Correction during the smoke (09:00):** isolating by taking the rest of the net out of service did
  not converge (the dead TS islands stay in the PF matrix). `isolate` now uses
  `pp.select_subnet(..., keep_everything_else=True)` and keeps the plant controllers whose element
  survives (`QVLocalLoop` by `sgen_idx`; the TS slack's `SlackQLimit` is dropped); an unknown
  controller type raises.
- **Also added:** `metrics_sts.py` (e_Q at 180 s and end, ΔQ_del vector, f_V over the terminal
  window, minimum signed voltage margin over all instants, line/winding loading, tap ops, losses,
  outcome classes `non_convergent / solver_failure / not_settled / tracked_(in)admissible /
  shortfall_(in)admissible`; tolerances provisional: 1 Mvar, terminal 300 s, settle 0.5 Mvar);
  `k3_ops.py` (W1–W6 anchor capture, not run yet); `capture_op` sets
  `unit_commitment_window_s = 12 h` unless the config has one.

### Smoke result H0 (development, NOT of record)

DSO_2, reference period start 2016-01-05 08:00, O3 under this branch's SELECTED_PARAMSET
`ch9_selected_uc_2026_11_v4` (weights tuned on rural_700, run here on north_res; not v5),
as-built H (fix B not applied), unit commitment over the 31-min capture run (smoke only; fixed since).

| Test | Result |
|---|---|
| Capture (coupled, 30 min) | 202 s wall |
| Isolated reference PF vs coupled snapshot | ΔP 3.6e-7 MW, ΔQ 1.9e-7 Mvar, ΔV 1.1e-10 pu |
| CAIR at anchor (Δ per interface) | min [−45.1, −88.0, −87.9], max [+28.8, +49.5, +42.3] Mvar; Q_base [−7.7, −6.5, −9.9] |
| zero, 30 min | tracked_admissible; e_Q 0.34 Mvar; f_V 2.25 mpu; 0 taps; 89 s |
| +20 Mvar each | tracked_admissible; e_Q 1.99 (180 s) → 0.44 Mvar; ΔQ_del [19.8, 19.7, 19.6]; f_V 7.80 mpu; 0 taps; 125 s |
| −20 Mvar each | tracked_admissible; e_Q 3.65 (180 s) → 0.42 Mvar; f_V 4.63 mpu; 2 taps; margin 27 mpu; 134 s |

Observation (not a finding of record): after one parent period (180 s) the request is not yet within
the 1 Mvar tolerance; it is by ≈ 600 s. Ch 11 reports both horizons, as planned.

## ~08:50 commit + W1–W6 capture (author: "Commit, capture W1–W6")

- **Commit 372f872** on `res/ch11-k3-2026-11-09` (`F:\qOFO_k3`): `sts_boundary.py`, `metrics_sts.py`,
  `k3_ops.py` (now also records the CAIR declared at the anchor, from a noisy packet on a copy of the
  controller, plus IBG P and S_n), plan and this log.
- **Capture launched 08:54** (pid 96740), detached, **2 workers at BelowNormal priority**: e5wimi was
  at 100 % CPU with v5 Stage II-b round 4 (20 workers, started 08:26), which is on the critical path
  for every Ch 11 production run. Done 09:01. Folder (not of record, README inside):
  `F:\qOFO_k3\results\ch_12_case3_sts_support\_dev\2026-11-09_ops_v4_asbuilt\`.
- Same caveats as the smoke: v4 weights on north_res, as-built H. Recapture after v5 GO / fix B.

| W | IBG P / S_n [MW] | P_iface sum [MW] | Q_iface [Mvar] | taps | V range [pu] | CAIR Δmin / Δmax per interface [Mvar] | declared edge common + / − [Mvar] |
|---|---|---|---|---|---|---|---|
| W1 | 263 / 700 | −80.2 (export) | [−10.2, −8.7, −10.6] | [0,0,0] | 1.028–1.038 | [−43.6, −85.5, −85.6] / [30.1, 51.6, 44.5] | 30.1 / 43.6 |
| W2 | 290 / 700 | −81.1 (export) | [4.2, −20.8, 20.2] | [0,−1,−2] | 1.032–1.073 | [−58.3, −147.7, −126.2] / [34.8, 100.2, 69.1] | 34.8 / 58.3 |
| W3 | 86 / 700 | +105.3 (import) | [−12.0, −16.8, −21.4] | [0,0,0] | 1.029–1.037 | [−37.3, −64.3, −60.2] / [31.1, 52.6, 50.5] | 31.1 / 37.3 |
| W4 | 67 / 700 | +122.4 (import) | [−5.2, −37.1, −4.7] | [0,0,−1] | 1.032–1.067 | [−40.9, −89.8, −67.1] / [28.3, 66.4, 42.6] | 28.3 / 40.9 |
| W5 | 24 / 700 | +177.5 (import) | [−3.8, −35.6, −2.4] | [0,0,−1] | 1.032–1.065 | [−27.1, −23.9, −24.8] / [24.8, 28.5, 27.4] | 24.8 / 23.9 |
| W6 | 398 / 700 | −220.6 (export) | [2.0, −16.1, 4.0] | [0,0,−1] | 1.033–1.062 | [−51.3, −152.9, −109.9] / [42.1, 98.2, 84.2] | 42.1 / 51.3 |

Reproduction of the coupled snapshot by the isolated net, all six: ΔP ≤ 3.0e-6 MW, ΔQ ≤ 9.4e-7 Mvar,
ΔV ≤ 4.5e-10 pu.

Observations (development data, hypotheses for the production run, not findings):
- The common-direction edge is set by interface 0 (the smallest Δmax) in every window; the sum of the
  single-interface (+) edges is 1.1× (W5) to 2.0× (W2) three times the common edge, i.e. the marginal
  intervals are wider for single requests than the common direction can use.
- W5 (night, IBG P 3 % of S_n) still declares ±24–28 Mvar per interface: the reserved capability of
  the coupling parks (`*_res`).
- W2 has V_max 1.073 pu, 7 mpu below the STS band edge 1.08: export requests (common −) are the
  likely place for an admissibility transition.
- Proposed K3-COST pair (author decides): W6 (largest P export, highest IBG infeed) and W5 (largest P
  import, lowest infeed); alternative to W5 without the night case: W4.

**Drafted, not committed, not run:** `k3_cap.py` (K3-CAP battery: D14 directions; amplitudes
¼…1½ × declared edge, absolute grid 5–50 Mvar where the edge < 1 Mvar; `--refine` adds 4 amplitudes
inside the first transition per direction; one noise seed per OP; `start_thesis_run` or `--dev-out`).
First pass = 6 × 85 = 510 requests (≈ 17 CPU-h at 2 min), refinement ≤ 336.

**Blockers recorded:** v5 weights not selected; H sn_mva fix B (DSO interface Q × coupler tap, enters
CAIR) undecided; hosts busy with v5.
