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

## 13:23 K3-CAP development pass launched (author: "can you already run it? you can take 2 additional workers")

- **Does it need v5?** Not to run: the battery runs on whatever SELECTED_PARAMSET the branch has. It
  needs v5 to be *of record*: the weights set the STS tracking speed and f_V, and the TS controller
  weights set the captured OPs (W1–W6 recapture). This pass therefore checks the pipeline, the outcome
  classes and the wall time under load, and gives a first look at the capability shape.
- **Correction (13:40) of the blocker line above:** fix B does *not* enter CAIR. The CAIR maps only
  the IBG Q capability through the open-loop ∂Q_iface/∂Q_IBG block (dso_controller.py l. 468–562, no tap
  columns), and the STS Q-tracking gradient on the tap columns is scaled by `gamma_oltc_q = 0` (checked
  in the captured W1 controller). The slipped entries reach the STS step only via the curvature term
  (negligible; +7e-5 on the v5 λ screen per memory `h-sn-mva-slip`). Plan § 5 B2 corrected: only a
  code-consistency item (merge `res/h-sn-mva-fix-2026-11-09` before the record runs).
- **Code change (k3_cap.py, uncommitted):** the noise-seed offset is now fixed per window
  (`_seed_k`: W1 → 1 … W6 → 6, seed = cfg seed + 1000·k) instead of the position in the `--windows`
  subset, so a subset run uses the same realisation as the full run.
- **Test (in-process, before launch):** W1, single0+, η = 15.0 Mvar, horizon shortened to 420 s:
  JSON written, 49 s wall for 21 steps (≈ 2.3 s per 20-s step on the loaded host, i.e. ≈ 3 min per
  30-min request; the smoke at lower load gave 1.5–2.2 min). Outcome `not_settled` at 420 s (expected
  for the short horizon); e_Q 2.43 Mvar at 180 s, 0.52 at 420 s; cross-coupling into interface 1 0.47 Mvar.
- **Launch:** pid 33400, 2 workers, hidden window; 510 requests in window order W1…W6, resumable.
  Folder (not of record, README and a copy of k3_cap.py inside):
  `F:\qOFO_k3\results\ch_12_case3_sts_support\_dev\2026-11-09_cap_v4_asbuilt\`. Host e5wimi:
  40 logical CPUs, 83 % load before launch.
- **13:35 priority/affinity per the e5wimi rule** (memory `e5wimi-worker-cap`, written by another
  session today: ≤ 10 workers of mine until 18:00, +2 today = 12; priority Normal, because another
  logon's ≈ 42 CPU-bound processes run at Normal): launched at BelowNormal, then set parent, both
  workers and conhost to **Normal** and pinned them to **0x500000** (CPUs 20, 22), disjoint from the v5
  daytime mask 0x55555. No other session's process touched.
- **First results (13:26):** zero request tracked_admissible, e_Q 0.31 Mvar, f_V 2.8 mpu; common+ at
  ¼ edge tracked_admissible, delivered 98 % of the request; 128–132 s wall each (at BelowNormal).
  Expected: W1 after ≈ 1.5 h, all six ≈ 9 h (≈ 22:30).

### 15:23 W1 complete (85 requests; development, NOT of record)

Wall time per 30-min request at Normal priority under host load: median 164 s, p90 211 s, max 244 s
(planning value was 120 s → plan CPU-h ≈ +35 %). Remaining 425 requests ≈ 9.7 h on 2 workers.
Outcomes: 28 tracked_admissible, 51 shortfall_admissible, 6 shortfall_inadmissible; no abort, no solver
failure, no non-convergent PF; all settled.

Delivered fraction ΔQ_del·r / ΔQ_req·r per fraction of the declared edge (T tracked, S shortfall,
s! shortfall and voltage band left):

| direction | edge [Mvar] | ¼ | ½ | ¾ | 1 | 1¼ | 1½ |
|---|---|---|---|---|---|---|---|
| common+ | 30.1 | T .98 | T .98 | T .99 | S .94 | S .89 | S .86 |
| common− | 43.6 | T .97 | T .99 | S .92 | S .87 | S .84 | S .83 |
| single0+ | 30.1 | T .97 | T .98 | S .90 | S .70 | S .58 | S .50 |
| single1− | 85.5 | S .94 | S .97 | S .95 | s! .86 | s! .70 | s! .64 |
| single2− | 85.6 | T .99 | T .99 | S .93 | s! .80 | s! .62 | s! .55 |
| pair12 | 51.6 | T 1.01 | T 1.00 | S .77 | S .58 | S .46 | S .39 |

(all 14 directions in the run folder; summary script in the session scratchpad.)

Observations (hypotheses):
- Requests up to ½ of the declared edge are tracked in 13 of 14 directions; beyond ¾ none is.
- **Import side:** interface 0 saturates at ΔQ ≈ +21…24 Mvar against a declared +30.1, with 42 mpu
  voltage margin and no tap move (single0+): a limit that the voltage band does not explain. Diagnostic
  running (per-IBG Q vs the controller's bounds and the CAIR sensitivities).
- **Export side:** the minimum voltage margin falls to ≈ 0 (−0.9 mpu at single1− ≥ 1.0): the STS upper
  voltage limit binds before the IBG capability, which CAIR does not represent (plan R3). Taps move
  (up to 12 operations in 30 min), f_V rises from 2.8 to 30 mpu.
- After one parent period (180 s) the error is still several Mvar for requests ≥ ½ edge (common− ½:
  3.65 → 0.34 Mvar at 1800 s); tracking is reached by the end of the horizon.

### ~15:45 diagnostic: why interface 0 saturates (W1; scratchpad `k3_diag_iface0.py`)

Two W1 requests rerun with full rows (common+ 1¼ edge, single0+ 1 edge; 83 / 97 s wall), per IBG:
open-loop ∂Q_iface/∂Q_IBG (the block CAIR uses), Q at start and end, the controller's Q bounds.
- Every entry of ∂Q_iface/∂Q_IBG is negative (IBG injection lowers the import at every coupler), so
  all three declared Δmax are attained at the **same corner** (every IBG at its lower Q rail), which
  gives ΔQ = (30.1, 51.6, 44.5) Mvar. Interface 0's +30.1 is therefore not reachable unless interfaces 1
  and 2 move by +51.6 and +44.5 at the same time. The declared box [Δmin, Δmax]³ contains points
  outside the reachable set {S·Δu : Δu within the IBG ranges}.
- Interface 0 is dominated by the STATCOM-capable park at bus 63 (sgen 19, ∂Q_0/∂Q = −0.86): it ends at its
  lower rail (−23.1 Mvar) in both requests. PV units at P ≈ 2 MW have no Q range in the controller's
  capability model (Q bounds 0/0).
- Recomputed CAIR from these ingredients equals the declared one (30.1, 51.6, 44.5): the CAIR code
  does what it is documented to do.

**Joint edge (LP on the controller's own model):** η*_r = max η s.t. S·Δu = η·r, Δu within the IBG Q
ranges (taps excluded, as in CAIR). Delivered edge = largest binding-component amplitude
min_{j: r_j≠0} ΔQ_del,j / r_j over the six requests.

| direction | declared | joint LP | delivered | del/LP | off-axis max | taps | V margin |
|---|---|---|---|---|---|---|---|
| common+ | 30.1 | 26.8 | 24.3 | 0.91 | – | 1 | 42 mpu |
| common− | 43.6 | 36.3 | 27.5 | 0.76 | – | 8 | 0 |
| single0+ | 30.1 | 22.6 | 22.8 | 1.01 | 2.4 | 0 | 42 |
| single0− | 43.6 | 26.4 | 27.2 | 1.03 | 3.5 | 0 | 29 |
| single1+ | 51.6 | 42.9 | 48.7 | 1.14 | 3.4 | 2 | 40 |
| single1− | 85.5 | 50.7 | 81.7 | 1.61 | 24.3 | 12 | −0.9 |
| single2+ | 44.5 | 33.9 | 50.0 | 1.47 | 1.9 | 2 | 42 |
| single2− | 85.6 | 57.6 | 71.0 | 1.23 | 15.6 | 9 | −0.1 |
| pair01 | 30.1 | 19.9 | 20.8 | 1.04 | 0.4 | 1 | 21 |
| pair10 | 43.6 | 24.0 | 23.2 | 0.97 | 0.7 | 1 | 42 |
| pair02 | 30.1 | 19.7 | 19.6 | 1.00 | 1.7 | 1 | 31 |
| pair20 | 43.6 | 22.0 | 21.5 | 0.98 | 1.7 | 1 | 42 |
| pair12 | 51.6 | 28.2 | 27.4 | 0.97 | 2.1 | 0 | 30 |
| pair21 | 44.5 | 24.5 | 28.9 | 1.18 | 1.2 | 1 | 5 |

Reading (hypotheses on one OP, v4 weights; not of record):
- Where no tap moves much and the voltage band is not reached, delivered = joint LP edge within ±4 %
  (single0±, pair01/10/02/20/12): the shortfall against the declared edge is the box-vs-reachable-set
  geometry of the marginal intervals, not slow tracking. Joint/declared = 0.50–0.89 on W1.
- common−, single1−, single2− end at the STS upper voltage limit (margin ≈ 0; neither CAIR nor the LP
  has voltage limits); the controller moves taps (8–12 operations) and, in the single directions, gives
  up the other interfaces (off-axis 16–24 Mvar).
- single1+/2+ and pair21 exceed the LP edge with 1–2 tap operations: the coupler taps add capability
  that CAIR does not declare.
- Consequence for K3-CAP (proposal to the author): report the joint edge as a third reference next to
  the declared and the delivered edge; it needs S, Q_IBG, the IBG ranges at the anchor (available in the
  captured controller; post hoc for this pass).

## ~16:20 joint edge added to K3-CAP (author: "Yes, add it")

The structure session lists the three-reference panel in its page-budget note (§ 8) as an undecided
option at no page cost (panel (a) of the 2-panel figure of 11.2).

**Code (branch `res/ch11-k3-2026-11-09`, `F:\qOFO_k3`, uncommitted):**
- `sts_boundary.cair_ingredients(ctrl, meas, cap)` (new): reads what the CAIR is computed from out of
  the controller, by the same branches as `DSOController.generate_capability_message`: open-loop
  S = ∂Q_iface/∂Q_IBG per IBG (E-mapping or bus duplication, post-T' fallback), measured IBG Q, the
  controller's IBG Q bounds at the measured P. Recomputes the declared intervals and raises if they
  differ from the message. Controller model and measurement only.
  Also: the module docstring now describes the `select_subnet` isolation (was "out of service").
- `k3_ops.anchor_cair(snap, net_iso)` (new; `capture_one` uses it): declared intervals plus
  `cair_ingredients` in `ops.json`. `k3_ops --augment` adds the ingredients to an older `ops.json` from
  its pickles and checks that the declared intervals come out unchanged.
- `k3_cap.joint_edge(r, ing)` (new): η*_r = max η s.t. S·Δu = η·r, qmin − q0 ≤ Δu ≤ qmax − q0 (scipy
  `linprog`, HiGHS); ranges that a noisy q0 puts on one side of zero are widened to contain zero. No
  taps, no voltage limits, as in CAIR. `request_edge(rec)` (new): binding component
  min_{j: r_j≠0} ΔQ_del,j / r_j capped at η, and the off-axis change. `edges_table(out, ops)` and
  `--table <folder>` (new): one row per (OP, direction) with declared / joint / delivered edge, the
  ratios, and off-axis change, tap operations, V margin and outcome of the request at the delivered edge
  → `edges.csv`. `build_tasks` stores `joint_edge` in every task; the thesis-run header names the three
  references.
- **Reason:** separate the three causes of the gap between declared and delivered capability
  (marginal-interval geometry, STS voltage limits, tap capability not declared).

**Checks:**
- `--augment` on the six dev OPs (`ops.before_augment.json` kept): declared intervals reproduced
  in all six.
- `--table` on W1 reproduces the scratchpad diagnostic table exactly.
- `build_tasks`: 510 tasks, 504 with a joint edge (the zero requests have none).
- The running pass (pid 33400) is not affected: its processes imported the old module, which it reads
  at start; the copy `k3_cap.py.snapshot` in the run folder is the code that produces it.

Joint/declared from the anchor model alone, all six windows (a prediction for W2–W6 deliveries):

| direction | W1 | W2 | W3 | W4 | W5 | W6 |
|---|---|---|---|---|---|---|
| common+ | 0.89 | 0.72 | 0.89 | 0.81 | 0.98 | 0.78 |
| common− | 0.83 | 0.72 | 0.88 | 0.82 | 0.98 | 0.67 |
| single0+ | 0.75 | 0.60 | 0.75 | 0.69 | 0.83 | 0.62 |
| single0− | 0.60 | 0.52 | 0.71 | 0.69 | 0.87 | 0.51 |
| single1+ | 0.83 | 0.84 | 0.77 | 0.88 | 0.79 | 0.75 |
| single1− | 0.59 | 0.60 | 0.73 | 0.83 | 0.76 | 0.72 |
| single2+ | 0.76 | 0.74 | 0.78 | 0.75 | 0.81 | 0.80 |
| single2− | 0.67 | 0.70 | 0.74 | 0.78 | 0.81 | 0.65 |
| pair01 | 0.66 | 0.53 | 0.66 | 0.63 | 0.69 | 0.57 |
| pair10 | 0.55 | 0.49 | 0.63 | 0.62 | 0.76 | 0.47 |
| pair02 | 0.65 | 0.53 | 0.62 | 0.65 | 0.77 | 0.52 |
| pair20 | 0.50 | 0.44 | 0.59 | 0.59 | 0.78 | 0.43 |
| pair12 | 0.55 | 0.50 | 0.50 | 0.57 | 0.71 | 0.41 |
| pair21 | 0.55 | 0.53 | 0.54 | 0.64 | 0.67 | 0.57 |

Observation: the gap is largest in the high-infeed windows W2 and W6 and smallest in W5 (night). Why
W5 is closest to its declared box is open (candidates: the Q ranges at low P, a different sign
pattern of S); to be checked when W5's requests are done.
