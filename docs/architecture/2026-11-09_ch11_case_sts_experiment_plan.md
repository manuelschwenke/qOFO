# Ch 11 (`ch:case_sts`) — experiment plan: scripts, run counts, run times

Draft 2026-11-09 08:10 (Claude, session "Ch 11 experiment planning"). Status: **proposal, nothing
implemented or launched**. The tier is chosen by the author, in agreement with the parallel session
"Thesis structure analysis and cuts" (Z:\latex_diss_clone), which decides which Ch 11 sections survive.

Source of the campaign definitions: `Z:\latex_diss_clone\Chapters\Chapter11.tex` (study design of
2026-10-22; six campaigns K3-CAP, K3-COST, K3-SWP, K3-LINK, K3-TIME, K3-TERT; no results).

---

## 0. Update 08:15 — sized for the structure session's cut (Tier 1c)

The structure session proposes Ch 11 at 6 pages with 3 figures
(`Z:\latex_diss_clone\00_daily_log\2026-11-09_page_budget_cut_plan.md` § 8). **Not yet approved by the
author.** Surviving: 11.1 design, 11.2 capability + cost (one 2-panel figure merging
fig:case_sts:capability and :cost), 11.3 structural factors (fig:case_sts:map, full table to App C),
11.4 reserve (fig:case_sts:tertiary, O3 only), 11.5 summary. Dropped: K3-TIME (outlook), K3-LINK and H4
(at most one paragraph, no runs), fig:case_sts:embedded.

**Tier 1c = Tier 1 − K3-LINK + IBG location.** No change to any controller or to the runner; all new
code is experiment code (harness, variant generators, drivers, figures).

| Campaign | Design | Runs | CPU-h |
|---|---|---|---|
| K3-CAP | 6 OPs (W1–W6 anchors) × 141 requests (§ 3.1) | 846 | 28 |
| K3-COST | 2 OPs × 3 directions × 7 amplitudes × shift {−0.02, 0, +0.02} × taps {on, frozen} + 2 unequal-shift patterns; no weight diagnostic | ≈ 295 | 10 |
| K3-SWP | **full design of § 3.3 (author 2026-11-09 ~08:30: "run it full if feasible, decide later what to keep")**: 35 variants, all 8 factor groups of tab:case_sts:sweep + the two interaction blocks; battery 3 OPs × 41 requests + taps-frozen repeats | ≈ 4 600 | 153 |
| K3-TERT | O3 only; calibration 1 episode × 8 weights; production 20 episodes × {0 + 4 weights} (the zero runs are rerun, since reuse from the Ch 10 MC needs the same benchmark version and paramset) | 108 | 45 |
| **Sum** | | **≈ 5 850** | **≈ 236** |

**H0 measured (2026-11-09 09:10, replaces assumption A5):** one 30-min isolated request takes
**89–134 s** in a single process on e5wimi (a v5 shard running alongside), i.e. 1.0–1.5 s per 20-s
step. Planning value now **120 s** per isolated run (was 60 s); the CPU-h of the isolated campaigns
above are updated. Scaling under 30-way load is not yet measured. Tier 1c with full K3-SWP ≈ 236 CPU-h
≈ 5 h on 50 workers: still not the bottleneck. Profiling of the per-step cost (Q(V) plant loops vs
MIQP vs per-run `isolate`) is an open optimisation.

The selection of what K3-SWP shows in the main text (one figure, 1.5 pages) is made after the results;
the complete table goes to App C. The 13-variant subset below was the first sizing of the cut and is
kept only as the minimum if time runs out: impedance R,X × 0.5/× 2 (2); IBG location (3); couplers
2 of 3 and 1 of 3 at held unit rating (6); Q headroom × 0.5/× 2 (2).

- Wall time ≈ 3–4 h on e5power 30 + e5wimi 20 (K3-SWP ≈ 2 h, K3-TERT ≈ 1.5 h). Hosts and worker
  counts are agreed with the author before launch.
- New code ≈ 6.5 working days: harness 1.5, metrics + OPs 0.5, batteries 0.75, variant generators 2.5
  (all 8 groups: impedance, length with charging, location, meshing patterns, coupler subsets at held and
  constant rating, leakage, P+S capacity and headroom-only, technology / low-infeed capability),
  K3-TERT driver 0.25, figures 1.
- IBG capacity is varied as **Q headroom at fixed P** (needs a small new option; `dso_der_scale` scales
  P and S together, which changes the flows as well). Recommendation; the author may prefer the
  existing P+S scaling, which needs no code but confounds headroom with active-power flow.
- Figures: (1) 2-panel declared vs delivered + contribution–cost curve, (2) factor-effect map,
  (3) reserve vs e_v vs STS cost.
- Blockers unchanged (§ 5), plus: **benchmark version** — Ch 7's 2026-11-08 draft is `north_res`
  (W3 + W_N, no TS IBG in Area 2), Ch 10's runs still report W2 in Area 2. Ch 11 runs on whatever the
  author settles.

---

## 1. Short answer

The chapter as drafted needs **six campaigns, ≈ 16 000 isolated-STS runs and ≈ 650 full-network
runs**, about **460 CPU-h** (planning value, see § 2), i.e. ≈ 10 h wall time on e5power (30) + e5wimi
(20) once both are free. **Compute does not limit the plan; implementation does**: about 10 working days
of new code (fixed-boundary harness, variant generators, mixed-mode runner, reserve term in M,
availability sampler, figures). Three tiers:

| Tier | Content | New code | CPU-h | Wall time (50 workers) |
|---|---|---|---|---|
| **1 minimal** | CAP (6 OPs), COST (2 OPs), SWP 4 factors OFAT (11 variants), LINK reference only, TERT with O3 only | ≈ 5 d | ≈ 125 | ≈ 3 h |
| **2 recommended** | Tier 1 + SWP all 8 factors OFAT + 2 interactions, TIME (reference, 288 OPs), LINK + 2 variants and fixed-PF repeats, TERT with M | ≈ 8 d | ≈ 330 | ≈ 7 h |
| **3 as drafted** | every `\todo` of Chapter11.tex | ≈ 10–11 d | ≈ 460 | ≈ 10 h |

No production run can start before **B1** (v5 weights) is settled and the H fix branch is merged
(**B2**, now a code-consistency item only; § 5, corrected 2026-11-09 13:40). The harness and its smoke
tests can start now.

---

## 2. Assumptions

| # | Assumption | Status |
|---|---|---|
| A1 | Study network `rural_700_north_res` (author 2026-11-08); code on `res/network-north-2026-11-08` / `res/tuning-v5-2026-11-08`, **not** on `minimal/thesis-core` (which lacks the scenario) | fact |
| A2 | Weights, periods, model-update policy = `ch:timescales` result on that network, i.e. `ch9_selected_nr_2026_11_v5` (run 0002 in `F:\qOFO_v5`, II-b round 3 at 08:03) | pending |
| A3 | Selected STS: **DSO_2** (zone 2; couplers at IEEE 12, 14, 4; line scale 1.40). Reasons: zone 2 is the area with reactive scarcity (G3-off hours, no TS IBG on the north layout), so K3-LINK can show a benefit; its impedance is in the middle of the family (DSO_1 0.82, DSO_3 0.52, DSO_4 2.44), so the ×0.5/×2 sweep brackets the other STSs | proposal, author decides |
| A4 | n_int = 3 (three 300 MVA 3W couplers per STS); tertiary banks belong to the TS-OFO and are held at their reference state in fixed-boundary tests | fact (model) |
| A5 | Isolated-STS run (30 min = 90 steps at 20 s): **60 s** per run as planning value. Basis: one ≈ 30-bus PF + one STS MIQP per step. **Hypothesis**, replaced by the smoke test (step H0) | hypothesis |
| A6 | Full-network 180-min run: measured on Case-2 MC run 0002 (`F:\qOFO_res`, 30-way load): O3 median 838 s (p90 1727), O2 1289 s (p90 2114), M 2698 s (p90 5495). Planning value 1500 s for O2/O3, 2700 s for M | measured (old network) |
| A7 | Hosts: e5power 30 workers, e5wimi 20 workers (author rule of 2026-11-08); both busy with v5 + follow-ups C/D1/D2/G3-off until those finish | fact |

---

## 3. Campaigns: design, run counts, run time

Notation: OP = operating point (full-network snapshot from which the boundary phasors and the STS
initial state are taken); direction set D14 = common ± (2), single interface ± (6), opposing pairs
(i+, j−) for 3 pairs × 2 signs (6).

### 3.1 K3-CAP — conditional delivery at a fixed boundary (`ch:case_sts:boundary`, `:capability`)

- **Plant:** DSO_2 isolated; each coupler primary is an ideal source (ext_grid) with |V|∠θ from the OP
  snapshot (relative angles kept); voltage-dependent load model and IBG envelopes retained; banks at the
  snapshot state, their Q recorded. The controller keeps its own local model and permitted measurements.
- **Acceptance of the harness:** reproduce interface P/Q and internal voltages of each OP snapshot
  (tolerance to fix: 0.1 Mvar, 0.1 mpu) before any request.
- **OPs:** W1–W6 anchors (6).
- **Requests per OP:** zero (1) + D14 × 6 amplitudes {¼, ½, ¾, 1, 1¼, 1½} × declared CAIR endpoint
  (absolute grid 10/25/50 Mvar where the declared endpoint is 0) + refinement 4 bisection points per
  direction around the first tracking/admissibility transition = 1 + 84 + 56 = **141 runs**.
- **Recorded:** state after one parent period (180 s) and at 30 min (tap holding times retained);
  e_Q (eq:case_sts:tracking, tolerance 1 Mvar), ΔQ_del vector, CAIR intervals at the anchor, device
  headroom, voltages, line currents, winding loading, taps, saturation, slack, solver status; outcome
  class ∈ {tracked-admissible, tracked-inadmissible, settled-shortfall, not settled, infeasible,
  non-convergent}.
- **Total:** 6 × 141 = **846 runs ≈ 14 CPU-h ≈ 20 min**.

### 3.2 K3-COST — internal voltage cost (`ch:case_sts:cost`)

- 2 OPs (one importing, one exporting, chosen from the six) × 3 directions (common +, common −, one
  opposing pair) × 7 amplitudes (incl. 0) × boundary shift {−0.02, 0, +0.02} pu × taps {enabled,
  frozen} = 252, of which 42 are already in K3-CAP → **210**.
- Unequal shifts: 2 patterns × 2 OPs × 3 directions × 7 = **84**.
- Diagnostic weight variation (kept separate from the fixed-weight comparison): 2 weights × 2 OPs ×
  1 direction × 7 = **28**.
- **Total ≈ 320 runs ≈ 5 CPU-h ≈ 10 min.** Δf_V (eq:case_sts:incremental_cost) relative to the zero run
  of the same OP/shift/tap policy.

### 3.3 K3-SWP — structural and operating-condition variations (`ch:case_sts:sweep`)

One-factor-at-a-time around the reference, then interactions. Variants (all generated by one registry,
`sts_variants.py`, with a guard that each variant changes only its own fields, as in Case 2):

| Factor | Variants | n |
|---|---|---|
| Series impedance | R,X × 0.5, × 2; length × 2 (incl. charging), labelled separately | 3 |
| IBG location | near-interface, dispersed, remote (fixed total rating, profiles move with units) | 3 |
| Meshing | reduced mesh × 2 switching patterns, radial × 2 patterns | 4 |
| Coupling points | 2 couplers (3 subsets), 1 coupler (3 subsets) at held unit rating; 2 and 1 coupler at constant total rating | 8 |
| Transformer | leakage × 0.5, × 2 (consistent 3W set); taps frozen = request-level option, no new variant | 2 |
| IBG capacity | P+S × 0.5, × 2; Q headroom only × 0.5, × 2 (needs a new option: `dso_der_scale` couples P and S) | 4 |
| Technology / availability | PV-heavy, wind-heavy; low-infeed capability VDE dead zone vs reserved | 3 |
| Interactions | impedance × location (4 corners), impedance × headroom (4 corners) | 8 |
| **Total** | | **35** |

- **Battery per variant:** 3 OPs (import, export, low infeed) × (zero + 10 directions [common ±, single
  ± × 3, one opposing pair ±] × 4 amplitudes) = 3 × 41 = 123; taps-frozen repeat for the 8 coupler
  variants (+ ≈ 300).
- Operating state (common/unequal primary shifts) is covered by K3-COST; not repeated per variant.
- **Total ≈ 35 × 123 + 300 ≈ 4 600 runs ≈ 77 CPU-h ≈ 1.5–2 h.**
- Inadmissible initial states of a variant are classified and reported, never silently replaced.

### 3.4 K3-LINK — one coordinated STS in the interconnected system (`ch:case_sts:embedded`)

- **Needs a runner change (mixed mode):** today `dso_ids_to_run` freezes the taps of the excluded STSs
  after initialisation. Required: excluded STSs run the local mode of variant O2 (DiscreteTapControl on
  their couplers + local Q(V)), and the TS-OFO dispatches no PCC set-points to them. Configuration
  option, not a controller-architecture change — to be confirmed by the author.
- **Pairs:** per episode, `O2` (all STSs local) vs `O3-DSO_2` (only DSO_2 coordinated), same profiles,
  events, noise seed, initial state.
- **Episodes:** 30, disjoint from W1–W6, drawn with the Case-2 MC machinery: **20 G3-on + 10 G3-off**
  (stratified, because the scarcity is in G3-off hours, ≈ 15 % of the year; report strata separately and
  weighted).
- **Networks:** reference + 4 variants from K3-SWP (high/low delivery, high/low cost) = 5.
- **Runs:** 5 × 30 × 2 = 300; fixed-PF background on reference + 1 variant × 10 episodes × 2 = 40;
  all-STS-coordinated O3 on the reference × 30 (reusable from the Case-2 MC only if same network,
  paramset and seeds) = 30. **≈ 370 runs × 1500 s ≈ 155 CPU-h ≈ 3–4 h.**
- Primary measure: Δe_v per area (eq:case3:ev) between pairs; logged: interface P/Q of all STSs, TS
  actuator moves, bank offsets (parent-owned compensation not attributed to STS IBGs).

### 3.5 K3-TIME — availability over the profile year (`ch:case_sts:availability`)

- **Sampling:** joint profile year stratified 4 seasons × 6 time-of-day blocks × 2 infeed regimes = 48
  strata × 6 samples = **288 OPs**, weights ω_n = stratum duration / samples; days of W1–W6 excluded.
- **Boundary phasors:** from a full-network PF snapshot of the same hour with the TS at its reference
  operation (stated assumption; one PF per hour, minutes in total), via
  `analysis/annual_dso_pq_characterization.py` / `probe_dso_boundary_conditions.py`.
- **Requests per OP:** zero + common ± × 2 amplitudes + single ± × 3 at 1 amplitude = 11.
- **Variants:** reference on all 288; 2 informative SWP variants on 96 OPs.
- **Chronological days:** high export, high import, changing low-infeed availability × 3 variants,
  24 h with a request step every 2 h (9 runs).
- **Total ≈ 3 170 + 2 110 + 9 ≈ 5 300 runs ≈ 95 CPU-h ≈ 2 h.** p̂_del (eq:case_sts:availability)
  by direction, season, time of day; denominators and inadmissible baselines reported.
- Coincidence with a TS need is **not** established by K3-TIME; only the K3-LINK episodes speak to it.

### 3.6 K3-TERT — reserve as an explicit objective (`ch:case_sts:tertiary`)

- **Needs code:** the reserve term `g_res_sg` exists in the TS-OFO (`tso_controller.py`, per zone),
  **not** in the central controller M (`central_controller.py` has no `g_res`). Either implement it in M
  (≈ 0.5 d + test) or run K3-TERT with O3 only (Tier 1).
- Calibration: 1 episode × 8 log-spaced weights × O3 (not reported as result) → fixes the grid.
- Production: 20 preselected episodes × {0 + 4 weights} × {O3, M} = **200 runs** (100 in Tier 1).
  Zero-weight runs reusable from the Case-2 MC only if same network/paramset/seeds.
- **≈ 100 × 1500 s + 100 × 2700 s ≈ 120 CPU-h ≈ 2.5–3 h** (Tier 1: ≈ 42 CPU-h).
- Reported per area: both directional reserves, tie-line Q, neighbouring generator outputs, e_v, STS
  cost, violations; paired differences against the zero-weight run.

### 3.7 Totals

| Campaign | Runs | CPU-h (planning) | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|---|---|
| K3-CAP | 846 | 14 | ✔ | ✔ | ✔ |
| K3-COST | 320 | 5 | ✔ (no weight diag.) | ✔ | ✔ |
| K3-SWP | 4 600 | 77 | 11 variants ≈ 25 | 27 + 8 ≈ 70 | 77 |
| K3-LINK | 370 | 155 | ref only ≈ 50 | ≈ 110 | 155 |
| K3-TIME | 5 300 | 95 | — (outlook) | ref only ≈ 55 | 95 |
| K3-TERT | 208 | 120 | O3 only ≈ 42 | ✔ | ✔ |
| **Sum** | | | **≈ 125** | **≈ 330** | **≈ 460** |

If A5 is off by × 3 (isolated run 3 min), Tier 3 becomes ≈ 830 CPU-h ≈ 17 h; still not the bottleneck.

---

## 4. Scripts (`experiments/ch_12_case3_sts_support/`, results in `results/ch_12_case3_sts_support/`)

All producers use `experiments/thesis_runs.py::start_thesis_run` (target = the section label), a
process pool with `*_NUM_THREADS=1`, `pythonw` without console for long runs, resume by the same call.

| Script | Role | Effort |
|---|---|---|
| `sts_boundary.py` | library: extract the selected STS from a full-network snapshot, ext_grids at the coupler primaries with snapshot phasors, restore plant + controller state, run the STS controller loop against a fixed request vector, return records | 1.5–2 d |
| `metrics_sts.py` | e_Q, ΔQ_del, Δf_V, minimum signed margin, winding loading, outcome classes, p̂_del | 0.5 d |
| `k3_ops.py` | OP selection and snapshots (W1–W6 anchors, import/export/low-infeed classification) → `ops.json` | 0.5 d |
| `k3_cap.py`, `k3_cost.py` | request batteries (directions × amplitudes × OPs × shift × tap policy, refinement) | 1 d |
| `sts_variants.py` | variant registry + guard; applied identically to isolated and embedded builds; new headroom-only option | 2 d |
| `k3_swp.py` | sweep driver over variants × reduced battery | 0.5 d |
| `k3_link.py` (+ runner mixed mode) | paired embedded runs on the Case-2 MC machinery | 1 d |
| `k3_time.py` | stratified profile-year sampler, PF phasor snapshots, chronological days | 1 d |
| `k3_tert.py` (+ `g_res_sg` in M) | calibration + production | 1 d |
| `figures_k3.py` | fig:case_sts:capability, :cost, :map, :embedded, :tertiary; Appendix C tables | 2–3 d |

---

## 5. Blockers, risks, open points

- **B1 Weights.** v5 (`ch9_selected_nr_2026_11_v5`) is not selected yet. Ch 11 says its weights are
  those of `ch:timescales`; every production run waits for GO.
- **B2 H sn_mva slip, fix B (corrected 2026-11-09 13:40: not decisive for K3).** `compute_dQtrafo3w_hv_ds`
  (DSO interface Q × coupler tap) is ≈ 100 × too small on sn_mva = 100 networks (memory `h-sn-mva-slip`);
  fixed on `res/h-sn-mva-fix-2026-11-09`, not merged. The earlier text here said these entries feed the
  CAIR projection and the STS tracking; that was wrong. `DSOController.generate_capability_message`
  (dso_controller.py l. 468–562) maps only the IBG Q capability through the open-loop ∂Q_iface/∂Q_IBG
  block (no tap columns), and the Q-tracking gradient on the tap columns is scaled by
  `gamma_oltc_q = 0` (checked in the captured W1 controller). The entries reach the STS step only through
  the curvature term, where the fix branch weights them by γ (= 0); effect on the v5 λ screen +7e-5. The
  claim "fix B forces a re-tune" is retracted (memory). Remaining item: merge the fix branch before the
  production runs, so the record runs on one code state. Fix A acts on the TS controller only and enters
  K3 through the captured OPs.
- **B3 Branch.** The harness must be built on the north_res/v5 code line, not on `minimal/thesis-core`.
- **B4 Hosts** are occupied by v5 and its follow-ups.
- **R1** The fixed-boundary snapshot of a G3-off hour may not have a PF solution once the request moves
  the STS far; classified as outcome, not replaced.
- **R2** K3-LINK modified-STS networks change the TS loading slightly; the unit commitment of the
  episode must be recomputed per variant (12-h commitment window, `unit_commitment_window_s`) or held at
  the reference commitment — to be declared before the runs (recommendation: hold the reference
  commitment, so the pairs differ in the STS only).
- **R3** The CAIR issues found in Case 2 (ignores STS voltage limits and coupler taps; withdrawal until
  the next TS dispatch) will show up in K3-CAP as declared/delivered gaps. That is a finding, not a bug
  to fix in Ch 11 (no remedy implemented; design note required).
- **Open** Tier choice; selected STS (A3); whether K3-TIME stays in the thesis or goes to the outlook;
  whether M is needed in K3-TERT.

## 6. Proposed order

1. **H0 (now, dev only, not of record):** `sts_boundary.py` + snapshot reproduction test + one request on
   DSO_2 with the as-built H and the v4/Stage-I weights; measure the per-run cost → replace A5.
2. Author: tier, selected STS.
3. After v5 GO and the H fix merge: recapture W1–W6, K3-CAP + K3-COST (≤ 1 h) → choose LINK/TIME variants
   from them.
4. K3-SWP (≈ 2 h) in parallel with the mixed-mode implementation.
5. K3-LINK and K3-TERT on the full network (≈ 3–6 h), K3-TIME on the remaining workers.
6. Figures + Appendix C.
