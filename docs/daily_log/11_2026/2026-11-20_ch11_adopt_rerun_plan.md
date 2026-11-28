# 2026-11-20 (night) – Ch 11 under the adopted interface: what is rerun, what is recomputed, what stands

Branch `res/ch11-tert-adopt-2026-11-20` = f6032ea (adopted interface: C+I CAIR for OFO+, common endpoints for
SVR+, interface droop) + merge of `res/ch11-k3-tert-2026-11-18` (K3-TERT scenarios and scripts, no controller
changes; merge without conflicts), worktree `F:\qOFO_tert_adopt` on e5wimi, clone `F:\qOFO_runs\qOFO_tert_adopt`
on e5power. The author chose C+I although the gate failed narrowly (R3 G3: DSO_4 tracking 2.8 vs limit 2.4 Mvar).

## 1. The fixed-boundary operating points do not change (check run tonight)

All fixed-boundary results of Ch 11 rest on the OPs of K3 run 0004 (`k3_ops.py`: O3, undisturbed, window start,
30 min, 12-h unit commitment). The check `_launch/k3_op_check.py` (e5power, clone `qOFO_adopt` @ f6032ea) runs
exactly this capture at W6 and W2, once with the defaults (interval CAIR, no droop) and once with the adopted
settings, and compares every numeric record field (453 fields, 91 records each).

- Only the declared capability (`dso_trafo_q_cap_min/max_mvar`) and the solve times differ.
- Largest difference of any state quantity: 6e-9 (MW/Mvar). STS 2 at the anchor: IBG Q 8e-11 Mvar, coupler
  flows 2e-10 Mvar, taps identical.
- Reason: in 30 undisturbed minutes no declared bound or facet binds, and the droop's dead band (0.01 pu around
  an anchor re-set at each dispatch) is not left.

Hence these stand **without rerun**: K3-SWP2 Layer A (OPF capabilities, regions, bodies; 0011, 0015–0019),
Layer B controller runs (0012–0014), boundary shift (0020–0023), taps (0027–0053), K3-ROB convergence (0024
Layer A loop gain, 0025 OPF after outages, 0026 closed loop). The STS control law is unchanged by the adoption,
and the droop acts in the cascade runner on the TS bus voltages, which the fixed boundary holds.

## 2. Recomputed offline (no simulation campaign)

The declared set drawn over the capability results changes from the interval box to the C+I declaration (box
around the C+I set as input bounds, facets as soft rows); SVR+ reads the common endpoints.

- `fig:case_sts:regions`, `fig:case_sts:body`, `fig:case_sts:tapregions`, `fig:case_sts:tapstep` and their
  numbers (import 5–8 % below the marginal capability, export ×1.36–2.18, body fills 18 % of the box, P3 inside
  the box, the "box would not shrink" argument): C+I set from the CAIR ingredients stored in 0004 `ops.json`
  (`cair_ingredients`: S, IBG Q, IBG Q bounds) with `controller/joint_cair.py::common_individual_set`.
  Sub-second; the handover assigns it to the laptop.
- `ch:case_sts:robust:cair` (declared intervals after an outage, 0024/0025):
  - stale model: the base-point model with the pre-event headroom, so its C+I set follows from 0004 as above;
  - rebuilt model: needs the rebuilt sensitivities per outage, which 0024 did not store. A Layer-A-only rerun of
    `k3_rob` that dumps S, IBG Q and bounds per event (W6, W2) takes a few minutes; K3 code (`F:\qOFO_k3`) plus
    a copy of `controller/joint_cair.py`. Not queued: needs a small code change on the K3 branch first.

## 3. Rerun: K3-TERT OFO+ (closed loop, depends on the declaration and the droop)

`ch:case_sts:tertiary` and `fig:case_sts:tertiary` rest on closed-loop OFO+ runs on the dip27 code without the
adopted interface. OFO runs stay (no STS-OFO, no capability message, no droop).

- Job list `experiments/ch_11_case2_multisystem/ref/k3_tert_jobs_2026-11-20_adopt.txt`, 103 OFO+ runs:
  - every OFO+ run of the figure table (`graphics/Ch11/data/2026-11-19_k3_tert/tert_runs.csv`): K1 33, U1 33,
    K3 15, U4 12 (five seeds 20261027–31 for K1/U1 at g ∈ {0, 30, 100, 300, 1000, 3000} plus g ∈ {200, 600,
    2000} at the default seed; for K3/U4 the default-seed sweep plus seeds 28/29 at g ∈ {0, 300, 1000});
  - the OFO+ sweeps cited in the text: E2 (R2) and K2 at g ∈ {0, 100, 300, 1000, 3000}, default seed.
- Queue: `k3_tert_queue` with `--tag-prefix tert_ci --stagger 5` and the five `--config-set` items of the
  adopted interface (`dso_cair_mode=common_individual`, droop 2000 Mvar/pu, scale rating, dead band 0.01 pu,
  `tso_pcc_rebase=droop`).
- Expected: ~45 CPU-h (OFO+ runs took 16–47 min each); ~2–2.5 h on e5power with 30 workers shared with another
  user's job.
- Afterwards: pull to `Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\ref\_tert_adopt\`, rebuild
  `tert_runs.csv` with `k3_tert_sweep_eval.py` (tag prefix `tert_ci`), rerun `make_tikz_tert.py`, and re-check
  the selection-rule statement under OFO+ (no machine at its limit ≥ 15 min).

## 4. Not affected / not yet run

K3-LINK, K3-TIME and K3-NOISE have no runs yet; they should use the adopted interface from the start.
