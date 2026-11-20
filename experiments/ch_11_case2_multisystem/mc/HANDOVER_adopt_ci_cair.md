# Handover: overnight reruns of SVR+ (S2) and OFO+ (O3) with the adopted interface – C+I CAIR (gated) + interface droop

For the Claude Code session on **e5wimi**, written 2026-11-20 on the laptop. That session plans and starts
everything on **e5wimi and e5power** (about 30 workers each), **directly from the shared checkout
`Z:\Python_Projekte\qOFO`**, as for campaign 0009. It **replaces** `HANDOVER_adopt_cair_droop.md` (joint box
only), which must not be run.

- **Background:** `docs/daily_log/11_2026/2026-11-20_adopt_ci_cair.md` (this change, local tests),
  `2026-11-20_adopt_cair_droop.md` (common endpoints for S2), `2026-11-20_joint_cair.md` (joint box).
- **Thesis:** `00_daily_log/2026-11-20_ch10_cair_fwdref_opf_runtime.md` in the thesis repository.

## Decision of the author (2026-11-20)

1. **Interface droop is adopted** (as in campaign 0009): `sts_iface_droop_mvar_per_pu=2000.0`,
   `sts_iface_droop_scale=rating`, `sts_iface_droop_deadband_pu=0.01`, `tso_pcc_rebase=droop`.
2. **OFO+ gets the C+I declaration** (`dso_cair_mode=common_individual`), **if it passes the gate below**.
   Otherwise it gets the joint box (`dso_cair_mode=joint_box`).
   - **C+I:** dq = c·g + d.
     - c is one common level per STS along g = S·(up − dn), i.e. all IBGs moving by the same share of their
       range.
     - d is one individual change per interface.
     - The declared set is the largest such set with all 2^(n+1) corners realisable. "Largest" means the
       maximum sum of the logarithms of all half-widths (`controller/joint_cair.py::common_individual_set`).
   - **What the TS-OFO gets:** the box around the C+I set as input bounds, and the facets of the set as soft
     rows (6 normals = 12 half-spaces per STS with three couplers; weight `cair_facet_g_z = 1e6`). The rows
     come from the zonotope code tested on R2/R3 on 2026-11-20.
   - **Joint box:** the largest box with all corners realisable (campaign 0009).
3. **SVR+ reads the common endpoints** (all IBGs at their lower or all at their upper bound) in both modes.
   - So S2 does not depend on the mode. This was checked on the laptop: S2 under `joint_box` and under
     `common_individual` is identical (see the daily log).
   - That is why the S2 MC can start at once.

**Not rerun:** LOC (L2), SVR (S1), OFO (O2) and CEN (M) have no STS-OFO, no capability message and no interface
droop, so they are merged from dip27. R1 (Ch 9) is not rerun either.

Two sets of config settings are used below:

- **CI** = `--config-set dso_cair_mode=common_individual --config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating --config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop`
- **JOINT** = the same with `dso_cair_mode=joint_box`.

In PowerShell:
```powershell
$DROOP = @('--config-set','sts_iface_droop_mvar_per_pu=2000.0','--config-set','sts_iface_droop_scale=rating','--config-set','sts_iface_droop_deadband_pu=0.01','--config-set','tso_pcc_rebase=droop')
$CI    = @('--config-set','dso_cair_mode=common_individual') + $DROOP
$JOINT = @('--config-set','dso_cair_mode=joint_box') + $DROOP
$DIP27 = 'Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\0004_2026-11-12_154150_run_mc_v5rb_dip27'
$PY    = (Get-Command python).Source
```

## Source: the shared checkout, new branch

- **Branch `res/adopt-ci-cair-2026-11-20`.** It builds on `res/adopt-cair-droop-2026-11-20` (dcadbff + common
  endpoints for S2), plus one commit:
  - the zonotope facet machinery (message fields, TSO soft rows, runner shift, records);
  - `common_individual_set` and the mode `common_individual`;
  - tests `tests/test_ci_cair.py` and `tests/test_zonotope_cair.py`;
  - the gate script `docs/daily_log/11_2026/2026-11-20_ci_gate.py`;
  - this handover.
- Under `interval` (the default) nothing changes. Under `joint_box`, O3 is the code of campaign 0009.

**Rules for the checkout:**
- Switch it only when no worker process runs on either host. Check with `tasklist /v | findstr python` on both.
- While anything of this handover runs, nobody changes the checkout. Do not pull, merge, commit or stash.
- The author's untracked files stay as they are.

## Plan

| Phase | Host | Job | Settings | Workers | Tag |
|---|---|---|---|---|---|
| 1 | e5power | MC S2 (independent of the mode) | CI | cores − 2 | `v5rb_adopt_s2` |
| 1 | e5wimi | gate: R2 S2+O3 | CI | 2 | `v5rb_E2_dip27_adopt_ci` |
| 1 | e5wimi | gate: R3 S2+O3 | CI | 2 | `Q4M_dip27_adopt_ci` |
| 1 | e5wimi | gate: R2 O3 | JOINT | 1 | `v5rb_E2_dip27_adopt_joint` |
| 1 | e5wimi | gate: R3 O3 | JOINT | 1 | `Q4M_dip27_adopt_joint` |
| 2 | e5wimi | MC O3, **destination campaign** | CI if the gate passes, else JOINT | cores − 2 | `v5rb_adopt_o3` |
| 2 | e5wimi | only if the gate FAILS: R2 and R3 S2 | JOINT | 2 | `v5rb_E2_dip27_adopt_joint_s2`, `Q4M_dip27_adopt_joint_s2` |
| 3 | e5wimi | merge, top-up, report | as phase 2 | | |

- **Expected wall times:**
  - each gate run 20–40 min over the network drive;
  - each MC 1–2 h (O3 took 16.6 CPU-h in dip27, 107 runs, median 8.3 min; S2 is similar).
- **Do not start two `--new` campaigns at the same moment.** Both write numbered folders into the same `mc`
  folder. Start the second only after the first campaign folder exists. The same holds for the four `run_ref`
  runs in the `ref` folder: start them one after the other, a few seconds apart, each after the previous folder
  exists.
- Workers: physical cores minus 2, and at most one per GB of free RAM. Report the numbers used.

## Steps

1. **Switch the checkout** (e5wimi, after the check above):
   ```bat
   cd /d Z:\Python_Projekte\qOFO
   git switch res/adopt-ci-cair-2026-11-20
   git log -1 --oneline
   ```
   `git status --short` may list only untracked files of the author. If `git switch` refuses, stop and report.
2. **Environment, on BOTH hosts** (`qOFO_clean`, Python 3.12):
   - print the versions of numpy, pandapower, scipy, pandas, cvxpy, clarabel and gurobipy, and compare them with
     the dip27 `run_manifest.json`;
   - `python -c "import cvxpy as cp; print(cp.installed_solvers())"` must list `CLARABEL`;
   - `python -c "import gurobipy as gp; gp.Model(); print('gurobi ok')"`. Never use `--allow-no-gurobi`;
   - if anything is missing, install nothing and report to the author.
3. **Tests** (e5wimi, under 1 min):
   ```bat
   python -m pytest -q tests/test_ci_cair.py tests/test_zonotope_cair.py tests/test_joint_cair.py tests/test_svr_common_endpoints.py tests/test_sts_support_hold.py tests/test_merge_mc_variants.py
   ```
   Expect `49 passed`.
4. **Smoke** (e5wimi, a few minutes, writes a campaign tagged `smoke`):
   ```powershell
   & $PY -m experiments.ch_11_case2_multisystem.mc.run_mc --smoke --variants S2,O3 --jobs 4 @CI
   ```
   Expect the console line `[config-set] {...} for [...]` with all five settings and both variants, and outcomes
   `ok`.
5. **Phase 1, e5power: MC S2** (detached, from `Z:\Python_Projekte\qOFO`, with the variables above defined there):
   ```powershell
   $JOBS = '<workers>'
   Start-Process -FilePath $PY -ArgumentList (@('-u','-m','experiments.ch_11_case2_multisystem.mc.run_mc','--new','--variants','S2','--n','100','--n-o3','100','--buffer','6','--jobs',$JOBS,'--prescreen-from',$DIP27,'--tag','v5rb_adopt_s2','--note','Case-2 MC with the adopted interface, S2 part: S2 reads the common endpoints (independent of dso_cair_mode), C+I settings, interface droop, dip27 episodes (res/adopt-ci-cair-2026-11-20, e5power, shared checkout)') + $CI) -WorkingDirectory (Get-Location) -RedirectStandardOutput results\mc_adopt_s2_console.log -RedirectStandardError results\mc_adopt_s2_console.err -WindowStyle Hidden -PassThru
   ```
6. **Phase 1, e5wimi: the four gate runs** (detached, one after the other):
   ```powershell
   function Start-Ref($scen, $vars, $tag, $set, $note, $jobs) {
     Start-Process -FilePath $PY -ArgumentList (@('-u','-m','experiments.ch_11_case2_multisystem.ref.run_ref','--scenario',$scen,'--variants',$vars,'--minutes','360','--jobs',$jobs,'--tag',$tag,'--note',$note) + $set) -WorkingDirectory (Get-Location) -RedirectStandardOutput "results\ref_$tag.log" -RedirectStandardError "results\ref_$tag.err" -WindowStyle Hidden -PassThru
   }
   Start-Ref 'E2' 'S2,O3' 'v5rb_E2_dip27_adopt_ci' $CI 'R2 with C+I CAIR (S2 common endpoints) + interface droop (res/adopt-ci-cair-2026-11-20, e5wimi)' '2'
   Start-Ref 'P2R_B03B15_L_Q4M' 'S2,O3' 'Q4M_dip27_adopt_ci' $CI 'R3 with C+I CAIR (S2 common endpoints) + interface droop (res/adopt-ci-cair-2026-11-20, e5wimi)' '2'
   Start-Ref 'E2' 'O3' 'v5rb_E2_dip27_adopt_joint' $JOINT 'R2 O3 with joint box + interface droop, reference for the C+I gate (res/adopt-ci-cair-2026-11-20, e5wimi)' '1'
   Start-Ref 'P2R_B03B15_L_Q4M' 'O3' 'Q4M_dip27_adopt_joint' $JOINT 'R3 O3 with joint box + interface droop, reference for the C+I gate (res/adopt-ci-cair-2026-11-20, e5wimi)' '1'
   ```
   Wait a few seconds between the four calls, until the previous run folder exists in
   `results\ch_11_case2_multisystem\ref\`.
7. **Gate** (e5wimi, when the four runs are complete, about 1 min):
   ```powershell
   $REF = 'results\ch_11_case2_multisystem\ref'
   & $PY -X utf8 docs/daily_log/11_2026/2026-11-20_ci_gate.py "$REF\<..._adopt_ci R2 folder>" "$REF\<..._adopt_joint R2 folder>" "$REF\<..._adopt_ci R3 folder>" "$REF\<..._adopt_joint R3 folder>"
   ```
   Criteria (all must hold in R2 and R3, see the script docstring):
   - **G1:** the C+I declaration is present at ≥ 98 % of TS dispatches × STS. A failed C+I solve falls back to
     the joint box, which is safe. The laptop R2 run had 1 fallback in 484.
   - **G2:** the dispatched OFO+ setpoints keep the declared facets: 95th percentile ≤ 1 Mvar, maximum ≤ 5 Mvar.
   - **G3:** interface tracking per STS: C+I ≤ joint box + 1.5 Mvar (median |summed error|).
   - **G4:** TS voltage error: C+I ≤ joint box + 0.05 mpu (e_v RMS over areas).

   The script prints `GATE: PASS` or `GATE: FAIL`. Save its output as `results\ci_gate_2026-11-20.out` and
   report it.
8. **Phase 2, e5wimi: MC O3, the destination campaign**, with `$MODE = $CI` on PASS or `$MODE = $JOINT` on FAIL:
   ```powershell
   $JOBS = '<workers>'
   Start-Process -FilePath $PY -ArgumentList (@('-u','-m','experiments.ch_11_case2_multisystem.mc.run_mc','--new','--variants','O3','--n','100','--n-o3','100','--buffer','6','--jobs',$JOBS,'--prescreen-from',$DIP27,'--tag','v5rb_adopt_o3','--note','Case-2 MC with the adopted interface, O3 part and destination: <C+I | joint box> (gate <PASS | FAIL>) + interface droop, dip27 episodes (res/adopt-ci-cair-2026-11-20, e5wimi, shared checkout)') + $MODE) -WorkingDirectory (Get-Location) -RedirectStandardOutput results\mc_adopt_o3_console.log -RedirectStandardError results\mc_adopt_o3_console.err -WindowStyle Hidden -PassThru
   ```
   **On FAIL only**, also run R2 and R3 for S2 with JOINT, so that every final run of record carries the
   settings it ran with:
   ```powershell
   Start-Ref 'E2' 'S2' 'v5rb_E2_dip27_adopt_joint_s2' $JOINT 'R2 S2 with joint box settings + interface droop (C+I gate FAIL) (res/adopt-ci-cair-2026-11-20, e5wimi)' '1'
   Start-Ref 'P2R_B03B15_L_Q4M' 'S2' 'Q4M_dip27_adopt_joint_s2' $JOINT 'R3 S2 with joint box settings + interface droop (C+I gate FAIL) (res/adopt-ci-cair-2026-11-20, e5wimi)' '1'
   ```
9. **Phase 3, when both MC campaigns are complete** (e5wimi): merge everything into the O3 campaign.
   ```powershell
   $DST = '<the v5rb_adopt_o3 campaign folder>'
   & $PY -m experiments.ch_11_case2_multisystem.mc.merge_mc '<the v5rb_adopt_s2 campaign folder>' $DST --variants S2
   & $PY -m experiments.ch_11_case2_multisystem.mc.merge_mc $DIP27 $DST --variants L2,S1,O2,M
   ```
   - `prescreen_mismatch` in the `merged_from_*.json` files must be empty.
   - **Top up:** run the step-8 MC command again WITHOUT `--new`, with `--variants S2,O3`, `--tag v5rb_adopt_o3`,
     the same `$MODE` and `--jobs` up to all cores. It resumes the destination campaign and runs any S2 or O3
     episode the window now needs.
   - **Report:** `& $PY -m experiments.ch_11_case2_multisystem.mc.run_mc --report --tag v5rb_adopt_o3`.
   - **Stop and report (do not run other variants)** in two cases: the report lists window episodes not yet run
     by all six variants, or the window needs episodes beyond the dip27 buffer. Otherwise L2, S1, O2 or M would
     run with the CAIR and droop settings.
10. **Report to the author:**
    - the gate output and the mode used for the O3 MC;
    - folders of all `run_ref` runs and of both MC campaigns, commit, workers per host, wall times;
    - outcomes per variant and `failures.md`;
    - the `[iface-droop]` console lines (D per STS).

## Not on the servers

- **Evaluation** (27-min warm-up, paired against dip27) is done on the laptop with
  `results\ch_11_case2_multisystem\mc\_jointcair_eval\compare_mc.py`. It is extended to S2 there.
- **Ch 11 (K3, `qOFO_k3`) is not queued:** its figures overlay the declared set on reachable bodies, and the
  bodies do not depend on the declaration. The C+I set at the stored K3 states is a sub-second computation, done
  on the laptop.
