> **SUPERSEDED (2026-11-20, later the same evening): do not run this handover. Use `HANDOVER_adopt_ci_cair.md` on branch `res/adopt-ci-cair-2026-11-20` (C+I CAIR, gated against the joint box).**

# Handover: overnight reruns of SVR+ (S2) and OFO+ (O3) with the adopted interface (joint box + interface droop)

For the Claude Code session on **e5wimi**, written 2026-11-20 on the laptop. That session plans and starts
everything on **e5wimi and e5power** (about 30 workers each), **directly from the shared checkout
`Z:\Python_Projekte\qOFO`**, as for campaign 0009.

- **Background:**
  - `docs/daily_log/11_2026/2026-11-20_adopt_cair_droop.md` (this change, smoke results);
  - `docs/daily_log/11_2026/2026-11-20_joint_cair.md` (joint box design and R2/R3 test).
- **Thesis:** `00_daily_log/2026-11-20_ch10_cair_fwdref_opf_runtime.md` in the thesis repository.

## Decision of the author (2026-11-20)

The Case-2 runs are repeated with two changes to the STS-OFO interface. Both are now adopted.

1. **Interface droop** (as in campaign 0009): `sts_iface_droop_mvar_per_pu=2000.0`, `sts_iface_droop_scale=rating`,
   `sts_iface_droop_deadband_pu=0.01`, `tso_pcc_rebase=droop`.
2. **Joint CAIR** (`dso_cair_mode=joint_box`):
   - OFO+ receives the largest box whose corners are all realisable, instead of one interval per transformer.
   - **New in this commit, SVR+ reads the common endpoints**: the flow changes with all IBGs at their lower or
     all at their upper bound (`q_common_min/max_mvar` in the message).
     - SVR+ moves every coupler along one line between the neutral point and an endpoint, and that line is
       realisable, so SVR+ does not need the joint box.
     - When every IBG column of the sensitivity has one sign (true in all R2 states checked), the endpoints are
       exactly the old interval edges. SVR+ then behaves as in dip27 apart from the droop.
     - Calls where this fails are counted per STS (`_cair_common_mixed_count`).
   - Under `interval` (the default) nothing changes for any variant.

**Variants that are NOT rerun:** LOC (L2), SVR (S1), OFO (O2) and CEN (M). They have no STS-OFO, no capability
message and no interface droop, so they are merged from dip27. R1 (Ch 9, Case 1) is not rerun for the same
reason: the STSs run local q(v) there.

The five config settings are identical in every command below. They are called **ADOPT** here:

```
--config-set dso_cair_mode=joint_box --config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating --config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop
```

## Source: the shared checkout, new branch

- **Branch `res/adopt-cair-droop-2026-11-20`** = `dcadbff` (campaign 0009: droop + joint box) + one commit:
  - common endpoints for S2;
  - tests `tests/test_svr_common_endpoints.py`;
  - smoke script `docs/daily_log/11_2026/2026-11-20_adopt_smoke.py`;
  - this handover and the daily log.
- O3 code paths are unchanged against `dcadbff`. The TS-OFO ignores the new message fields.

**Rules for the checkout:**
- Switch it only when no worker process runs on either host. Check with `tasklist /v | findstr python` on both.
- While any campaign or run of this handover runs, nobody changes the checkout. Do not pull, merge, commit or stash.
- The author's untracked files stay as they are.

## Plan and split

| Host | Job | Workers | Tag | Expected wall time |
|---|---|---|---|---|
| e5wimi | R2 S2+O3 (`--scenario E2`) | 2 | `v5rb_E2_dip27_adopt` | about 20–30 min |
| e5wimi | R3 S2+O3 (`--scenario P2R_B03B15_L_Q4M`) | 2 | `Q4M_dip27_adopt` | about 20–30 min |
| e5wimi | MC O3, **destination campaign** | cores − 2 − 4 | `v5rb_adopt_o3` | about 1–2 h |
| e5power | MC S2 | cores − 2 | `v5rb_adopt_s2` | about 1–2 h |

- Cost reference: O3 took 16.6 CPU-h in dip27 (107 runs, median 8.3 min). Expect S2 to be similar, and both to be
  slower over the network drive.
- **Do not start two `--new` campaigns at the same moment.** Both write numbered folders into the same `mc` folder.
  Start the e5power campaign only after the e5wimi campaign folder exists.
- Workers: physical cores minus 2, and at most one per GB of free RAM. Report the numbers used.

## Steps

1. **Switch the checkout** (e5wimi, after the check above):
   ```bat
   cd /d Z:\Python_Projekte\qOFO
   git switch res/adopt-cair-droop-2026-11-20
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
   python -m pytest -q tests/test_joint_cair.py tests/test_svr_common_endpoints.py tests/test_sts_support_hold.py tests/test_merge_mc_variants.py
   ```
   Expect `35 passed`.
4. **Smoke** (e5wimi, a few minutes, writes a campaign tagged `smoke`):
   ```bat
   python -m experiments.ch_11_case2_multisystem.mc.run_mc --smoke --variants S2,O3 --jobs 4 --config-set dso_cair_mode=joint_box --config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating --config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop
   ```
   Expect the console line `[config-set] {...} for [...]` with all five settings and both variants, and outcomes
   `ok`.
   S2 has not run with the droop before this commit, apart from a 45-min R2 smoke on the laptop (see the daily log).
5. **R2 and R3** (e5wimi, detached, PowerShell from `Z:\Python_Projekte\qOFO`). These are the Ch 10 runs:
   ```powershell
   $ADOPT = @('--config-set','dso_cair_mode=joint_box','--config-set','sts_iface_droop_mvar_per_pu=2000.0','--config-set','sts_iface_droop_scale=rating','--config-set','sts_iface_droop_deadband_pu=0.01','--config-set','tso_pcc_rebase=droop')
   Start-Process -FilePath (Get-Command python).Source -ArgumentList (@('-u','-m','experiments.ch_11_case2_multisystem.ref.run_ref','--scenario','E2','--variants','S2,O3','--minutes','360','--jobs','2','--tag','v5rb_E2_dip27_adopt','--note','R2 with the adopted interface: joint box (S2 reads common endpoints) + interface droop (res/adopt-cair-droop-2026-11-20, e5wimi)') + $ADOPT) -WorkingDirectory (Get-Location) -RedirectStandardOutput results\ref_r2_adopt_console.log -RedirectStandardError results\ref_r2_adopt_console.err -WindowStyle Hidden -PassThru
   Start-Process -FilePath (Get-Command python).Source -ArgumentList (@('-u','-m','experiments.ch_11_case2_multisystem.ref.run_ref','--scenario','P2R_B03B15_L_Q4M','--variants','S2,O3','--minutes','360','--jobs','2','--tag','Q4M_dip27_adopt','--note','R3 with the adopted interface: joint box (S2 reads common endpoints) + interface droop (res/adopt-cair-droop-2026-11-20, e5wimi)') + $ADOPT) -WorkingDirectory (Get-Location) -RedirectStandardOutput results\ref_r3_adopt_console.log -RedirectStandardError results\ref_r3_adopt_console.err -WindowStyle Hidden -PassThru
   ```
6. **MC O3, the destination campaign** (e5wimi, detached):
   ```powershell
   $DIP27 = 'Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\0004_2026-11-12_154150_run_mc_v5rb_dip27'
   $JOBS = '<workers>'
   Start-Process -FilePath (Get-Command python).Source -ArgumentList (@('-u','-m','experiments.ch_11_case2_multisystem.mc.run_mc','--new','--variants','O3','--n','100','--n-o3','100','--buffer','6','--jobs',$JOBS,'--prescreen-from',$DIP27,'--tag','v5rb_adopt_o3','--note','Case-2 MC with the adopted interface, O3 part and destination: joint box + interface droop, dip27 episodes (res/adopt-cair-droop-2026-11-20, e5wimi, shared checkout)') + $ADOPT) -WorkingDirectory (Get-Location) -RedirectStandardOutput results\mc_adopt_o3_console.log -RedirectStandardError results\mc_adopt_o3_console.err -WindowStyle Hidden -PassThru
   ```
   Wait until the folder `results\ch_11_case2_multisystem\mc\<NNNN>_..._run_mc_v5rb_adopt_o3` exists.
7. **MC S2** (e5power, detached, from the same checkout `Z:\Python_Projekte\qOFO`). This is the same command with
   these changes:
   - `--variants S2`;
   - `--tag v5rb_adopt_s2`;
   - note `Case-2 MC with the adopted interface, S2 part: joint box (S2 reads common endpoints) + interface droop, dip27 episodes (res/adopt-cair-droop-2026-11-20, e5power, shared checkout)`;
   - log files `results\mc_adopt_s2_console.log` / `.err`.

   `--n-o3` has no effect without O3, so keep the rest unchanged.
8. **When both MC campaigns are complete** (e5wimi), merge everything into the O3 campaign:
   ```powershell
   $DST = '<the v5rb_adopt_o3 campaign folder>'
   python -m experiments.ch_11_case2_multisystem.mc.merge_mc '<the v5rb_adopt_s2 campaign folder>' $DST --variants S2
   python -m experiments.ch_11_case2_multisystem.mc.merge_mc $DIP27 $DST --variants L2,S1,O2,M
   ```
   - `prescreen_mismatch` in the `merged_from_*.json` files must be empty.
   - **Then top up:** run the step-6 command again WITHOUT `--new`, with `--variants S2,O3`, `--tag v5rb_adopt_o3`,
     the same ADOPT settings and `--jobs` up to all cores. It resumes the destination campaign and runs any S2 or
     O3 episode the window now needs.
   - Run the report: `python -m experiments.ch_11_case2_multisystem.mc.run_mc --report --tag v5rb_adopt_o3`.
   - **Stop and report (do not run other variants)** in two cases: the report lists window episodes not yet run by
     all six variants, or the window needs episodes beyond the dip27 buffer. Otherwise L2, S1, O2 or M would run
     with the ADOPT settings.
9. **Report to the author:**
   - folders of R2, R3 and both MC campaigns, commit, workers per host, wall times;
   - outcomes per variant and `failures.md`;
   - for the R2/R3 runs, the console lines with the D per STS (`[iface-droop]`).

## Not on the servers

- **Evaluation** (27-min warm-up, paired against dip27) is done on the laptop with
  `results\ch_11_case2_multisystem\mc\_jointcair_eval\compare_mc.py`. It is extended to S2 there.
- **Ch 11 (K3, `qOFO_k3`) is not queued:** its figures overlay the declared box on reachable bodies, and the bodies
  do not depend on the declaration. The joint box at the stored K3 states is a 30-ms computation, done on the
  laptop once the author has decided how Ch 11 shows it.
