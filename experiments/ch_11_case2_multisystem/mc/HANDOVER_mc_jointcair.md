# Handover: MC test of the jointly realisable CAIR (joint box), OFO+ only, dip27 episodes

For the Claude Code session on **e5wimi**. It runs the campaign **itself, directly from the shared checkout
`Z:\Python_Projekte\qOFO`**, as for the interface-droop test (`HANDOVER_mc_droop.md`). Written 2026-11-20 on the
laptop.

- **Background:** `docs/daily_log/11_2026/2026-11-20_joint_cair.md` (design, R2 test, results).
- **Thesis:** `00_daily_log/2026-11-20_ch10_cair_fwdref_opf_runtime.md` in the thesis repository.

## What it is

The dip27 Case-2 ensemble (`results\ch_11_case2_multisystem\mc\0004_2026-11-12_154150_run_mc_v5rb_dip27`, code
`455441f`) is re-run for **OFO+ (O3) only**, with a different capability declaration of the STS controllers.

- **Before (thesis CAIR):** one interval per coupling transformer. Each interval is the projection of the IBG
  headroom box, so a vector of setpoints inside every interval can be unreachable (Ch 10, STS 3 in R2).
- **Now (`dso_cair_mode=joint_box`, `controller/joint_cair.py`):** the largest box around the present flows whose
  2^n corners are all realisable by one IBG change inside the headroom box. "Largest" means maximum volume
  (convex programme, cvxpy/Clarabel, 15–35 ms).
  - It uses the same linear model as CAIR. The TS MIQP is unchanged.

**The author chooses one of two campaigns** when starting this session:

| | Campaign | `--config-set` | `--tag` | Compared with |
|---|---|---|---|---|
| **A** | joint CAIR only | `dso_cair_mode=joint_box` | `v5rb_jointcair` | dip27 (isolates joint CAIR) |
| **B** | interface droop + joint CAIR | `dso_cair_mode=joint_box` + the four droop settings of `HANDOVER_mc_droop.md` | `v5rb_droop_jointcair` | dip27 and the droop campaign |

Campaign B combines two changes. Neither had been tested in closed loop together when this handover was written;
the smoke test of step 5 is the first combined run.

Both campaigns keep everything else as in dip27:
- the same episodes (the dip27 prescreens are copied, `--prescreen-from`);
- the same seeds, noise, events, horizon (180 min) and window rule;
- `--n 100 --n-o3 100 --buffer 6`;
- only O3 is run, and the other five variants are merged from dip27 afterwards (step 7).

**R2 result on the laptop** (OFO+, joint box against the run of record):
- the STS 3 interface offset falls from 13.1 to 2.0 Mvar (median summed error);
- TS ē_v 9.75 → 9.81 mpu;
- the delivered STS support is practically unchanged.

## Source: the shared checkout, new branch

- **Branch:** **`res/joint-cair-mc-2026-11-20`** = `055d911` (the droop-test commit: `455441f` + droop options,
  all off by default + `run_mc --config-set/--prescreen-from`) + one commit with joint CAIR and this handover.
  - It is a descendant of the branch now checked out, `res/sts-support-hold-2026-11-20`.
- **`dso_cair_mode` defaults to `"interval"`**, so with no config-set the code is the dip27 / droop code.
  - Checked on R2 (laptop): `interval` reproduces the run of record to 5e-10 Mvar.
- **The stopped droop campaign can be resumed later from this branch:** same code path with `interval`. Use the
  droop launch command without `--new`.

**Rules for the checkout:**
- **Switch it only after the droop campaign is stopped and no worker process runs.** The workers import the code
  from the checkout.
- **While the new campaign runs, nobody changes the checkout.**
- Do not pull, merge, commit or stash.
- The author's untracked files stay as they are:
  - `docs\architecture\2026-11-18_ch11_k3_tert\`;
  - `docs\daily_log\11_2026\2026-11-19_evaluate_mc_warmup.md`;
  - any others.

## Steps (on e5wimi, from `Z:\Python_Projekte\qOFO`)

1. **Switch the checkout.**
   - First confirm that no `run_mc` process of the droop campaign is left: `tasklist /v | findstr python`. The
     author stops that campaign.
   - Then:
     ```bat
     cd /d Z:\Python_Projekte\qOFO
     git switch res/joint-cair-mc-2026-11-20
     git log -1 --oneline
     ```
   - `git status --short` may list only untracked files of the author. If `git switch` refuses because of local
     changes, stop and report to the author.
2. **Check the environment.**
   - Environment `qOFO_clean` (Python 3.12). Print the versions of numpy, pandapower, scipy, pandas, cvxpy,
     clarabel and gurobipy, and compare them with the dip27 `run_manifest.json`.
   - **New requirement:** `python -c "import cvxpy as cp; print(cp.installed_solvers())"` must list `CLARABEL`.
     Laptop versions: cvxpy 1.8.1, clarabel 0.11.1.
   - If CLARABEL is missing, do not install anything. Report to the author.
3. **Check Gurobi:** `python -c "import gurobipy as gp; gp.Model(); print('gurobi ok')"`. Never run with
   `--allow-no-gurobi`.
4. **Run the tests** (under 1 min):
   ```bat
   python -m pytest -q tests/test_joint_cair.py tests/test_sts_support_hold.py tests/test_merge_mc_variants.py
   ```
   Expect `31 passed`.
5. **Smoke test** (a few minutes; it writes a campaign tagged `smoke`).
   - Campaign A:
     ```bat
     python -m experiments.ch_11_case2_multisystem.mc.run_mc --smoke --variants O3 --jobs 4 --config-set dso_cair_mode=joint_box
     ```
   - Campaign B: add the four droop settings:
     ```bat
     python -m experiments.ch_11_case2_multisystem.mc.run_mc --smoke --variants O3 --jobs 4 --config-set dso_cair_mode=joint_box --config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating --config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop
     ```
   - Expect the console line `[config-set] {...} for ['O3']` with all settings, and the run outcomes `ok`.
6. **Launch detached** (PowerShell, from `Z:\Python_Projekte\qOFO`).
   - Workers: physical cores minus 2, and at most one per GB of free RAM. Report the number used.
   - Campaign A:
     ```powershell
     $DIP27 = 'Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\0004_2026-11-12_154150_run_mc_v5rb_dip27'
     $JOBS = '<workers>'
     Start-Process -FilePath (Get-Command python).Source -ArgumentList '-u','-m','experiments.ch_11_case2_multisystem.mc.run_mc','--new','--variants','O3','--n','100','--n-o3','100','--buffer','6','--jobs',$JOBS,'--prescreen-from',$DIP27,'--config-set','dso_cair_mode=joint_box','--tag','v5rb_jointcair','--note','MC test of the jointly realisable CAIR (joint box, controller/joint_cair.py): dip27 episodes, O3 only, droop off (res/joint-cair-mc-2026-11-20, e5wimi, shared checkout)' -WorkingDirectory (Get-Location) -RedirectStandardOutput results\mc_jointcair_console.log -RedirectStandardError results\mc_jointcair_console.err -WindowStyle Hidden -PassThru
     ```
   - Campaign B: the same command, with these changes:
     - add `'--config-set','sts_iface_droop_mvar_per_pu=2000.0','--config-set','sts_iface_droop_scale=rating','--config-set','sts_iface_droop_deadband_pu=0.01','--config-set','tso_pcc_rebase=droop'`;
     - tag `v5rb_droop_jointcair`;
     - note `MC test of interface droop + joint CAIR: dip27 episodes, O3 only, rating-scaled D (mean 2000 Mvar/pu), dead band 0.01 pu, droop-share hand-over, joint box (res/joint-cair-mc-2026-11-20, e5wimi, shared checkout)`;
     - log files `results\mc_droop_jointcair_console.log` / `.err`.
   - Report the PID.
   - Cost: OFO+ took 16.6 CPU-h in dip27 on e5power (107 runs, median 8.3 min). The joint box adds about 1 CPU-min
     per run. Expect more because of the network drive.
7. **When it is complete:**
   - merge the other five dip27 variants into the new campaign;
   - run the step-6 command again WITHOUT `--new`. It resumes the newest campaign with that tag and runs any O3
     episode the window now needs;
   - run the report.
   ```powershell
   python -m experiments.ch_11_case2_multisystem.mc.merge_mc $DIP27 '<new campaign folder>' --variants L2,S1,O2,S2,M
   python -m experiments.ch_11_case2_multisystem.mc.run_mc --report --tag <v5rb_jointcair | v5rb_droop_jointcair>
   ```
8. **Report:** campaign folder, commit, number of O3 runs and their outcomes, `failures.md`, wall time.

## Not on the server

The evaluation with the 27-min warm-up, paired against dip27 O3, is done afterwards on the laptop with
`results\ch_11_case2_multisystem\mc\_jointcair_eval\compare_mc.py`. It uses `evaluate_mc.py` of `stash@{0}` (the
wu27 version, copied there as `evaluate_mc_wu.py`). It reproduces the dip27 `evaluation_wu27/episodes.csv` exactly
(checked on three episodes).

## Laptop state (for the record)

- A local campaign of A was started on the laptop at 16:16 and stopped by the author (not on the laptop). Its
  partial results stay local and are not used.
- R2 and R3 tests of the joint box: branch `res/joint-cair-2026-11-20` (from `3adc51b`, uncommitted, diff saved with
  the runs).
  - R2: `Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\ref\_r2_joint_cair_20261120\`.
