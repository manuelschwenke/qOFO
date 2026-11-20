# Handover: MC test of the interface droop (OFO+ only, dip27 episodes)

For the Claude Code session on **e5wimi**, which runs the campaign **itself, directly from the shared checkout
`Z:\Python_Projekte\qOFO`** (the same checkout the author uses; no separate worktree, no copy). Written 2026-11-20,
revised the same day (first version targeted e5power with a local worktree). Background:
`docs/daily_log/11_2026/2026-11-20_sts_support_hold.md` (R2/R3 tests, design, run list).

## What it is

The dip27 Case-2 ensemble (`results\ch_11_case2_multisystem\mc\0004_2026-11-12_154150_run_mc_v5rb_dip27`, code
`455441f`), re-run for **OFO+ (O3) only**, with exactly one change: the **interface droop** of the STSs,

- `sts_iface_droop_mvar_per_pu = 2000.0` (mean over the STSs),
- `sts_iface_droop_scale = rating` (D per STS proportional to its IBG rating: 1600/1600/3200/1600 Mvar/pu),
- `sts_iface_droop_deadband_pu = 0.01`,
- `tso_pcc_rebase = droop` (the parent adds the droop share in force to its last interface command).

Same episodes (the prescreens of dip27 are copied, `--prescreen-from`), same seeds, noise, events, horizon (180 min),
window rule, `--n 100 --n-o3 100 --buffer 6` as dip27. The other five variants (L2, S1, O2, S2, M) are NOT re-run;
they are merged unchanged from dip27 afterwards (step 7). All overrides are recorded in the campaign parameters
(`config_set`, `prescreen_from`).

## Source: the shared checkout

`Z:\Python_Projekte\qOFO` (= `\\e5server\homefolders$\mschwenke\Python_Projekte\qOFO`), branch
**`res/sts-support-hold-2026-11-20`**, at the commit the author names (`res/mc-droop-2026-11-20` points to the same
commit). It is `455441f` (code of dip27) + the merged droop options (all off by default) + the `run_mc.py` options
`--config-set` and `--prescreen-from`.

- Do not switch branches, pull, merge, commit, stash or modify code in this checkout. **Nobody may change the
  checkout while the campaign runs**: the worker processes import the code from it, also when a broken pool restarts.
- Untracked files of the author in the checkout (`docs\architecture\2026-11-18_ch11_k3_tert\`,
  `docs\daily_log\11_2026\2026-11-19_evaluate_mc_warmup.md`) stay as they are.
- The campaign writes its results directly to `Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\`; no copy
  step is needed. Runs from the network drive are slower than from a local disk (about 3x per the server README);
  accepted by the author for the shared checkout.

Identity check done on the laptop: O3 with every option off on the first two valid dip27 episodes (20261007, 20261008)
reproduces the dip27 run JSONs to floating-point precision (same outcomes and events, metric values within a relative
2e-10; the laptop is not e5power, where dip27 ran).

## Steps (on e5wimi, from `Z:\Python_Projekte\qOFO`)

1. `cd /d Z:\Python_Projekte\qOFO`, then `git log -1 --oneline` must show the commit the author names and
   `git branch --show-current` must show `res/sts-support-hold-2026-11-20`. `git status --short` may list only the
   untracked files named above.
2. Environment `qOFO_clean` (Python 3.12). Print the versions of numpy, pandapower, scipy, pandas, cvxpy, gurobipy and
   compare them with the dip27 `run_manifest.json`; report any difference to the author before launching.
3. Gurobi on e5wimi: `python -c "import gurobipy as gp; gp.Model(); print('gurobi ok')"`. Never run with
   `--allow-no-gurobi`.
4. Tests (1 min): `python -m pytest -q tests/test_sts_support_hold.py tests/test_merge_mc_variants.py`.
5. Smoke test (a few minutes; it writes a campaign tagged `smoke`):
   ```bat
   python -m experiments.ch_11_case2_multisystem.mc.run_mc --smoke --variants O3 --jobs 4 --config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating --config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop
   ```
   Expect the console line `[config-set] {...} for ['O3']` and the run outcomes `ok`.
6. Launch detached (PowerShell, from `Z:\Python_Projekte\qOFO`). Workers: physical cores minus 2, and at most one per
   GB of free RAM; report the number used.
   ```powershell
   $DIP27 = 'Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\0004_2026-11-12_154150_run_mc_v5rb_dip27'
   $JOBS = '<workers>'
   Start-Process -FilePath (Get-Command python).Source -ArgumentList '-u','-m','experiments.ch_11_case2_multisystem.mc.run_mc','--new','--variants','O3','--n','100','--n-o3','100','--buffer','6','--jobs',$JOBS,'--prescreen-from',$DIP27,'--config-set','sts_iface_droop_mvar_per_pu=2000.0','--config-set','sts_iface_droop_scale=rating','--config-set','sts_iface_droop_deadband_pu=0.01','--config-set','tso_pcc_rebase=droop','--tag','v5rb_droop','--note','MC test of the interface droop: dip27 episodes, O3 only, rating-scaled D (mean 2000 Mvar/pu), dead band 0.01 pu, droop-share hand-over (res/sts-support-hold-2026-11-20, e5wimi, shared checkout)' -WorkingDirectory (Get-Location) -RedirectStandardOutput results\mc_droop_console.log -RedirectStandardError results\mc_droop_console.err -WindowStyle Hidden -PassThru
   ```
   Report the PID. Cost: OFO+ took 16.6 CPU-h in dip27 on e5power (107 runs, median 8.3 min, max 19.5 min); expect
   more here because of the network drive.
7. When it is complete, merge the other five variants of dip27 into the new campaign, then run the step-6 command
   again WITHOUT `--new` (it resumes the newest `v5rb_droop` campaign and runs any O3 episode the window now needs),
   then the report:
   ```powershell
   python -m experiments.ch_11_case2_multisystem.mc.merge_mc $DIP27 '<new campaign folder>' --variants L2,S1,O2,S2,M
   python -m experiments.ch_11_case2_multisystem.mc.run_mc --report --tag v5rb_droop
   ```
8. Report: campaign folder, commit, number of O3 runs and their outcomes, `failures.md`, wall time.

## Not on the server

The evaluation with the 27-min warm-up (`evaluate_mc --warmup-min 27`, the thesis numbers) is done afterwards on the
laptop: that version of `evaluate_mc.py` is not on this branch (it is in a stash of the Z: checkout).
