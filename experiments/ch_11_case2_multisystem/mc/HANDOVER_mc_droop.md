# Handover: MC test of the interface droop (OFO+ only, dip27 episodes)

For the Claude Code session on **e5wimi** that launches the campaign on **e5power** (36 free cores) through the remote
terminal, as for K2-SCARCE (`HANDOVER_mc_scarce.md` on branch `res/mc-scarce-2026-11-18`). Written 2026-11-20.
Background: `docs/daily_log/11_2026/2026-11-20_sts_support_hold.md` (R2 tests, design, run list).

## What it is

The dip27 Case-2 ensemble (`results/ch_11_case2_multisystem/mc/0004_2026-11-12_154150_run_mc_v5rb_dip27`, code
`455441f`), re-run for **OFO+ (O3) only**, with exactly one change: the **interface droop** of the STSs,

- `sts_iface_droop_mvar_per_pu = 2000.0` (mean over the STSs),
- `sts_iface_droop_scale = rating` (D per STS proportional to its IBG rating: 1600/1600/3200/1600 Mvar/pu),
- `sts_iface_droop_deadband_pu = 0.01`,
- `tso_pcc_rebase = droop` (the parent adds the droop share in force to its last interface command).

Same episodes (the prescreens of dip27 are copied, `--prescreen-from`), same seeds, noise, events, horizon (180 min),
window rule, `--n 100 --n-o3 100 --buffer 6` as dip27. The other five variants (L2, S1, O2, S2, M) are NOT re-run;
they are merged unchanged from dip27 afterwards (step 7). All overrides are recorded in the campaign parameters
(`config_set`, `prescreen_from`).

## Source

Branch **`res/mc-droop-2026-11-20`** of `\\e5server\homefolders$\mschwenke\Python_Projekte\qOFO`
(= `Z:\Python_Projekte\qOFO`). It is `455441f` (code of dip27) + the merge of `res/sts-support-hold-2026-11-20`
(the droop options, all off by default) + `run_mc.py` options `--config-set` and `--prescreen-from`. Check the head
commit against the one the author names. Do not merge other branches into it, do not modify code.

Identity check done on the laptop before the handover: O3 with every option off on the first two valid dip27
episodes (20261007, 20261008) reproduces the dip27 run JSONs to floating-point precision: same outcomes and event
lists, metric values equal within a relative 2e-10 (the laptop is not e5power). On e5power itself the reproduction
should be exact.

## Steps (on e5power, local disk)

1. Worktree on a local disk:
   ```bat
   git -C \\e5server\homefolders$\mschwenke\Python_Projekte\qOFO worktree add F:\qOFO_runs\qOFO_mc_droop res/mc-droop-2026-11-20
   ```
   `git -C F:\qOFO_runs\qOFO_mc_droop log -1 --oneline` must show the commit the author names; the tree must be clean.
2. Environment: the `qOFO_clean` env that ran dip27 on e5power, unchanged. Print the versions of numpy, pandapower,
   scipy, pandas, cvxpy, gurobipy and compare them with the dip27 `run_manifest.json`.
3. Gurobi: `python -c "import gurobipy as gp; gp.Model(); print('gurobi ok')"`. Never run with `--allow-no-gurobi`.
4. Tests (1 min, from the worktree root): `python -m pytest -q tests/test_sts_support_hold.py tests/test_merge_mc_variants.py`.
5. Smoke test (about 3 min):
   ```bat
   python -m experiments.ch_11_case2_multisystem.mc.run_mc --smoke --variants O3 --jobs 4 --config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating --config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop
   ```
   Expect the console line `[config-set] {...} for ['O3']` and the run outcomes `ok`.
6. Launch detached (PowerShell, from the worktree root). `$DIP27` is the dip27 campaign folder: on e5power
   `F:\qOFO_runs\qOFO_mc_dip27\results\ch_11_case2_multisystem\mc\0004_2026-11-12_154150_run_mc_v5rb_dip27` if it is
   still there, else the copy on the share
   `\\e5server\homefolders$\mschwenke\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\0004_2026-11-12_154150_run_mc_v5rb_dip27`.
   ```powershell
   $DIP27 = '<dip27 campaign folder>'
   Start-Process -FilePath (Get-Command python).Source -ArgumentList '-u','-m','experiments.ch_11_case2_multisystem.mc.run_mc','--new','--variants','O3','--n','100','--n-o3','100','--buffer','6','--jobs','36','--prescreen-from',$DIP27,'--config-set','sts_iface_droop_mvar_per_pu=2000.0','--config-set','sts_iface_droop_scale=rating','--config-set','sts_iface_droop_deadband_pu=0.01','--config-set','tso_pcc_rebase=droop','--tag','v5rb_droop','--note','MC test of the interface droop: dip27 episodes, O3 only, rating-scaled D (mean 2000 Mvar/pu), dead band 0.01 pu, droop-share hand-over (res/mc-droop-2026-11-20)' -WorkingDirectory (Get-Location) -RedirectStandardOutput results\mc_droop_console.log -RedirectStandardError results\mc_droop_console.err -WindowStyle Hidden -PassThru
   ```
   Report the PID. Expected: about 107 O3 runs, 16.6 CPU-h in dip27, i.e. about 40 min on 36 workers.
7. When it is complete, merge the other five variants of dip27 into the new campaign and fill any O3 run the window
   now needs (same command as step 6 without `--new`, which resumes the newest `v5rb_droop` campaign):
   ```powershell
   python -m experiments.ch_11_case2_multisystem.mc.merge_mc $DIP27 '<new campaign folder>' --variants L2,S1,O2,S2,M
   ```
   then step 6 again without `--new`, then `run_mc --report --tag v5rb_droop`.
8. Copy the finished campaign folder to the share under `results\ch_11_case2_multisystem\mc\` at the same name, and
   report: campaign folder, head commit, number of O3 runs and outcomes, failures (`failures.md`), wall time.

## Not on the server

The evaluation with the 27-min warm-up (`evaluate_mc --warmup-min 27`, the thesis numbers) is done afterwards on the
laptop: that version of `evaluate_mc.py` is not on this branch.
