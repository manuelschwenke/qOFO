# 2026-11-19 — evaluate_mc: optional warm-up (--warmup-min)

**Why:** thesis Ch 10, panel (c) of fig:case3:mc. With G3 off line, the highest area-2 voltage under OFO+ (1.080 p.u.)
and SVR+ (1.078) occurs in minutes 1–3 of episode 20261063, before any event. A start-up rise of the area-2 maximum
appears in 5 episodes under OFO+ and 34 under SVR+ (>10 mpu), smaller under LOC/SVR, almost none under OFO. The
author asked for an evaluation without the start-up.

**Change** (`experiments/ch_11_case2_multisystem/mc/evaluate_mc.py`, not committed):
- `--warmup-min N` (default 0 = unchanged behaviour). With N > 0 every run with metrics is rescored from its
  `runs/<seed>_<variant>.log.pkl` without the records with `time_s < 60 N` (`_rescore_task`: `mc2.area_metrics`,
  `sts_metrics`, `interface_metrics`, as `run_mc._variant`; references 1.03 p.u., STS band 0.92/1.08 from the campaign
  config). `_log_task` (U_Q, U_Q^IBG, recruited flow) uses the same cut (`_cut`, pool initializer `_set_warmup`).
  Events are kept as recorded; the code asserts that all lie after the warm-up (none before 30 min by construction).
  Output into `<campaign>/evaluation_wu<N>/`; `summary.json` gets `warmup_min`.
- Check: with warm-up 0 the rescoring reproduces the metrics of the run json exactly (max |diff| 0.0, four runs).

**Run:** `evaluate_mc <0004_..._dip27> --jobs 8 --warmup-min 15` → `evaluation_wu15/`, log `evaluate_mc_wu15.out`.
Window, failures and draws unchanged.

**Result (15 min):** headline medians/P95 of e_v move by ≤ 0.5 mpu. 9 of 60 paired decisions change:
- lost: area-1 pilot NI (OFO+ vs SVR, OFO+ vs SVR+, OFO vs SVR; median +1.6 to +1.8 mpu, upper 2.2–2.4 > 1.0),
  area-1 t_out superiority (same three pairs; median 0 after the warm-up);
- gained: OFO+ vs OFO worst bus area 3; SVR+ vs SVR worst bus and t_out area 2.
- The G3-off area-2 maximum stays higher with access: OFO+ 1.066 vs OFO 1.057 p.u. (SVR+ 1.069).

Thesis side: `graphics/Ch10/data/2026-11-19_case3_mc_dip27_wu15/` (setup script `../setup_2026-11-19_mc_dip27_wu15.py`).
Thesis text not changed yet (author decision pending).

**Later the same day:** author chose 27 min (slowest mean error settles after 24 min; 9 TS dispatches).
`evaluate_mc ... --warmup-min 27` → `evaluation_wu27/` (log `evaluate_mc_wu27.out`). Against 15 min no paired
decision changes. The thesis uses wu27.
