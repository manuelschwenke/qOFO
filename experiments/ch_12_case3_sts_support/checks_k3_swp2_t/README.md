# Checks and evaluations of K3-SWP2-T (common tap offset, maximum deliverable shape, TS included)

These are the scripts run on 2026-11-15/17 next to the runs of record. They were written in a scratch folder and are kept here so that every check behind a number of Ch 11 can be repeated.
- **How to run:** from `F:\qOFO_k3` with `PYTHONPATH=F:/qOFO_k3`, `MPLBACKEND=Agg` and `F:\python_environments\qOFO_clean\python.exe`.
- **Paths:** they use paths relative to the worktree (`results/ch_12_case3_sts_support/...`).
- **Results:** in the daily logs of `Z:\Python_Projekte\qOFO\docs\daily_log\11_2026\`:
  - `2026-11-15_k3_swp2_tapoff.md`;
  - `2026-11-16_k3_swp2_tapoff_T1.md`;
  - `2026-11-17_k3_swp2_maxshape_night.md`.
- **Outputs:** in `results/ch_12_case3_sts_support/_dev/` (mirrored to Z:).

The numbers quoted in the thesis are not taken from these scripts. They come from `graphics/Ch11/data/2026-11-17_k3_swp2_maxshape/make_tikz_figs.out` in the thesis repository, which reads the runs of record.

## Model checks

| Script | Checks | Output / result |
|---|---|---|
| `probe_taps.py` | tap side and step of the coupler trafo3w in the captured OPs | log 2026-11-15 § 1 |
| `check_tapoff.py` | common offset: taps reach taps0 + s; MV voltage per step; s = 0 equals no offset | log 2026-11-15 § 2 |
| `probe_ybus_tap.py` | a tap change scales exactly Yff by 1/k², Yft and Ytf by 1/k in pandapower's Ybus (fractional taps, W2 included) | log 2026-11-17 § 1 |
| `probe_unequal.py` | flow change per single tap step at one coupler (circulating Q) | log 2026-11-16 § 9 |
| `probe_oltc.py` | the STS controller's OLTC actuators and χ_OLTC | log 2026-11-16 |
| `verify_freetap.py` | free-tap model pinned at (+1, 0, −1) equals the fixed-tap OPF (1e-10 Mvar); continuous optimum ≥ best integer combination on a ±2 grid | log 2026-11-17 § 1 |
| `verify_starts.py`, `prof_freetap.py` | per-start values and runtime of the free-tap multistart | log 2026-11-17 § 1 |
| `test_axes.py`, `test_span.py` | E1 and E2 with free taps; tap span | log 2026-11-17 § 4 |

## TS included (stiff-boundary notice)

| Script | Checks | Output / result |
|---|---|---|
| `fullgrid_check.py` | OPF optima of 14 directions applied to the captured full net (PV machines, distributed slack): flows and the STS band | `_dev/2026-11-16_fullgrid_check/`, log 2026-11-17 § 6.1 |
| `probe_full.py`, `probe_fullsize.py` | index compatibility of the isolated and full nets; size of the full net | log 2026-11-17 § 6 |
| `test_ts_model.py` | TS model: base and model check; pinned taps; ideal vs TS vs true full net | `_dev/2026-11-17_ts_model_test2.out` |
| `debug_ts_free.py`, `debug_ts_pf.py`, `debug_ts_w2.py` | non-converging acceptance and base power flows in the TS model (10 vs 30 iterations) | log 2026-11-17 § 8 |

## Evaluations

| Script | Evaluates | Output |
|---|---|---|
| `dev_report.py`, `dev2_report.py` | dev checks of the common offset | `_dev/2026-11-15_tapoff_dev{1,2}/dev*_report.out` |
| `t1_accept.py`, `t2_accept.py` | acceptance and window summary of runs 0027 / 0028 | `_t1_accept.out`, `_t2_accept.out` |
| `tbody_eval.py` | body volumes at tap offsets (run 0029) | `_tbody_eval.out` |
| `maxbody_eval.py` | volumes of the maximum shape (runs 0030–0039, 0042–0048) | `_maxbody_eval_0030-0032.out` |
| `maxaxes_eval.py` | E2 of all 26 variants with free taps (runs 0046, 0047) | `_maxaxes_table.csv` |
| `make_maxshape_figs.py` | discussion PNGs of 2026-11-17 | `Z:\Python_Projekte\qOFO\docs\daily_log\11_2026\2026-11-17_k3_maxshape_*.png` |

## Launch helpers

`make_chain2.py` and `make_ts_chain.py` wrote the launch scripts in `results/ch_12_case3_sts_support/_queue/` (night 2026-11-16/17).
