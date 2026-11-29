"""Write the .bat files of the eight follow-up runs of the plant OEL/UEL rerun (author 2026-11-29: "Yes, run them"):
numbers of the thesis that were still from runs without the limiter.

  D1  TERT_K2 OFO (O2) at g_res = 0, noise seed 20261027    (App C.4.7 "119 min", K2 baseline of the vmin fall;
      record ref/_tert/0005)
  D2  R2 OFO+ (O3), CAIR arm C+I without voltage rows       (tab:case3:cair_arms row "C+I"; record ref/0030)
  D3-D8  SVR+ (S2) gain test, R2 (E2) and R3 (P2R_B03B15_L_Q4M) at T_RVR = 300 / 180 / 117.647 s
      (Ch 10 Sec. 10.1; records ref/0039-0044)

Flags as the record runs (run_manifest.json of each), plus --config-set plant_gen_oel=True; code
res/oel-rerun-2026-11-28 (6d334aa code, worktree F:/qOFO_oel_rerun). One core each.
    python mkjobs2.py
Author: Manuel Schwenke / Claude Code (2026-11-29)"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = r"F:\qOFO_oel_rerun"
PY = r"F:\python_environments\qOFO_clean\python.exe"
REF = "-m experiments.ch_11_case2_multisystem.ref.run_ref"
DROOP = ("--config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating "
         "--config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop")
CI = "--config-set dso_cair_mode=common_individual " + DROOP
OEL = "--config-set plant_gen_oel=True"
NOTE = "HANDOVER_plant_oel_rerun_2026-11-28 follow-up, res/oel-rerun-2026-11-28 6d334aa, e5wimi"

jobs = {
    "D1_TERT_K2_g0_O2": (f"--scenario TERT_K2 --variants O2 --jobs 1 --noise-seed 20261027 --config-set tso_g_res_sg=0 {OEL}"
                         f" --tag tert_oel_TERT_K2_g0_O2_n20261027", "Ch 11 reserve study OFO K2 g0, as ref/_tert/0005"),
    "D2_E2_O3_ci": (f"--scenario E2 --minutes 360 --variants O3 --jobs 1 {CI} {OEL} --tag oel_cair_arms_ci",
                    "R2 CAIR arm C+I without voltage rows, as ref/0030"),
}
for sc, lab in (("E2", "E2"), ("P2R_B03B15_L_Q4M", "Q4M")):
    for t, tl in (("300", "300"), ("180", "180"), ("117.647", "117")):
        jobs[f"D_{lab}_S2_trvr{tl}"] = (
            f"--scenario {sc} --minutes 360 --variants S2 --jobs 1 {CI} --config-set svr_t_rvr_s={t} {OEL}"
            f" --tag oel_{lab}_svrp_gain_trvr{tl}", f"SVR+ classical-gain test T_RVR={t} s, as ref/0039-0044")

for name, (args, what) in jobs.items():
    log = HERE / f"{name}.console.log"
    ext = HERE / f"{name}.exit"
    bat = (f"@echo off\r\ncd /d {ROOT}\r\nset PYTHONUTF8=1\r\nset OPENBLAS_NUM_THREADS=1\r\nset OMP_NUM_THREADS=1\r\n"
           f"set MKL_NUM_THREADS=1\r\n"
           f'{PY} -X utf8 {REF} {args} --note "{what}, plant OEL/UEL, {NOTE}" > "{log}" 2>&1\r\n'
           f'echo %ERRORLEVEL% > "{ext}"\r\n')
    (HERE / f"{name}.bat").write_bytes(bat.encode("ascii"))
    print(name)
