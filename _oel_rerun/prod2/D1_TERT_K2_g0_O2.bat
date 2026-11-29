@echo off
cd /d F:\qOFO_oel_rerun
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
F:\python_environments\qOFO_clean\python.exe -X utf8 -m experiments.ch_11_case2_multisystem.ref.run_ref --scenario TERT_K2 --variants O2 --jobs 1 --noise-seed 20261027 --config-set tso_g_res_sg=0 --config-set plant_gen_oel=True --tag tert_oel_TERT_K2_g0_O2_n20261027 --note "Ch 11 reserve study OFO K2 g0, as ref/_tert/0005, plant OEL/UEL, HANDOVER_plant_oel_rerun_2026-11-28 follow-up, res/oel-rerun-2026-11-28 6d334aa, e5wimi" > "F:\qOFO_oel_rerun\_oel_rerun\prod2\D1_TERT_K2_g0_O2.console.log" 2>&1
echo %ERRORLEVEL% > "F:\qOFO_oel_rerun\_oel_rerun\prod2\D1_TERT_K2_g0_O2.exit"
