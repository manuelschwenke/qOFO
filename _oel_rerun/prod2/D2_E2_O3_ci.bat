@echo off
cd /d F:\qOFO_oel_rerun
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
F:\python_environments\qOFO_clean\python.exe -X utf8 -m experiments.ch_11_case2_multisystem.ref.run_ref --scenario E2 --minutes 360 --variants O3 --jobs 1 --config-set dso_cair_mode=common_individual --config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating --config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop --config-set plant_gen_oel=True --tag oel_cair_arms_ci --note "R2 CAIR arm C+I without voltage rows, as ref/0030, plant OEL/UEL, HANDOVER_plant_oel_rerun_2026-11-28 follow-up, res/oel-rerun-2026-11-28 6d334aa, e5wimi" > "F:\qOFO_oel_rerun\_oel_rerun\prod2\D2_E2_O3_ci.console.log" 2>&1
echo %ERRORLEVEL% > "F:\qOFO_oel_rerun\_oel_rerun\prod2\D2_E2_O3_ci.exit"
