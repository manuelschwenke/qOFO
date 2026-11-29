"""Write one .bat per job of the plant-OEL rerun (gates and production), so that every
launch is a plain detached cmd with its own console log and exit file.

    python mkjobs.py gates|e5wimi|e5power ROOT OUTDIR

ROOT is the clone on the target host (F:\\qOFO_oel_rerun on e5wimi,
F:\\qOFO_runs\\qOFO_oel_rerun on e5power).  Flag sets as in the handover; every
production command passes plant_gen_oel=True explicitly.
"""
import sys
from pathlib import Path

which, root, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
outdir.mkdir(parents=True, exist_ok=True)

PY = r"F:\python_environments\qOFO_clean\python.exe"
DROOP = ("--config-set sts_iface_droop_mvar_per_pu=2000.0 --config-set sts_iface_droop_scale=rating "
         "--config-set sts_iface_droop_deadband_pu=0.01 --config-set tso_pcc_rebase=droop")
CI = "--config-set dso_cair_mode=common_individual " + DROOP
CIV = CI + " --config-set dso_cair_voltage_rows=True"
OFF = "--config-set plant_gen_oel=False"
OEL = "--config-set plant_gen_oel=True"
REF = "-m experiments.ch_11_case2_multisystem.ref.run_ref"
MC = "-m experiments.ch_11_case2_multisystem.mc.run_mc"
QUEUE = "-m experiments.ch_11_case2_multisystem.ref.k3_tert_queue"
HO = "HANDOVER_plant_oel_rerun_2026-11-28"
BR = "res/oel-rerun-2026-11-28"
COMMIT = sys.argv[4] if len(sys.argv) > 4 else "6d334aa"

def CS(flags):
    return " ".join(x for x in flags.split() if x != "--config-set")


jobs = []
if which == "gates":
    g = rf"{root}\_oel_rerun\gates"
    pre = r"Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\0014_2026-11-21_102532_run_mc_v5rb_adopt_civ_o3"
    note = f"{HO}, {BR} {COMMIT}, e5wimi"
    UC6 = "--config-set unit_commitment_window_s=21600.0"   # 60-min pieces: commitment of the 6-h run
    mcx = f"--n 2 --n-o3 2 --no-top-up --also-seeds 20261084 --prescreen-from {pre}"
    jobs = [
        ("g2_E2_L2", f"{REF} --scenario E2 --minutes 360 --variants L2 --jobs 1 {OEL} --tag g2_oel_E2_L2 --note \"G2 limiter ON smoke, {note}\""),
        ("g1mc_plain", rf"{root}\_oel_rerun\gate_mc.py {g}\mc2_plain {pre} 12 20261007,20261008,20261084 L2,S1,O2,M plant_gen_oel=False"),
        ("g1mc_s2", rf"{root}\_oel_rerun\gate_mc.py {g}\mc2_s2 {pre} 3 20261007,20261008,20261084 S2 " + CS(CI) + " plant_gen_oel=False"),
        ("g1mc_o3", rf"{root}\_oel_rerun\gate_mc.py {g}\mc2_o3 {pre} 3 20261007,20261008,20261084 O3 " + CS(CIV) + " plant_gen_oel=False"),
        ("g1_E2_plain", f"{REF} --scenario E2 --minutes 60 --variants L2,S1,O2 --jobs 3 {OFF} {UC6} --tag g1off_E2_60_plain --note \"G1 limiter OFF regression, {note}\""),
        ("g1_E2_S2", f"{REF} --scenario E2 --minutes 60 --variants S2 --jobs 1 {CI} {OFF} {UC6} --tag g1off_E2_60_S2 --note \"G1 limiter OFF regression, {note}\""),
        ("g1_E2_O3", f"{REF} --scenario E2 --minutes 60 --variants O3 --jobs 1 {CIV} {OFF} {UC6} --tag g1off_E2_60_O3 --note \"G1 limiter OFF regression, {note}\""),
        ("g1_E2_M", f"{REF} --scenario E2 --minutes 60 --variants M --jobs 1 {OFF} {UC6} --tag g1off_E2_60_M --note \"G1 limiter OFF regression, {note}\""),
        ("g1_TERT_K3_O2", f"{REF} --scenario TERT_K3 --minutes 60 --variants O2 --jobs 1 {OFF} {UC6} --tag g1off_TERT_K3_60_O2 --note \"G1 limiter OFF regression, {note}\""),
    ]
elif which == "e5wimi":
    note = f"plant OEL/UEL rerun, {HO}, {BR} {COMMIT}, e5wimi"
    pre14 = r"Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\mc\0014_2026-11-21_102532_run_mc_v5rb_adopt_civ_o3"
    mcx = f"--n 108 --n-o3 108 --no-top-up --prescreen-from {pre14}"
    jobs = [
        ("mc_S1", f"{MC} --new --variants S1 {mcx} --jobs 14 {OEL} --tag mc_oel_S1 --note \"MC SVR, {note}\"", 14),
        ("mc_M", f"{MC} --new --variants M {mcx} --jobs 13 {OEL} --tag mc_oel_M --note \"MC CEN, {note}\"", 13),
    ]
    FL = {"L2": "", "S1": "", "O2": "", "S2": CI, "O3": CIV, "M": ""}
    SC = {"E2": "E2", "Q4M": "P2R_B03B15_L_Q4M"}
    ARMS = {"interval": "--config-set dso_cair_mode=interval " + DROOP,
            "zonotope": "--config-set dso_cair_mode=zonotope " + DROOP,
            "opf_ci": "--config-set dso_cair_mode=opf_ci --config-set opf_cair_accept=True " + DROOP,
            "joint": "--config-set dso_cair_mode=joint_box " + DROOP}

    def a(stag, v):
        return (f"A_{stag}_{v}", f"{REF} --scenario {SC[stag]} --minutes 360 --variants {v} --jobs 1 {FL[v]} {OEL} "
                f"--tag oel_{stag}_{v} --note \"{'R2' if stag == 'E2' else 'R3'}, {note}\"", 1)

    def arm(k):
        return (f"A3_{k}", f"{REF} --scenario E2 --minutes 360 --variants O3 --jobs 1 {ARMS[k]} {OEL} "
                f"--tag oel_cair_arms_{k} --note \"R2 CAIR arm {k}, {note}\"", 1)
    jobs += [a("E2", "S1"), a("Q4M", "S1"), a("E2", "M"), a("Q4M", "M"), a("E2", "L2"), a("Q4M", "L2"),
             a("E2", "O2"), a("Q4M", "O2"), arm("opf_ci"), a("E2", "S2"), a("Q4M", "S2"), a("E2", "O3"),
             a("Q4M", "O3"), arm("joint"), arm("interval"), arm("zonotope")]
    # C2: Ch 11 reserve study under OFO: the four table rows at g = 0 and the sweeps of App C.4.7
    c2 = [(s, g) for s in ("TERT_K2", "E2", "TERT_K1", "TERT_K3") for g in (100, 300, 1000, 3000)]
    c2 = [("TERT_K1", 0), ("TERT_K3", 0), ("TERT_U1", 0), ("TERT_U4", 0)] + c2
    for s, g in c2:
        jobs.append((f"C2_{s}_g{g}_O2", f"{REF} --scenario {s} --variants O2 --jobs 1 --noise-seed 20261027 "
                     f"--config-set tso_g_res_sg={g} {OEL} --tag tert_oel_{s}_g{g}_O2_n20261027 "
                     f"--note \"Ch 11 reserve study OFO, {note}\"", 1))
elif which == "e5power":
    note = f"plant OEL/UEL rerun, {HO}, {BR} {COMMIT}, e5power"
    pre14 = r"F:\qOFO_runs\qOFO_civ\results\ch_11_case2_multisystem\mc\0014_2026-11-21_102532_run_mc_v5rb_adopt_civ_o3"
    pre18 = r"F:\qOFO_runs\qOFO_ifacelog\results\ch_11_case2_multisystem\mc\0018_2026-11-24_231113_run_mc_v5rb_ifacelog_o3"
    mcx = f"--n 108 --n-o3 108 --no-top-up --prescreen-from {pre14}"
    jobs = [
        ("mc_L2O2", f"{MC} --new --variants L2,O2 {mcx} --jobs 20 {OEL} --tag mc_oel_L2O2 --note \"MC LOC and OFO, {note}\"", 20),
        ("mc_S2", f"{MC} --new --variants S2 {mcx} --jobs 10 {CI} {OEL} --tag mc_oel_S2 --note \"MC SVR+, {note}\"", 10),
        ("mc_O3", f"{MC} --new --variants O3 --n 108 --n-o3 300 --no-top-up --prescreen-from {pre18} --jobs 10 "
                  f"{CIV} {OEL} --tag mc_oel_O3 --note \"MC OFO+ to 300 valid (prescreens of mc/0018), {note}\"", 10),
    ]
    jl = Path(root) / "experiments/ch_11_case2_multisystem/ref/k3_tert_jobs_2026-11-20_adopt.txt"
    for ln in jl.read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        s, v, g, n = ln.split()
        jobs.append((f"C1_{s}_g{g}_{v}_n{n}", f"{REF} --scenario {s} --variants {v} --jobs 1 --noise-seed {n} "
                     f"--config-set tso_g_res_sg={g} {CIV} {OEL} --tag tert_oel_{s}_g{g}_{v}_n{n} "
                     f"--note \"Ch 11 reserve study OFO+, {note}\"", 1))
else:
    raise SystemExit(f"unknown job set {which}")

names = []
weights = []
for job in jobs:
    name, args = job[0], job[1]
    weights.append(job[2] if len(job) > 2 else 1)
    log = outdir / f"{name}.console.log"
    bat = outdir / f"{name}.bat"
    bat.write_text(
        "@echo off\r\n"
        f"cd /d {root}\r\n"
        "set PYTHONUTF8=1\r\n"
        f"{PY} -X utf8 {args} > \"{log}\" 2>&1\r\n"
        f"echo %ERRORLEVEL% > \"{outdir / (name + '.exit')}\"\r\n",
        encoding="ascii", newline="")
    names.append(name)
(outdir / "joblist.txt").write_text(
    "".join(f"{n} {w} {outdir / (n + '.bat')}\n" for n, w in zip(names, weights)), encoding="utf-8")
print(f"{len(names)} jobs, {sum(weights)} slot-weights listed in {outdir / 'joblist.txt'}")
