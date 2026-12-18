"""Write the chain-2 launch scripts (K3-SWP2-T maximum deliverable shape, night 2026-11-16/17)."""
from pathlib import Path

Q = Path(r"F:\qOFO_k3\results\ch_12_case3_sts_support\_queue")
OPS = "results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json"
RUNS = [
    ("SP1", "maxbody", "--set maxbody --tap-span 1", 4, range(16, 20), "k3_swp2_maxbody_span1",
     "maximum deliverable shape with the tap travel limited to +/-1 step per coupler"),
    ("SP2", "maxbody", "--set maxbody --tap-span 2", 4, range(20, 24), "k3_swp2_maxbody_span2",
     "maximum deliverable shape with the tap travel limited to +/-2 steps per coupler"),
    ("SP4", "maxbody", "--set maxbody --tap-span 4", 4, range(24, 28), "k3_swp2_maxbody_span4",
     "maximum deliverable shape with the tap travel limited to +/-4 steps per coupler"),
    ("MR", "maxregion", "--set maxbody", 2, range(28, 30), "k3_swp2_maxregion",
     "2-D slices of the maximum deliverable shape (pairs, third held), full tap range"),
    ("MV", "maxbody", "--set maxbody2", 5, range(30, 35), "k3_swp2_maxbody_more",
     "maximum deliverable shape (full tap range) for the other body variants Z2, split_conc, dist_near, dist_far"),
    ("W2M", "maxbody", "--set maxbody --windows W2", 4, range(35, 39), "k3_swp2_maxbody_W2",
     "maximum deliverable shape (full tap range) at window W2"),
    ("W2B", "body", "--set maxbody --windows W2", 1, range(39, 40), "k3_swp2_maxbody_fixed_W2",
     "3-D body at the captured taps at window W2 (reference for W2M)"),
]
for name, prob, extra, jobs, cpus, tag, note in RUNS:
    cl = ",".join(str(c) for c in cpus)
    bat = f"""@echo off
rem K3-SWP2-T chain 2, run {name} (K3 commit 87be542); author 2026-11-16: "explore the space as you wish", up to 24 workers
set MPLBACKEND=Agg
set PYTHONIOENCODING=utf-8
cd /d F:\\qOFO_k3
set L=results\\ch_12_case3_sts_support
echo %date% %time% {name} start >> %L%\\_queue\\k3_swp2_chain2.log
F:\\python_environments\\qOFO_clean\\python.exe -X utf8 -m experiments.ch_12_case3_sts_support._launch_pinned --cpus {cl} experiments.ch_12_case3_sts_support.k3_swp2 --ops {OPS} --problem {prob} {extra} --blocks zero --jobs {jobs} --tag {tag} --note "K3-SWP2-T {name}: {note}; ref / split_conc_T1 / Z0.5 unless stated, zero shift; e5wimi, {jobs} workers (CPUs {cpus.start}-{cpus.stop - 1})" > %L%\\_k3_swp2_chain2_{name}.log 2>&1
echo %date% %time% {name} end exit %errorlevel% >> %L%\\_queue\\k3_swp2_chain2.log
"""
    (Q / f"k3_swp2_chain2_{name}.bat").write_text(bat, encoding="ascii")
    print(name, prob, extra, jobs, cl)
