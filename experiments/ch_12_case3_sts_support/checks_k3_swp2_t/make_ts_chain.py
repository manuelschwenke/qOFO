"""Launch scripts for the TS-included Layer A runs (K3 commit 0837683), night 2026-11-17."""
from pathlib import Path

Q = Path(r"F:\qOFO_k3\results\ch_12_case3_sts_support\_queue")
OPS = "results/ch_12_case3_sts_support/0004_2026-11-11_165227_k3_ops_v5rb/ops.json"
HEAD = """@echo off
rem K3-SWP2-T, Layer A with the transmission system included (--boundary ts), ref, K3 commit 0837683
rem author 2026-11-16: "explore the space as you wish", up to 24 workers in total
set MPLBACKEND=Agg
set PYTHONIOENCODING=utf-8
cd /d F:\\qOFO_k3
set L=results\\ch_12_case3_sts_support
"""
STAGES = {
    "TSA": ("16,17,18,19", 4, [
        ("TSC", "cap", "", "k3_swp2_ts_cap", "E1-E3 at the captured taps with the TS included (W6, W2)"),
        ("TSB", "body", "", "k3_swp2_ts_body", "3-D body at the captured taps with the TS included (W6)"),
        ("TSMC", "maxbody_common", "", "k3_swp2_ts_maxbody_common",
         "3-D body with a common free tap offset, TS included (W6)"),
    ]),
    "TSB": ("20,21,22,23", 4, [
        ("TSM", "maxbody", "", "k3_swp2_ts_maxbody", "maximum deliverable shape (individual free taps), TS included (W6)"),
    ]),
}
for chain, (cpus, jobs, stages) in STAGES.items():
    lines = [HEAD]
    for name, prob, extra, tag, note in stages:
        lines.append(f"echo %date% %time% {name} start >> %L%\\_queue\\k3_swp2_ts.log\n")
        lines.append(f"F:\\python_environments\\qOFO_clean\\python.exe -X utf8 -m experiments.ch_12_case3_sts_support._launch_pinned "
                     f"--cpus {cpus} experiments.ch_12_case3_sts_support.k3_swp2 --ops {OPS} --problem {prob} --set ts "
                     f"--boundary ts --blocks zero --jobs {jobs} --tag {tag} --note \"K3-SWP2-T {name}: {note}; ref, zero shift; "
                     f"TS machines as ideal sources; e5wimi, {jobs} workers (CPUs {cpus})\" > %L%\\_k3_swp2_ts_{name}.log 2>&1\n")
        lines.append(f"echo %date% %time% {name} end exit %errorlevel% >> %L%\\_queue\\k3_swp2_ts.log\n")
    (Q / f"k3_swp2_ts_{chain}.bat").write_text("".join(lines), encoding="ascii")
    print(chain, [s[0] for s in stages])
