#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_11_case2_multisystem/ref/k3_tert_queue.py
========================================================

K3-TERT job queue for e5power (author 2026-11-19: "run on e5power, and take 30 cores there"): runs ``run_ref``
invocations, at most one per CPU of ``--cpus``, each pinned to its own CPU. The ``run_ref`` parent is pinned right
after it starts, before it creates its single pool worker, so the worker inherits the one-CPU mask (Windows passes
the affinity to child processes). When a run ends, its CPU takes the next job.

Job file: one job per line, ``scenario variant g_res noise_seed``; ``#`` starts a comment. Each job becomes::

    python -X utf8 -m experiments.ch_11_case2_multisystem.ref.run_ref --scenario S --variants V --jobs 1
        --noise-seed N --config-set tso_g_res_sg=G --tag tert_q_S_gG_V_nN --note ...

with its console in ``results/ch_11_case2_multisystem/ref/_queue/<tag>.log``.

Usage::

    python -X utf8 -m experiments.ch_11_case2_multisystem.ref.k3_tert_queue --jobs FILE --cpus 6-35 [--note TEXT]
        [--config-set KEY=VALUE ...] [--tag-prefix P] [--stagger S]

2026-11-20: ``--config-set`` items go to every job after ``tso_g_res_sg`` (the rerun with the adopted interface
passes the C+I CAIR and interface-droop settings), ``--tag-prefix`` replaces ``tert_q``, and ``--stagger`` pauses
between starts so that the run folders get distinct numbers.

Author: Manuel Schwenke / Claude Code (2026-11-19)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
QDIR = ROOT / "results" / "ch_11_case2_multisystem" / "ref" / "_queue"


def _cpus(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def _jobs(path: Path) -> List[Tuple[str, str, float, int]]:
    jobs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        s, v, g, n = line.split()
        jobs.append((s, v, float(g), int(n)))
    return jobs


def _log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import psutil
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--jobs", required=True, type=Path)
    ap.add_argument("--cpus", required=True)
    ap.add_argument("--note", default="K3-TERT queue on e5power (author 2026-11-19)")
    # 2026-11-20 (rerun with the adopted interface): further run_ref --config-set items for every job, a tag
    # prefix of their own, and a pause between starts so that run folders get distinct numbers.
    ap.add_argument("--config-set", action="append", default=[], metavar="KEY=VALUE",
                    help="passed to every run_ref call, after tso_g_res_sg (repeatable)")
    ap.add_argument("--tag-prefix", default="tert_q")
    ap.add_argument("--stagger", type=float, default=0.0, help="seconds between two starts")
    a = ap.parse_args(argv)
    extra = [x for item in a.config_set for x in ("--config-set", item)]
    jobs = _jobs(a.jobs if a.jobs.is_absolute() else ROOT / a.jobs)
    cpus = _cpus(a.cpus)
    QDIR.mkdir(parents=True, exist_ok=True)
    _log(f"{len(jobs)} jobs on cpus {cpus}")
    free = list(cpus)
    running: Dict[int, Tuple[subprocess.Popen, str, int, float]] = {}
    pending = list(jobs)
    failed: List[str] = []
    while pending or running:
        while pending and free:
            s, v, g, n = pending.pop(0)
            tag = f"{a.tag_prefix}_{s}_g{int(g)}_{v}_n{n}"
            cpu = free.pop(0)
            logf = (QDIR / f"{tag}.log").open("w", encoding="utf-8")
            cmd = [sys.executable, "-X", "utf8", "-m", "experiments.ch_11_case2_multisystem.ref.run_ref",
                   "--scenario", s, "--variants", v, "--jobs", "1", "--noise-seed", str(n),
                   "--config-set", f"tso_g_res_sg={g}", *extra,
                   "--tag", tag, "--note", f"{a.note}; g_res={g}, seed {n}"]
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
            try:
                psutil.Process(p.pid).cpu_affinity([cpu])
            except psutil.Error as e:
                _log(f"WARNING: could not pin {tag} to cpu {cpu}: {e}")
            running[p.pid] = (p, tag, cpu, time.time())
            _log(f"start {tag} on cpu {cpu} (pid {p.pid}); {len(pending)} pending")
            if a.stagger > 0.0 and pending and free:
                time.sleep(a.stagger)
        time.sleep(5.0)
        for pid in list(running):
            p, tag, cpu, t0 = running[pid]
            rc = p.poll()
            if rc is None:
                # keep any late child on the same CPU (the pool worker inherits it; this is a safeguard)
                try:
                    for k in psutil.Process(pid).children(recursive=True):
                        if k.cpu_affinity() != [cpu]:
                            k.cpu_affinity([cpu])
                except psutil.Error:
                    pass
                continue
            del running[pid]
            free.append(cpu)
            _log(f"end {tag} exit {rc} after {(time.time() - t0) / 60:.1f} min")
            if rc != 0:
                failed.append(tag)
    _log(f"all done; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
