#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_12_case3_sts_support/_launch_pinned.py
====================================================

Launch a K3 entry point with every pool worker pinned to its own logical CPU
(e5wimi: a shared mask over several cores left workers stacked on two cores,
2026-11-11).  The launcher pins itself to the whole list (children inherit
it), then a watcher thread gives each new child process the first CPU of the
list that no live child holds.

    python -X utf8 -m experiments.ch_12_case3_sts_support._launch_pinned \
        --cpus 9,11,13 experiments.ch_12_case3_sts_support.k3_cap --ops ... --jobs 3

The ``__main__`` guard matters: spawn re-imports the main module in every
pool worker.

Author: Manuel Schwenke / Claude Code (2026-11-11)
"""
from __future__ import annotations

import importlib
import sys
import threading
import time
from typing import Dict, List


def _watch(cpus: List[int], stop: threading.Event, period_s: float = 2.0) -> None:
    import psutil
    me = psutil.Process()
    held: Dict[int, int] = {}
    while not stop.is_set():
        try:
            kids = me.children(recursive=True)
        except psutil.Error:
            kids = []
        alive = {k.pid for k in kids}
        for pid in [p for p in held if p not in alive]:
            del held[pid]
        for k in kids:
            if k.pid in held:
                continue
            free = [c for c in cpus if c not in held.values()] or cpus
            try:
                k.cpu_affinity([free[0]])
                held[k.pid] = free[0]
            except psutil.Error:
                pass
        stop.wait(period_s)


def main(argv: List[str]) -> None:
    import psutil
    if len(argv) < 3 or argv[0] != "--cpus":
        raise SystemExit("usage: _launch_pinned --cpus 9,11,... <module> [args ...]")
    cpus = [int(c) for c in argv[1].split(",") if c.strip()]
    psutil.Process().cpu_affinity(cpus)
    print(f"launcher pid {psutil.Process().pid}, cpus {cpus}", flush=True)
    stop = threading.Event()
    threading.Thread(target=_watch, args=(cpus, stop), daemon=True).start()
    try:
        importlib.import_module(argv[2]).main(argv[3:])
    finally:
        stop.set()


if __name__ == "__main__":
    main(sys.argv[1:])
