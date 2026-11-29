"""Keep the plant-OEL rerun workers at HIGH priority (author 2026-11-28: "take high
priority").  Windows does not pass the HIGH class on to child processes, so the
ProcessPoolExecutor workers start at NORMAL; this loop raises every python process
whose working directory lies under ROOT, every 15 s, until STOP exists.

    python prio_keeper.py ROOT LOG
"""
import sys
import time
from pathlib import Path

import psutil

root = str(Path(sys.argv[1]).resolve()).lower()
log = Path(sys.argv[2])
stop = log.with_suffix(".stop")
seen = set()
last = 0.0
with open(log, "a", encoding="utf-8") as fh:
    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} keeper start, root {root}\n")
    fh.flush()
    while not stop.exists():
        n = 0
        for p in psutil.process_iter(["name", "pid"]):
            try:
                if (p.info["name"] or "").lower() != "python.exe":
                    continue
                if not p.cwd().lower().startswith(root):
                    continue
                n += 1
                if p.nice() != psutil.HIGH_PRIORITY_CLASS:
                    p.nice(psutil.HIGH_PRIORITY_CLASS)
                    if p.pid not in seen:
                        seen.add(p.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                continue
        if time.time() - last > 600:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {n} processes at HIGH "
                     f"({len(seen)} raised so far)\n")
            fh.flush()
            last = time.time()
        time.sleep(15)
    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} keeper stop\n")
