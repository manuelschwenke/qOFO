"""Stop every python/cmd process whose working directory lies under ROOT (except the
priority keeper and this script).   python stop_root.py ROOT [--dry]"""
import os
import sys
from pathlib import Path

import psutil

root = str(Path(sys.argv[1]).resolve()).lower()
dry = "--dry" in sys.argv
me = os.getpid()
hit = []
for p in psutil.process_iter(["name", "pid", "cmdline"]):
    try:
        if (p.info["name"] or "").lower() not in ("python.exe", "cmd.exe"):
            continue
        if p.pid == me or not p.cwd().lower().startswith(root):
            continue
        cl = " ".join(p.info["cmdline"] or [])
        if "prio_keeper" in cl:
            continue
        hit.append(p)
        print(p.pid, p.info["name"], cl[:140])
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        continue
if not dry:
    for p in hit:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    print(f"killed {len(hit)}")
