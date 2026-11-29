"""Run the job .bat files of one host in order, holding at most CAP worker slots
(author 2026-11-28: 30 on e5power and 30 on e5wimi).  A job is (name, weight): an MC
campaign weighs its --jobs, a run_ref call 1.  First in, first started: the head job
waits until its weight is free (no overtaking, so the long MC campaigns are never
delayed by short runs).  The cap is re-read from CAPFILE every loop, so it can be
raised while running.  A job whose .exit holds 0 is skipped (restart = same call).

    python slot_runner.py JOBLIST CAPFILE LOG

JOBLIST lines: ``name weight path\\to\\name.bat``.  Starts are 15 s apart (run numbers).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

joblist, capfile, logp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
jobs = []
for ln in joblist.read_text(encoding="utf-8").splitlines():
    if ln.strip() and not ln.startswith("#"):
        name, w, bat = ln.split(None, 2)
        jobs.append((name, int(w), Path(bat)))


def log(msg):
    with open(logp, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def done_ok(bat):
    e = bat.with_suffix(".exit")
    return e.exists() and e.read_text().strip() == "0"


pending = [j for j in jobs if not done_ok(j[2])]
log(f"start: {len(jobs)} jobs, {len(jobs) - len(pending)} already done, cap {capfile.read_text().strip()}")
running = {}
status = {}
while pending or running:
    for name, (proc, w, bat) in list(running.items()):
        rc = proc.poll()
        if rc is not None:
            e = bat.with_suffix(".exit")
            ex = e.read_text().strip() if e.exists() else "?"
            log(f"end   {name} (w {w}) rc {rc} exit {ex}")
            status[name] = {"state": "done", "exit": ex, "end": time.strftime('%H:%M:%S')}
            del running[name]
    try:
        cap = int(capfile.read_text().strip())
    except (OSError, ValueError):
        cap = 30
    used = sum(w for _, w, _ in running.values())
    if pending and pending[0][1] <= cap - used:
        name, w, bat = pending.pop(0)
        bat.with_suffix(".exit").unlink(missing_ok=True)
        proc = subprocess.Popen(["cmd.exe", "/c", str(bat)], cwd=str(bat.parent),
                                creationflags=subprocess.CREATE_NO_WINDOW)
        running[name] = (proc, w, bat)
        status[name] = {"state": "running", "start": time.strftime('%H:%M:%S'), "pid": proc.pid}
        log(f"start {name} (w {w}) pid {proc.pid}; slots {used + w}/{cap}; {len(pending)} waiting")
        (logp.with_suffix(".status.json")).write_text(json.dumps(status, indent=1), encoding="utf-8")
        time.sleep(15)
        continue
    (logp.with_suffix(".status.json")).write_text(json.dumps(status, indent=1), encoding="utf-8")
    time.sleep(20)
log("all jobs ended")
