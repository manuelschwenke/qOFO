"""Audit the plant-OEL rerun: every run must carry the limiter.

    python oel_audit.py PATH [PATH ...] [--pkl]

PATH is a run_ref run folder, a run_mc campaign folder, or a folder holding such
folders.  Per variant run it checks
  * the flag: run_ref ``config_repr.txt`` holds ``plant_gen_oel=True``; run_mc
    campaign README/config_set carries ``plant_gen_oel=True`` (the per-run JSON
    has no config);
  * the console: ``[10.3] OEL/UEL: N machines held on their capability curve``;
  * with --pkl, the records: ``gen_plant_q_held`` non-empty (finished runs only),
    and the minutes held at the OEL / UEL per machine slot.
A run that has not printed its console header yet is listed as "starting".
Exit 1 if any started run lacks the evidence.
"""
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
LINE = re.compile(r"\[10\.3\] OEL/UEL: (\d+) machines held on their capability curve")
pkl = "--pkl" in sys.argv
paths = [Path(p) for p in sys.argv[1:] if not p.startswith("--")]
bad, n_ok, n_start = [], 0, 0


def held_summary(log):
    if not log:
        return "empty log"
    has = sum(1 for r in log if getattr(r, "gen_plant_q_held", None))
    up = dn = 0
    for r in log:
        for arr in (getattr(r, "gen_plant_q_held", None) or {}).values():
            up += int((arr == 1).sum())
            dn += int((arr == -1).sum())
    return f"held-field in {has}/{len(log)} records; machine-steps at OEL {up}, at UEL {dn}"


def check_console(text, where):
    global n_ok, n_start
    m = LINE.search(text)
    if m:
        n_ok += 1
        return int(m.group(1))
    if "[10.3]" in text:              # past the plant set-up without the limiter
        bad.append(f"{where}: no OEL/UEL line")
    else:
        n_start += 1
    return None


def audit_ref(run):
    for vdir in sorted(d for d in run.iterdir() if d.is_dir() and (d / "config_repr.txt").exists()):
        where = f"{run.name}/{vdir.name}"
        cfg = (vdir / "config_repr.txt").read_text(encoding="utf-8", errors="replace")
        if "plant_gen_oel=True" not in cfg:
            bad.append(f"{where}: config_repr without plant_gen_oel=True")
        con = (vdir / "console.log").read_text(encoding="utf-8", errors="replace") if (vdir / "console.log").exists() else ""
        n = check_console(con, where)
        extra = ""
        if pkl and (vdir / "log.pkl").exists():
            with open(vdir / "log.pkl", "rb") as fh:
                log = pickle.load(fh)
            extra = "; " + held_summary(log)
            if not any(getattr(r, "gen_plant_q_held", None) for r in log):
                bad.append(f"{where}: records without gen_plant_q_held")
        print(f"  ref {where}: machines {n}{extra}")


def audit_mc(camp):
    txt = ""
    for f in ("README.md", "run_manifest.json"):
        if (camp / f).exists():
            txt += (camp / f).read_text(encoding="utf-8", errors="replace")
    if "plant_gen_oel" in txt and "plant_gen_oel=True" not in txt and "'plant_gen_oel': True" not in txt \
            and '"plant_gen_oel": true' not in txt:
        bad.append(f"{camp.name}: campaign config_set without plant_gen_oel=True")
    logs = sorted((camp / "logs").glob("*.log")) if (camp / "logs").exists() else []
    machines = {}
    for lf in logs:
        n = check_console(lf.read_text(encoding="utf-8", errors="replace"), f"{camp.name}/{lf.name}")
        machines[n] = machines.get(n, 0) + 1
    extra = ""
    if pkl:
        nh = nn = 0
        for p in sorted((camp / "runs").glob("*.log.pkl")):
            with open(p, "rb") as fh:
                log = pickle.load(fh)
            if any(getattr(r, "gen_plant_q_held", None) for r in log):
                nh += 1
            else:
                nn += 1
                bad.append(f"{camp.name}/{p.name}: records without gen_plant_q_held")
        extra = f"; records with held-field {nh}, without {nn}"
    print(f"  mc {camp.name}: {len(logs)} worker logs, machines per log {machines}{extra}")


for p in paths:
    cands = [p] if (p / "runs").exists() or any((d / "config_repr.txt").exists() for d in p.iterdir() if d.is_dir()) \
        else [d for d in sorted(p.iterdir()) if d.is_dir()]
    for c in cands:
        if "placeholder" in c.name or "_g1off_" in c.name or "_g1host_" in c.name or "_g1base_" in c.name:
            continue                  # gate G1 runs have the limiter OFF by design
        if (c / "runs").exists() or (c / "prescreen").exists():
            audit_mc(c)
        elif any((d / "config_repr.txt").exists() for d in c.iterdir() if d.is_dir()):
            audit_ref(c)
print(f"OEL evidence: {n_ok} runs with the OEL/UEL line, {n_start} still starting, {len(bad)} problems")
for b in bad[:50]:
    print("   PROBLEM", b)
sys.exit(1 if bad else 0)
