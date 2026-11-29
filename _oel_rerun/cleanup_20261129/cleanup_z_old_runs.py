"""Delete old run records on Z: (author's request 2026-11-29: "delete old results we no longer need, not the second
recent ones"; list confirmed by the author: "Delete, then mirror").

Kept: the OEL rerun (newest), the 11-24 record the thesis cites now (mc/0014, 0016, 0017, 0018), mc/0015 (App D),
ref/_tert, _tert_civ, _tert_oel, all R2/R3 ref runs and _views, mc/0005 (K2-SCARCE, not on the list).
Removed: runs/ of eight old MC campaigns and of step/0002 (each keeps README, config, prescreen, logs, evaluation and
summary tables, plus a RUNS_DELETED_2026-11-29.txt note); whole folders mc/0006, 0008, 0010 (smoke) and
ref/_tert_adopt.

Usage:  python cleanup_z_old_runs.py [--dry-run]
Writes manifest.csv (path, files, bytes, newest mtime) before deleting, and cleanup.log.
Author: Manuel Schwenke / Claude Code (2026-11-29)"""
import csv
import os
import shutil
import stat
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
R = Path(r"Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem")
DRY = "--dry-run" in sys.argv

# (campaign folder, why it can go, where its runs survive)
STRIP = [
    ("mc/0001_2026-11-10_155634_run_mc_v5rb", "v5rb MC (11-10), replaced by dip27, C+I, C+I+V, CEN dip, OEL",
     "432 runs copied into mc/0004 -> 0013 -> 0014 (kept); originals from e5power F:\\qOFO_rerun (not checked)"),
    ("mc/0002_2026-11-09_221649_run_mc_v5nr", "v5nr MC (11-09), old code version",
     "originals from e5power (not checked)"),
    ("mc/0003_2026-10-29_212709_run_mc", "first MC (10-29), old code version", "none known"),
    ("mc/0004_2026-11-12_154150_run_mc_v5rb_dip27", "dip27 MC (11-12), replaced by C+I / C+I+V",
     "432 runs copied into mc/0013 -> 0014 (kept); campaign copy on e5wimi F:\\qOFO_pull_stage"),
    ("mc/0007_2026-11-20_151101_run_mc_v5rb_droop", "droop MC, stopped at 86/106, replaced by mc/0009", "none known"),
    ("mc/0009_2026-11-20_163721_run_mc_v5rb_droop_jointcair", "droop + joint CAIR MC (11-20), replaced by C+I",
     "comparison output kept in mc/_jointcair_eval"),
    ("mc/0011_2026-11-20_215544_run_mc_v5rb_adopt_s2", "C+I SVR+ MC (11-20)",
     "106 runs copied into mc/0013 -> 0014 (kept); campaign copy on e5wimi F:\\qOFO_pull_stage"),
    ("mc/0013_2026-11-20_223408_run_mc_v5rb_adopt_o3", "C+I OFO+ MC (11-20), replaced by mc/0014 (voltage rows)",
     "L2/M/O2/S1/S2 runs copied into mc/0014 (kept); prescreen kept here (App D source comment)"),
    ("step/0002_2026-10-28_193301_run_step", "step study (10-28); ch:case3:step is no longer in the thesis",
     "original save location e5power F:\\qOFO_runs\\qOFO (not checked)"),
]
WHOLE = [
    ("mc/0006_2026-11-20_150054_run_mc_smoke", "smoke test"),
    ("mc/0008_2026-11-20_163119_run_mc_smoke", "smoke test"),
    ("mc/0010_2026-11-20_214740_run_mc_smoke", "smoke test"),
    ("ref/_tert_adopt", "C+I OFO+ reserve-study runs (11-21 morning), replaced the same day by ref/_tert_civ"),
]


def tree_stats(p):
    n = b = 0
    newest = 0.0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            n += 1
            b += st.st_size
            newest = max(newest, st.st_mtime)
    return n, b, newest


def _onexc(func, path, _exc):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def log(msg, fh):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def main():
    targets = []
    for rel, why, copies in STRIP:
        camp = R / rel
        assert camp.is_dir() and (camp / "README.md").is_file(), camp
        runs = camp / "runs"
        assert runs.is_dir(), runs
        targets.append((runs, why, copies, camp))
    for rel, why in WHOLE:
        p = R / rel
        assert p.is_dir(), p
        targets.append((p, why, "", None))
    rows = []
    for p, why, copies, camp in targets:
        n, b, newest = tree_stats(p)
        rows.append((p, n, b, newest, why, copies, camp))
    with open(HERE / ("manifest_dry.csv" if DRY else "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "files", "bytes", "newest", "why", "copies_elsewhere"])
        for p, n, b, newest, why, copies, _c in rows:
            w.writerow([str(p), n, b, time.strftime("%Y-%m-%d %H:%M", time.localtime(newest)), why, copies])
    tot = sum(r[2] for r in rows)
    print(f"{len(rows)} targets, {sum(r[1] for r in rows)} files, {tot / 1e9:.2f} GB")
    if DRY:
        for p, n, b, *_ in rows:
            print(f"  {b / 1e9:6.2f} GB {n:6d} files  {p}")
        return
    with open(HERE / "cleanup.log", "a", encoding="utf-8") as fh:
        log(f"start: {len(rows)} targets, {tot / 1e9:.2f} GB", fh)
        for p, n, b, newest, why, copies, camp in rows:
            t0 = time.time()
            shutil.rmtree(p, onexc=_onexc)
            assert not p.exists(), p
            if camp is not None:
                (camp / "RUNS_DELETED_2026-11-29.txt").write_text(
                    f"runs/ of this campaign ({n} files, {b / 1e9:.2f} GB, newest "
                    f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(newest))}) was deleted on 2026-11-29 at the "
                    f"author's request (old results, not the newest or second-newest record).\n"
                    f"Why: {why}.\nRuns elsewhere: {copies}.\n"
                    f"Kept here: README, config, prescreen, logs, evaluation and summary tables.\n"
                    f"Manifest: e5wimi F:\\qOFO_oel_rerun\\_oel_rerun\\cleanup_20261129\\manifest.csv\n",
                    encoding="utf-8")
            log(f"deleted {p} ({n} files, {b / 1e9:.3f} GB) in {time.time() - t0:.0f} s", fh)
        log("done", fh)


if __name__ == "__main__":
    main()
