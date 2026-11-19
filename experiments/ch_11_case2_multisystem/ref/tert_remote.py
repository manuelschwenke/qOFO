#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments/ch_11_case2_multisystem/ref/tert_remote.py
======================================================

K3-TERT runs on e5power from a folder of their own (author 2026-11-19: "run on e5power, and take 30 cores
there"). A copy of the K3 branch's ``k3_remote.py`` with three changes:

* ``K3_ROOT`` is ``F:\\qOFO_runs\\qOFO_tert``, a git clone of e5power's ``F:\\qOFO_runs\\qOFO_mc_dip27`` (the Ch 10
  MC code 455441f, the base of this branch), brought to this checkout's commit by a git bundle; e5power's other
  clones are never written;
* the run folders are those of ``run_ref`` (``results/ch_11_case2_multisystem/ref``);
* ``launch`` starts the module directly; the K3-TERT queue (``k3_tert_queue``) pins its own runs.

Subcommands (``python -X utf8 -m experiments.ch_11_case2_multisystem.ref.tert_remote ...``):

    sync                     K3_ROOT at this checkout's HEAD (commit first)
    push-run <dir>           copy a folder below results/ to the same path there
    reserve                  make e5power's next run number at least this host's
    launch --tag T --cpus 6-35 -- <module> [args]
                             detached on e5power, log in results/ch_11_case2_multisystem/ref/_remote/T.log
                             (--cpus is recorded only; give it to the module if it pins)
    status --tag T           done / running / dead, and the tail of the log
    pull <dir> [--run]       bring a folder back (--run: a thesis run; records the host)
    exec -- <args>           ``python -X utf8 <args>`` in K3_ROOT, waits

The transport is ``ch_9_6_full_procedure`` (``push``, ``pull_dir``, ``ps``,
``shard``) with its ``REMOTE_ROOT`` pointed at ``K3_ROOT``.

Author: Manuel Schwenke / Claude Code (2026-11-11, K3-TERT copy 2026-11-19)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

from experiments.ch_09_parameter_selection import ch_9_6_full_procedure as P

K3_ROOT = r"F:\qOFO_runs\qOFO_tert"
SHARED_ROOT = r"F:\qOFO_runs\qOFO_mc_dip27"
TRANSFER = r"F:\qOFO_runs\_transfer_tert"
ROOT = P.ROOT
EXP_REL = Path("results") / "ch_11_case2_multisystem" / "ref"
REMOTE_DIR = ROOT / EXP_REL / "_remote"
RUN_RE = re.compile(r"^(\d{4})_\d{4}-\d{2}-\d{2}_\d{6}_.+$")

P.REMOTE_ROOT = K3_ROOT          # push / pull_dir / remote_path / shard script
P.RUN = REMOTE_DIR               # driver.log and the pull staging folder
REMOTE_DIR.mkdir(parents=True, exist_ok=True)

q = P._q


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-c", "safe.directory=*", "-C", str(ROOT), *args],
                                   text=True, encoding="utf-8").strip()


def _rgit(repo: str, args: str) -> str:
    """PowerShell (remote side): git in ``repo``; stderr merged; a failure throws."""
    return (f"$o = & git -c safe.directory=* -C {q(repo)} {args} 2>&1 | ForEach-Object {{ \"$_\" }}; "
            f"if ($LASTEXITCODE -ne 0) {{ throw ('git {args.split()[0]} failed: ' + ($o -join ' | ')) }}; $o")


def _remote(*lines: str, timeout: float = 1800.0) -> str:
    """PowerShell lines run on e5power; an error there fails the call."""
    body = "; ".join(lines)
    return P.ps(f"Invoke-Command -ComputerName {P.REMOTE} -ErrorAction Stop -ScriptBlock {{ "
                f"$ErrorActionPreference = 'Continue'; {body} }}", timeout=timeout)


def _last(out: str) -> str:
    rows = [r.strip() for r in out.splitlines() if r.strip()]
    return rows[-1] if rows else ""


# -----------------------------------------------------------------------------
#  Code
# -----------------------------------------------------------------------------

def remote_head() -> Optional[str]:
    out = _remote(f"if (Test-Path {q(K3_ROOT + chr(92) + '.git')}) "
                  f"{{ {_rgit(K3_ROOT, 'rev-parse HEAD')} }} else {{ 'NONE' }}")
    h = _last(out)
    return None if h == "NONE" else h


def sync() -> str:
    """K3_ROOT at this checkout's HEAD; returns the commit."""
    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if _git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("tracked changes in this checkout: commit them first")
    loose = [n for n in _git("ls-files", "--others", "--exclude-standard").splitlines()
             if n.endswith(".py") and not n.startswith(("docs/", "results/"))]
    if loose:
        raise SystemExit(f"untracked Python files would be missing on {P.REMOTE}: {loose[:6]}")
    have = remote_head()
    if have == head:
        P.log(f"{P.REMOTE}: {K3_ROOT} already at {head[:9]}")
        return head
    if have is None:
        base = _last(_remote(_rgit(SHARED_ROOT, "rev-parse HEAD")))
    else:
        base = have
    if subprocess.call(["git", "-c", "safe.directory=*", "-C", str(ROOT), "merge-base",
                        "--is-ancestor", base, head]) != 0:
        raise SystemExit(f"{base[:9]} on {P.REMOTE} is not an ancestor of {head[:9]}")
    stage = REMOTE_DIR / "_transfer"
    stage.mkdir(parents=True, exist_ok=True)
    bundle = stage / f"k3_{head[:9]}.bundle"
    _git("bundle", "create", str(bundle), branch, f"^{base}")
    rb = TRANSFER + "\\" + bundle.name
    P.push(bundle, rb)
    steps = []
    if have is None:
        parent = str(Path(K3_ROOT).parent)
        steps.append(_rgit(parent, f"clone --no-checkout {q(SHARED_ROOT)} {q(K3_ROOT)}"))
    steps += [_rgit(K3_ROOT, f"fetch {q(rb)} {branch}"),
              _rgit(K3_ROOT, f"checkout -f -B {branch} {head}"),
              _rgit(K3_ROOT, "status --porcelain --untracked-files=no"),
              "'DIRTY ' + @($o | Where-Object { $_ }).Count",
              _rgit(K3_ROOT, "rev-parse HEAD"),
              "'HEAD ' + ($o -join '')",
              f"Remove-Item {q(rb)} -Force"]
    out = _remote(*steps)
    got = [r.split() for r in out.splitlines() if r.startswith(("HEAD ", "DIRTY "))]
    state = {k: v for k, v in got}
    if state.get("HEAD") != head or state.get("DIRTY") != "0":
        raise RuntimeError(f"{K3_ROOT} on {P.REMOTE} is not a clean {head[:9]}:\n{out[-1500:]}")
    bundle.unlink(missing_ok=True)
    P.log(f"{P.REMOTE}: {K3_ROOT} at {head[:9]} ({branch}; from {base[:9]}"
          f"{', new clone of ' + SHARED_ROOT if have is None else ''})")
    return head


# -----------------------------------------------------------------------------
#  Folders
# -----------------------------------------------------------------------------

def _rel_results(d: Path) -> Path:
    d = (ROOT / d).resolve() if not Path(d).is_absolute() else Path(d).resolve()
    rel = d.relative_to(ROOT.resolve())
    if rel.parts[0] != "results":
        raise SystemExit(f"{d} is not below {ROOT / 'results'}")
    return rel


def push_run(d: Path) -> None:
    """Copy a folder below results/ to the same path in K3_ROOT (zipped)."""
    rel = _rel_results(d)
    stage = REMOTE_DIR / "_transfer"
    stage.mkdir(parents=True, exist_ok=True)
    zbase = stage / f"push_{rel.name}"
    z = Path(shutil.make_archive(str(zbase), "zip", root_dir=ROOT / rel))
    rz = TRANSFER + "\\" + z.name
    P.push(z, rz)
    dest = K3_ROOT + "\\" + str(rel)
    out = _remote(f"New-Item -ItemType Directory -Force -Path {q(dest)} | Out-Null",
                  f"Expand-Archive -Path {q(rz)} -DestinationPath {q(dest)} -Force",
                  f"Remove-Item {q(rz)} -Force",
                  f"(Get-ChildItem {q(dest)} -Recurse -File | Measure-Object).Count")
    z.unlink(missing_ok=True)
    n_loc = sum(1 for p in (ROOT / rel).rglob("*") if p.is_file())
    if int(_last(out)) < n_loc:
        raise RuntimeError(f"push-run {rel}: {_last(out)} files there, {n_loc} here")
    P.log(f"{P.REMOTE}: {rel} pushed ({n_loc} files)")


def _names_here() -> List[str]:
    out = []
    for base in (ROOT / EXP_REL, ROOT / "_local_archive" / EXP_REL):
        if base.is_dir():
            out += [p.name for p in base.iterdir() if p.is_dir() and RUN_RE.match(p.name)]
    return out


def _names_there() -> List[str]:
    out = _remote(f"$d = {q(K3_ROOT + chr(92) + str(EXP_REL))}",
                  "if (Test-Path $d) { Get-ChildItem $d -Directory | ForEach-Object { $_.Name } }")
    return [r.strip() for r in out.splitlines() if RUN_RE.match(r.strip())]


def reserve() -> int:
    """e5power's next run number made at least this host's next one: an
    empty folder of this host's highest number is created there."""
    here, there = _names_here(), _names_there()
    n_here = max((int(RUN_RE.match(n).group(1)) for n in here), default=0)
    n_there = max((int(RUN_RE.match(n).group(1)) for n in there), default=0)
    if n_there < n_here:
        top = max(here, key=lambda n: int(RUN_RE.match(n).group(1)))
        d = K3_ROOT + "\\" + str(EXP_REL / top)
        _remote(f"New-Item -ItemType Directory -Force -Path {q(d)} | Out-Null",
                f"Set-Content -Path {q(d + chr(92) + 'NUMBER_TAKEN.txt')} -Encoding utf8 "
                f"-Value {q('The number is taken on e5wimi by this run; empty here (k3_remote reserve).')}")
        P.log(f"{P.REMOTE}: empty {top} created (the number is taken on this host)")
    nxt = max(n_here, n_there) + 1
    P.log(f"next K3 run number on {P.REMOTE}: {nxt:04d}")
    return nxt


# -----------------------------------------------------------------------------
#  Runs
# -----------------------------------------------------------------------------

def _cpus(spec: str) -> str:
    out: List[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return ",".join(str(c) for c in out)


def _paths(tag: str):
    return (REMOTE_DIR / f"{tag}.spec.json", REMOTE_DIR / f"{tag}.log",
            REMOTE_DIR / f"{tag}.done.json", REMOTE_DIR / f"{tag}.pid")


def status(tag: str, tail: int = 8) -> str:
    sp, log, done, _ = _paths(tag)
    out = _remote(f"$done = {q(P.remote_path(done))}; $log = {q(P.remote_path(log))}",
                  "if (Test-Path $done) { 'STATE DONE ' + (Get-Content $done -Raw) } else { "
                  "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { "
                  f"$_.CommandLine -like {q('*' + tag + '.spec.json*')} }}; "
                  "if ($p) { 'STATE ALIVE' } else { 'STATE DEAD' } }",
                  f"if (Test-Path $log) {{ Get-Content $log -Tail {int(tail)} }}")
    return out


def launch(tag: str, cpus: str, argv: Sequence[str]) -> None:
    """Start ``python -X utf8 -m _launch_pinned --cpus <cpus> <argv>`` on
    e5power through a detached shard (``ch_9_6_full_procedure shard``)."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        raise SystemExit("tag: letters, digits, _ . - only")
    head = _git("rev-parse", "HEAD")
    if remote_head() != head:
        raise SystemExit(f"{K3_ROOT} is not at this checkout's HEAD {head[:9]}: run sync first")
    st = status(tag, tail=0)
    if "STATE DONE" in st or "STATE ALIVE" in st:
        raise SystemExit(f"tag {tag} exists on {P.REMOTE} ({_last(st)}); pick another tag")
    sp, log, done, pid = _paths(tag)
    full = list(argv)   # K3-TERT: the module pins its own runs (k3_tert_queue --cpus)
    sp.write_text(json.dumps({"argv": full, "log": P.rel(log), "done": P.rel(done),
                              "pid": P.rel(pid), "commit": head,
                              "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}, indent=1), "utf-8")
    P.push(sp, P.remote_path(sp))
    script_r = K3_ROOT + r"\experiments\ch_09_parameter_selection\ch_9_6_full_procedure.py"
    cmd = f'"{P.REMOTE_PY}" -u -X utf8 "{script_r}" shard "{P.remote_path(sp)}"'
    out = P.ps(f"$r = Invoke-CimMethod -ComputerName {P.REMOTE} -ClassName Win32_Process "
               f"-MethodName Create -Arguments @{{ CommandLine = {q(cmd)}; "
               f"CurrentDirectory = {q(K3_ROOT)} }}; \"$($r.ReturnValue) $($r.ProcessId)\"").strip()
    rv, _, rpid = out.partition(" ")
    if rv != "0":
        raise RuntimeError(f"Win32_Process.Create on {P.REMOTE} returned {out}")
    P.log(f"{P.REMOTE}: {tag} launched, shard pid {rpid}, commit {head[:9]}: {' '.join(full)}")


def pull(d: Path, run: bool) -> Path:
    rel = _rel_results(d)
    local = ROOT / rel
    if run:
        m = RUN_RE.match(rel.name)
        clash = [n for n in _names_here() if m and n != rel.name
                 and int(RUN_RE.match(n).group(1)) == int(m.group(1))]
        if clash:
            P.log(f"WARNING: number {m.group(1)} is taken here by {clash} as well")
    n = P.pull_dir(K3_ROOT + "\\" + str(rel), local, overwrite=True)
    P.log(f"{P.REMOTE}: {rel} pulled ({n} files)")
    if run:
        from experiments.thesis_runs import annotate_run
        host = {"host": P.REMOTE, "remote_root": K3_ROOT, "remote_head": remote_head(),
                "local_head": _git("rev-parse", "HEAD"),
                "code": "a clone of e5power's qOFO_res brought to the run's commit by a git "
                        "bundle (k3_remote.sync); the run manifest records that commit",
                "pulled": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "by": P.rel(Path(__file__))}
        (local / "remote_host.json").write_text(json.dumps(host, indent=1), "utf-8")
        annotate_run(local, by=Path(__file__), outputs={
            "remote_host.json": f"simulated on {P.REMOTE}, pulled back to this host"})
    return local


def exec_remote(argv: Sequence[str], timeout: float = 1800.0) -> str:
    """``python -X utf8 <argv>`` in K3_ROOT on e5power, waiting for it."""
    args = " ".join(q(a) for a in argv)
    return _remote(f"Set-Location {q(K3_ROOT)}",
                   f"$o = & {q(P.REMOTE_PY)} -X utf8 {args} 2>&1 | ForEach-Object {{ \"$_\" }}",
                   "$o", "'EXIT ' + $LASTEXITCODE", timeout=timeout)


def main(argv: Optional[Sequence[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="k3_remote", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync")
    p = sub.add_parser("push-run")
    p.add_argument("dir", type=Path)
    sub.add_parser("reserve")
    p = sub.add_parser("launch")
    p.add_argument("--tag", required=True)
    p.add_argument("--cpus", required=True, help="e.g. 6-35")
    p = sub.add_parser("status")
    p.add_argument("--tag", required=True)
    p.add_argument("--tail", type=int, default=8)
    p = sub.add_parser("pull")
    p.add_argument("dir", type=Path)
    p.add_argument("--run", action="store_true")
    sub.add_parser("exec")
    a = ap.parse_args(argv)
    if a.cmd == "sync":
        sync()
    elif a.cmd == "push-run":
        push_run(a.dir)
    elif a.cmd == "reserve":
        reserve()
    elif a.cmd == "launch":
        if not rest:
            ap.error("launch: give the module and its arguments after --")
        launch(a.tag, a.cpus, rest)
    elif a.cmd == "status":
        print(status(a.tag, a.tail))
    elif a.cmd == "pull":
        print(pull(a.dir, a.run))
    elif a.cmd == "exec":
        print(exec_remote(rest))


if __name__ == "__main__":
    main()
