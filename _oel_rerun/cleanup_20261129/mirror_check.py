"""Check the mirror of mirror_rest.ps1: for every source|destination pair in mirror_pairs.txt, the same relative file
list with the same sizes, and (--hash) the same SHA-256.
Usage:  python mirror_check.py [--hash]
Author: Manuel Schwenke / Claude Code (2026-11-29)"""
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
HASH = "--hash" in sys.argv


def listing(root):
    out = {}
    for r, _d, files in os.walk(root):
        for f in files:
            p = os.path.join(r, f)
            out[os.path.relpath(p, root)] = os.path.getsize(p)
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


pairs = [l.strip().lstrip("﻿").split("|") for l in open(HERE / "mirror_pairs.txt", encoding="utf-8") if l.strip()]
tot_f = tot_b = bad = 0
for src, dst in pairs:
    a, b = listing(src), listing(dst)
    ok = a == b
    if ok and HASH:
        ok = all(sha(os.path.join(src, k)) == sha(os.path.join(dst, k)) for k in a)
    tot_f += len(a)
    tot_b += sum(a.values())
    if not ok:
        bad += 1
        miss = sorted(set(a) - set(b))[:5]
        diff = sorted(k for k in set(a) & set(b) if a[k] != b[k])[:5]
        print(f"MISMATCH {dst}: {len(a)} vs {len(b)} files; missing {miss}; size differs {diff}")
print(f"{len(pairs)} pairs, {tot_f} files, {tot_b / 1e9:.3f} GB, mismatches {bad}" + (" (SHA-256 checked)" if HASH else ""))
