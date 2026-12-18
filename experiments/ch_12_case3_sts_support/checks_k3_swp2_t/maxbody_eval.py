"""Maximum deliverable shape: hull volumes (continuous taps, whole steps) against the fixed-tap body; axes."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
runs = [Path(a) for a in sys.argv[1:]]
fixed = {}
for run in runs:
    f = run / "swp2_body.csv"
    if f.exists():
        P = defaultdict(list)
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("tap_offset", "") not in ("", "0") or r["dq1"] == "":
                continue
            P[r["variant"]].append([float(r["dq1"]), float(r["dq2"]), float(r["dq3"])])
        for v, X in P.items():
            fixed[v] = np.array(X)
# reference bodies of run 0019 (fixed taps, W6)
r19 = Path("results/ch_12_case3_sts_support/0019_2026-11-13_144931_k3_swp2_k3_swp2_body/swp2_body.csv")
if r19.exists():
    P = defaultdict(list)
    for r in csv.DictReader(open(r19, encoding="utf-8")):
        if r["dq1"] != "":
            P[r["variant"]].append([float(r["dq1"]), float(r["dq2"]), float(r["dq3"])])
    for v, X in P.items():
        fixed.setdefault(v, np.array(X))
M = defaultdict(list); MI = defaultdict(list); T = defaultdict(list); NA = defaultdict(int); NAI = defaultdict(int); EDGE = defaultdict(int)
axes = []
for run in runs:
    f = run / "swp2_maxbody.csv"
    if f.exists():
        for r in csv.DictReader(open(f, encoding="utf-8")):
            k = (r["variant"], r["mode"])
            if r["dq1"] == "":
                NA[k] += 1; continue
            M[k].append([float(r["dq1"]), float(r["dq2"]), float(r["dq3"])])
            t = [float(r[f"tap_s{j}"]) for j in (1, 2, 3)]
            T[k].append(t)
            EDGE[k] += any(abs(abs(x) - 13) < 0.05 for x in t)
            if r["dq1_int"] == "":
                NAI[k] += 1
            else:
                MI[k].append([float(r["dq1_int"]), float(r["dq2_int"]), float(r["dq3_int"])])
    fa = run / "swp2_maxbody_axes.csv"
    if fa.exists():
        axes += list(csv.DictReader(open(fa, encoding="utf-8")))
vol = lambda X: ConvexHull(np.asarray(X)).volume / 1e6
print("volume (100 Mvar)^3, convex hull of the support points; 192 directions")
for v in sorted({k[0] for k in M}):
    v0 = vol(fixed[v]) if v in fixed else None
    s0 = f"{v0:.3f}" if v0 else "n/a"
    print(f"\n== {v}: fixed captured taps {s0}")
    for mode in ("common", "individual"):
        k = (v, mode)
        if k not in M:
            continue
        vc, vi = vol(M[k]), (vol(MI[k]) if len(MI[k]) > 4 else None)
        X = np.array(M[k]); Tm = np.array(T[k])
        print(f"  {mode:10s} continuous {vc:.3f} (x{vc / v0:.2f})" if v0 else f"  {mode:10s} continuous {vc:.3f}", end="")
        print(f"   whole steps {vi:.3f} (x{vi / v0:.2f}, {vi / vc:.3f} of continuous)" if vi and v0 else f"   whole steps {vi}", end="")
        print(f"   n/a {NA[k]}/{NAI[k]}; directions with a tap at +/-13: {EDGE[k]}/{len(X)}")
        print(f"     extents T1 [{X[:,0].min():.0f},{X[:,0].max():.0f}] T2 [{X[:,1].min():.0f},{X[:,1].max():.0f}] "
              f"T3 [{X[:,2].min():.0f},{X[:,2].max():.0f}] sum [{X.sum(1).min():.0f},{X.sum(1).max():.0f}]; "
              f"tap offsets used: s1 [{Tm[:,0].min():.1f},{Tm[:,0].max():.1f}] s2 [{Tm[:,1].min():.1f},{Tm[:,1].max():.1f}] s3 [{Tm[:,2].min():.1f},{Tm[:,2].max():.1f}]")
    if v in fixed:
        F = fixed[v]
        print(f"     fixed extents T1 [{F[:,0].min():.0f},{F[:,0].max():.0f}] T2 [{F[:,1].min():.0f},{F[:,1].max():.0f}] "
              f"T3 [{F[:,2].min():.0f},{F[:,2].max():.0f}] sum [{F.sum(1).min():.0f},{F.sum(1).max():.0f}]")
if axes:
    print("\n== E1 / E2 with free taps (others held at the pre-tap flows for E2); value continuous | whole steps [Mvar]")
    for r in sorted(axes, key=lambda r: (r["variant"], r["mode"], r["kind"], r["transformer"], r["sign"])):
        f = lambda x: "   n/a" if x in ("", None) else f"{float(x):7.1f}"
        print(f"  {r['variant']:14s} {r['mode']:10s} {r['kind']} T{r['transformer'] or '-'} {'+' if r['sign'] == '1' else '-'}: "
              f"{f(r['value'])} | {f(r['value_int'])}  taps ({r['tap_s1'][:5]}, {r['tap_s2'][:5]}, {r['tap_s3'][:5]}) "
              f"int ({r['tap_int1']}, {r['tap_int2']}, {r['tap_int3']})  {r['binding_class']}")
