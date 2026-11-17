"""K3-SWP2-T body at tap offsets: hull volume, extents, binding shares; union over s."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
run = Path(sys.argv[1])
rows = list(csv.DictReader(open(run / "swp2_body.csv", encoding="utf-8")))
P = defaultdict(list); B = defaultdict(list); NA = defaultdict(int)
for r in rows:
    k = (r["variant"], int(r["tap_offset"]))
    if r["dq1"] in ("", None):
        NA[k] += 1; continue
    P[k].append([float(r["dq1"]), float(r["dq2"]), float(r["dq3"])]); B[k].append(r["binding_class"])
print("volume in (100 Mvar)^3 = convex hull of the support points (as make_tikz_figs.py, run 0019: ref 0.831, Z0.5 0.585)")
for v in sorted({k[0] for k in P}):
    S = sorted(s for (vv, s) in P if vv == v)
    v0 = ConvexHull(np.array(P[(v, 0)])).volume
    print(f"\n== {v}, W6, zero shift")
    print("   s   points  volume  /s=0   T1 [min,max]      T2 [min,max]      T3 [min,max]      sum [min,max]     voltage-bound share")
    for s in S:
        X = np.array(P[(v, s)]); h = ConvexHull(X)
        ext = [(X[:, j].min(), X[:, j].max()) for j in range(3)]
        sm = X.sum(axis=1)
        vb = np.mean(["voltage" in b for b in B[(v, s)]])
        print(f"  {s:+d}  {len(X):4d}/{len(X)+NA[(v, s)]:<4d} {h.volume/1e6:6.3f}  {h.volume/v0:5.2f}   "
              + "  ".join(f"[{a:6.1f},{b:6.1f}]" for a, b in ext) + f"   [{sm.min():6.1f},{sm.max():6.1f}]   {vb:.2f}")
    U = np.vstack([np.array(P[(v, s)]) for s in S])
    hu = ConvexHull(U)
    print(f"  union over s = {S}: volume {hu.volume/1e6:.3f} = {hu.volume/v0:.2f} x s=0  (taps chosen per request; not available at one tap position)")
