"""Acceptance and window summary of K3-SWP2-T run T2 (26 variants, c+0.00, s = -6..+6)."""
import csv, json, sys
from collections import Counter
from pathlib import Path
run = Path(sys.argv[1])
r20 = Path("results/ch_12_case3_sts_support/0020_2026-11-13_161830_k3_swp2_k3_swp2_bshift_frontier/cap_frontier")
files = sorted((run / "cap").glob("*.json"))
st = Counter(); walls = []; noacc_adm = []; noacc = Counter(); wide = []; dmax = 0.0; ncmp = 0; mism = []
for f in files:
    d = json.loads(f.read_text("utf-8")); st[d["status"]] += 1; walls.append(d.get("wall_s", 0))
    if d["status"] != "done":
        noacc_adm.append((f.stem, d["status"], d.get("error"))); continue
    b = d["boundary"]
    for r in d["rows"]:
        if r["value"] is None:
            noacc[(b["base_admissible"], b.get("zero_feasible"))] += 1
            if b["base_admissible"]:
                noacc_adm.append((f.stem, f"{r['kind']} T{r['transformer']} {r['sign']:+d}", r["reason"][:80]))
        elif r["spread"] is not None and r["spread"] > 0.05:
            wide.append((f.stem, f"{r['kind']} T{r['transformer']} {r['sign']:+d}", round(r["spread"], 3)))
    if d["tap_offset"] == 0:
        a = json.loads((r20 / f"{d['variant']}__{d['window']}__c+0.00__held.json").read_text("utf-8"))
        A = {(r["kind"], r["sign"], r["j"]): r["value"] for r in a["rows"]}
        for r in d["rows"]:
            x = A.get((r["kind"], r["sign"], r["j"]))
            if (x is None) != (r["value"] is None):
                mism.append((f.stem, r["kind"], r["j"], r["sign"]))
            elif x is not None:
                ncmp += 1; dmax = max(dmax, abs(x - r["value"]))
print(f"tasks: {len(files)} {dict(st)}; wall per task median {sorted(walls)[len(walls)//2]:.0f} s, max {max(walls):.0f} s, sum {sum(walls)/60:.0f} worker-min")
print(f"s = 0 against 0020 (c+0.00): {ncmp} values, max |diff| {dmax:.6f} Mvar, None mismatches {len(mism)} {mism[:5]}")
print(f"no accepted optimum by (base_admissible, zero_feasible): {dict(noacc)}; with admissible base: {len(noacc_adm)}")
for x in noacc_adm[:30]: print("   ", x)
print(f"spread > 0.05 Mvar: {len(wide)} {wide[:12]}")
W = list(csv.DictReader(open(run / "swp2_window.csv", encoding="utf-8")))
fl = lambda r, k: None if r[k] in ("", None) else float(r[k])
def kendall(a, b):
    n = len(a); c = d = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            c += s > 0; d += s < 0
    return (c - d) / (n * (n - 1) / 2)
for w in ("W6", "W2"):
    R = sorted([r for r in W if r["window"] == w], key=lambda r: -fl(r, "W_star") / fl(r, "W0"))
    print(f"\n== {w}: W0 held -> W* at s* (sorted by W*/W0); export held -> at s*; import held -> at s*")
    for r in R:
        e = " EDGE" if r["edge"] == "True" else ""
        print(f"  {r['variant']:14s} W0 {fl(r,'W0'):6.1f} W* {fl(r,'W_star'):6.1f} x{fl(r,'W_star')/fl(r,'W0'):.3f} s*={r['s_star']:>2s}{e:5s} "
              f"exp {fl(r,'exp0'):7.1f}->{fl(r,'exp_star'):7.1f} (x{fl(r,'exp_star')/fl(r,'exp0'):.2f})  imp {fl(r,'imp0'):6.1f}->{fl(r,'imp_star'):6.1f}  "
              f"bind exp* {r['bind_exp_star']} imp* {r['bind_imp_star']}  adm [{r['s_admissible']}]")
    names = [r["variant"] for r in R]
    w0 = [fl(r, "W0") for r in R]; ws = [fl(r, "W_star") for r in R]
    e0 = [-fl(r, "exp0") for r in R]; es = [-fl(r, "exp_star") for r in R]
    print(f"  Kendall tau W0 vs W*: {kendall(w0, ws):.3f};  export held vs export at s*: {kendall(e0, es):.3f}")
    rk = lambda v: {n: i + 1 for i, n in enumerate(sorted(names, key=lambda n: -v[names.index(n)]))}
    a, b = rk(w0), rk(ws)
    moved = sorted(((n, a[n], b[n]) for n in names if abs(a[n] - b[n]) >= 3), key=lambda x: x[2])
    print(f"  window rank moves >= 3 places (held -> s*): {moved}")
