"""Acceptance (plan § 4) and window summary of K3-SWP2-T run T1."""
import csv, json, sys
from collections import Counter
from pathlib import Path
run = Path(sys.argv[1])
r20 = Path("results/ch_12_case3_sts_support/0020_2026-11-13_161830_k3_swp2_k3_swp2_bshift_frontier/cap_frontier")
files = sorted((run / "cap").glob("*.json"))
st = Counter(); noacc = []; wide = []; walls = []; dmax = 0.0; ncmp = 0; mism = []
for f in files:
    d = json.loads(f.read_text("utf-8")); st[d["status"]] += 1; walls.append(d.get("wall_s", 0))
    if d["status"] != "done":
        noacc.append((f.stem, d["status"], d.get("error"))); continue
    for r in d["rows"]:
        if r["value"] is None:
            noacc.append((f.stem, f"{r['kind']} T{r['transformer']} {r['sign']:+d}", r["reason"][:90]))
        elif r["spread"] is not None and r["spread"] > 0.05:
            wide.append((f.stem, f"{r['kind']} T{r['transformer']} {r['sign']:+d}", round(r["spread"], 3)))
    if d["tap_offset"] == 0:
        a = json.loads((r20 / f"{d['variant']}__{d['window']}__{d['block']}__held.json").read_text("utf-8"))
        A = {(r["kind"], r["sign"], r["j"]): r["value"] for r in a["rows"]}
        for r in d["rows"]:
            x = A.get((r["kind"], r["sign"], r["j"]))
            if (x is None) != (r["value"] is None):
                mism.append((f.stem, r["kind"], r["j"], r["sign"]))
            elif x is not None:
                ncmp += 1; dmax = max(dmax, abs(x - r["value"]))
print(f"tasks: {len(files)} {dict(st)}; wall per task median {sorted(walls)[len(walls)//2]:.0f} s, max {max(walls):.0f} s, "
      f"sum {sum(walls)/60:.0f} worker-min")
print(f"s = 0 against 0020: {ncmp} values, max |diff| {dmax:.6f} Mvar, None mismatches {len(mism)} {mism[:5]}")
print(f"problems without accepted optimum: {len(noacc)}")
by = Counter((x[0].split('__s')[1], x[1]) for x in noacc)
for x in noacc[:40]:
    print("   ", x)
print(f"spread > 0.05 Mvar: {len(wide)} {wide[:10]}")
print("\n== window (swp2_window.csv): W0 held, W* at s*, re-centred s_c; ratios to c+0.00")
W = list(csv.DictReader(open(run / "swp2_window.csv", encoding="utf-8")))
f = lambda x, n=1: "  -  " if x in ("", None) else f"{float(x):.{n}f}"
for r in W:
    print(f"  {r['variant']:10s} {r['window']} {r['block']}: W0 {f(r['W0'])} (imp {f(r['imp0'])} exp {f(r['exp0'])})  "
          f"W* {f(r['W_star'])} s*={r['s_star']:>2s}{' EDGE' if r['edge']=='True' else ''} (imp {f(r['imp_star'])} exp {f(r['exp_star'])})  "
          f"s_c={r['s_c']:>2s} imp {f(r['imp_c'])} exp {f(r['exp_c'])} | W0/c0 {f(r['W0_over_c0'],3)} W*/c0 {f(r['W_star_over_c0'],3)} "
          f"imp0/c0 {f(r['imp0_over_c0'],3)} exp0/c0 {f(r['exp0_over_c0'],3)} imp_c/c0s0 {f(r['imp_c_over_c0s0'],3)} exp_c/c0s0 {f(r['exp_c_over_c0s0'],3)}  adm [{r['s_admissible']}]")
