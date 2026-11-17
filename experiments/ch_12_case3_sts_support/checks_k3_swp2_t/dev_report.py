"""Dev-check report for K3-SWP2-T (plan § 3): check 1 against run 0020, E1 per (block, s), C_tap."""
import csv, json, sys
from pathlib import Path
import numpy as np
dev = Path(sys.argv[1]); r20 = Path("results/ch_12_case3_sts_support/0020_2026-11-13_161830_k3_swp2_k3_swp2_bshift_frontier")
key = lambda r: (r["kind"], r["sign"], r["j"])
print("== check 1: s = 0 against run 0020 (ref, W6, held)")
for blk in ("c-0.02", "c+0.00", "c+0.02"):
    a = json.loads((r20 / "cap_frontier" / f"ref__W6__{blk}__held.json").read_text("utf-8"))
    b = json.loads((dev / "cap" / f"ref__W6__{blk}__held__s+0.json").read_text("utf-8"))
    A = {key(r): r["value"] for r in a["rows"]}; B = {key(r): r["value"] for r in b["rows"]}
    d = [abs(A[k] - B[k]) for k in A if A[k] is not None and B.get(k) is not None]
    miss = [k for k in A if (A[k] is None) != (B.get(k) is None)]
    print(f"  {blk}: {len(d)} values, max |diff| {max(d):.6f} Mvar, None mismatches {miss}, "
          f"q_base diff {np.max(np.abs(np.array(a['q_base'])-np.array(b['q_base']))):.2e}")
print("\n== E1 per (block, s): value [Mvar] against the pre-tap base, binding class, admissibility, dq_tap_offset")
rows = list(csv.DictReader(open(dev / "swp2_capability.csv", encoding="utf-8")))
walls = []
for blk in ("c-0.02", "c+0.00", "c+0.02"):
    print(f"-- {blk}")
    for s in range(-3, 4):
        f = dev / "cap" / f"ref__W6__{blk}__held__s{s:+d}.json"
        d = json.loads(f.read_text("utf-8")); walls.append(d["wall_s"])
        bd = d.get("boundary", {})
        e = {r["sign"]: r for r in d.get("rows", []) if r["kind"] == "E1"}
        def fmt(r):
            if r is None or r["value"] is None: return "   n/a  " + ("" if r is None else r["reason"][:40])
            return f"{r['value']:8.1f} {('+'.join(sorted({b.split(':')[1] if b.startswith('bus') else b.split(':')[0][:4] for b in r['binding']})) or 'none')[:22]:22s} sp {r['spread'] or 0:.3f}"
        print(f"  s={s:+d} {d['status']:5s} imp {fmt(e.get(1))} | exp {fmt(e.get(-1))} | adm {bd.get('base_admissible')!s:5s} "
              f"zf {bd.get('zero_feasible')!s:5s} dq_tap {np.round(bd.get('dq_tap_offset', []), 2)} "
              f"vmon [{bd.get('vm_mon_min_base', 0):.4f},{bd.get('vm_mon_max_base', 0):.4f}] {d['wall_s']:.0f}s")
print(f"\nwall per task: median {np.median(walls):.0f} s, max {max(walls):.0f} s, sum {sum(walls)/60:.1f} worker-min")
print("\n== C_tap (swp2_tapoff.csv)")
T = list(csv.DictReader(open(dev / "swp2_tapoff.csv", encoding="utf-8")))
for r in T:
    f = lambda x: "  -   " if x in ("", None) else f"{float(x):7.3f}"
    g = lambda x: "  n/a  " if x in ("", None) else f"{float(x):7.1f}"
    print(f"  {r['block']} {r['kind']} T{r['transformer'] or '-'} {'+' if r['sign']=='1' else '-'}: held {g(r['held'])} "
          f"C_tap {g(r['C_tap'])} s*={r['s_star']:>2s} ({r['binding_class_star']}) adm {g(r['C_tap_adm'])} s*={r['s_star_adm']:>2s} "
          f"C/held {f(r['over_held'])}  held/c0 {f(r['held_over_c0'])}  C_tap/c0 {f(r['C_tap_over_c0'])}  C_adm/c0 {f(r['C_tap_adm_over_c0'])}  adm s [{r['s_admissible']}]")
