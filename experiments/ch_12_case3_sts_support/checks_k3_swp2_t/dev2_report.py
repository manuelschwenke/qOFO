"""Dev check 2 (K3-SWP2-T): E1 +/- and E3 T2 -/E2 T2 - against s = -3..+10; where does the export level off?"""
import json, sys
from pathlib import Path
import numpy as np
dev = Path(sys.argv[1])
BAND = (1.01, 1.05)   # coupler relay band 1.03 +/- 0.02 (MV side)
def short(b):
    out = set()
    for x in b or []:
        out.add(x.split(":")[1] if x.startswith("bus") else ("ibg" if x.startswith("ibg") else x[:5]))
    return "+".join(sorted(out)) or "none"
res = {}
for blk in ("c-0.02", "c+0.00", "c+0.02"):
    print(f"-- {blk}   (E1 import | E1 export | E2 T2 export | zero-request MV voltages | in relay band | adm)")
    for s in range(-3, 11):
        f = dev / "cap" / f"ref__W6__{blk}__held__s{s:+d}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text("utf-8")); bd = d.get("boundary", {})
        R = {(r["kind"], r["sign"], r["transformer"]): r for r in d.get("rows", [])}
        def v(k):
            r = R.get(k)
            return (None, "") if r is None or r["value"] is None else (r["value"], short(r["binding"]))
        imp, exp_, e2 = v(("E1", 1, None)), v(("E1", -1, None)), v(("E2", -1, 2))
        mv = bd.get("vm_mv_offset", [])
        inb = all(BAND[0] <= x <= BAND[1] for x in mv) if mv else None
        res[(blk, s)] = dict(imp=imp[0], exp=exp_[0], e2=e2[0], inb=inb, adm=bd.get("base_admissible"))
        fm = lambda t: "    n/a              " if t[0] is None else f"{t[0]:8.1f} {t[1][:12]:12s}"
        print(f"  s={s:+3d} {fm(imp)} | {fm(exp_)} | {fm(e2)} | MV {np.round(mv, 3)} | band {inb!s:5s} | adm {bd.get('base_admissible')!s:5s} "
              f"vmon [{bd.get('vm_mon_min_base', 0):.3f},{bd.get('vm_mon_max_base', 0):.3f}]")
def best(blk, key, sign, S):
    c = [(res[(blk, s)][key], s) for s in S if (blk, s) in res and res[(blk, s)][key] is not None]
    return max(c, key=lambda x: sign * x[0]) if c else (None, None)
print("\n== C_tap under three choices of S (E1), ratio to c+0.00 under the same rule")
rules = {"S = -3..+3": lambda blk: range(-3, 4),
         "S = -3..+10": lambda blk: range(-3, 11),
         "S = relay band (+ s=0)": lambda blk: [s for s in range(-3, 11) if (blk, s) in res and (res[(blk, s)]["inb"] or s == 0)]}
for name, S in rules.items():
    print(f"  {name}")
    for key, sign in (("imp", 1), ("exp", -1), ("e2", -1)):
        c0 = best("c+0.00", key, sign, S("c+0.00"))
        for blk in ("c-0.02", "c+0.00", "c+0.02"):
            c = best(blk, key, sign, S(blk))
            print(f"    {key:3s} {blk}: {c[0]:8.1f} at s*={c[1]:+d}   /c+0.00 {c[0]/c0[0]:.3f}")
print("\n== re-centred: block at s_c against c+0.00 at s = 0 (held reference)")
for blk, sc in (("c-0.02", -1), ("c-0.02", -2), ("c+0.02", 1), ("c+0.02", 2)):
    for key in ("imp", "exp", "e2"):
        print(f"  {blk} s={sc:+d} {key}: {res[(blk, sc)][key]:8.1f} / {res[('c+0.00', 0)][key]:8.1f} = {res[(blk, sc)][key]/res[('c+0.00', 0)][key]:.3f}")
