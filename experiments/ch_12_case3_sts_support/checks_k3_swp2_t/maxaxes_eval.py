"""Individual capability (E2) with free taps for all variants: captured taps (0020) vs +/-1 step vs full range.

usage: python maxaxes_eval.py <run span1> <run full> <out csv>
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

R = Path("F:/qOFO_k3/results/ch_12_case3_sts_support")
r20 = R / "0020_2026-11-13_161830_k3_swp2_k3_swp2_bshift_frontier/cap_frontier"
span1, full, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


def load(run):
    d = defaultdict(dict)
    f = run / "swp2_maxaxes.csv"
    if not f.exists():
        return d
    for r in csv.DictReader(open(f, encoding="utf-8")):
        if r["kind"] not in ("E1", "E2"):
            continue
        k = (r["kind"], r["transformer"] or "-", int(r["sign"]))
        d[(r["variant"], r["window"])][k] = (None if r["value"] == "" else float(r["value"]),
                                              None if r["value_int"] == "" else float(r["value_int"]))
    return d


A1, AF = load(span1), load(full)
rows = []
for (v, w) in sorted(set(A1) | set(AF)):
    f0 = r20 / f"{v}__{w}__c+0.00__held.json"
    base = {}
    if f0.exists():
        dd = json.loads(f0.read_text("utf-8"))
        for r in dd["rows"]:
            if r["kind"] in ("E1", "E2"):
                base[(r["kind"], str(r["transformer"]) if r["transformer"] else "-", int(r["sign"]))] = r["value"]
    for k in sorted(set(A1.get((v, w), {})) | set(AF.get((v, w), {}))):
        a1, af = A1.get((v, w), {}).get(k, (None, None)), AF.get((v, w), {}).get(k, (None, None))
        rows.append(dict(variant=v, window=w, kind=k[0], transformer=k[1], sign=k[2], captured=base.get(k),
                         span1=a1[0], span1_int=a1[1], full=af[0], full_int=af[1]))
with open(out, "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
# summary: E2 range per transformer (import - export) and the smallest individual range per variant
summ = defaultdict(dict)
for r in rows:
    if r["kind"] != "E2":
        continue
    key = (r["variant"], r["window"], r["transformer"])
    for col in ("captured", "span1", "full"):
        if r[col] is not None:
            summ[key].setdefault(col, {})[r["sign"]] = r[col]


def rng(dct):
    return (dct.get(1, 0.0) - dct.get(-1, 0.0)) if dct else None


print(f"{'variant':15s} {'win':3s}  smallest individual range E2(+) - E2(-) over the transformers [Mvar]: captured | +/-1 | full")
var = sorted({(k[0], k[1]) for k in summ})
for v, w in var:
    ts = [k for k in summ if k[0] == v and k[1] == w]
    vals = {c: [rng(summ[k].get(c)) for k in ts if summ[k].get(c)] for c in ("captured", "span1", "full")}
    m = {c: (min(x) if x else None) for c, x in vals.items()}
    worst_t = min(ts, key=lambda k: rng(summ[k].get("captured")) if summ[k].get("captured") else 1e9)[2]
    f = lambda x: "  n/a" if x is None else f"{x:6.1f}"
    print(f"{v:15s} {w:3s}  {f(m['captured'])} | {f(m['span1'])} | {f(m['full'])}   (weakest at captured taps: T{worst_t})")
print(f"wrote {out} ({len(rows)} rows)")
