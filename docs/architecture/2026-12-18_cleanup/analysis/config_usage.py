"""Which MultiTSOConfig fields do the November runs ever move away from the main defaults?

Usage: python config_usage.py <repo_root> <configs.txt> <out.json>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from configs.config import MultiTSOConfig  # noqa: E402
from experiments.thesis_runs import sanitise  # noqa: E402

default = sanitise(MultiTSOConfig())
paths = [p.strip() for p in Path(sys.argv[2]).read_text().splitlines() if p.strip()]


def winpath(p):
    for pre, drv in (("/z/", "Z:/"), ("/f/", "F:/")):
        if p.startswith(pre):
            return drv + p[len(pre):]
    return p


def key(v):
    return json.dumps(v, sort_keys=True)[:200]


used = defaultdict(lambda: defaultdict(list))
n_ok, skipped = 0, 0
extra_fields = defaultdict(int)
for p in paths:
    try:
        c = json.load(open(winpath(p), encoding="utf-8"))
    except Exception:
        skipped += 1
        continue
    if not isinstance(c, dict) or "tso_period_s" not in c:
        skipped += 1
        continue
    n_ok += 1
    for k, v in c.items():
        if k not in default:
            extra_fields[k] += 1
            continue
        used[k][key(v)].append(p)

report = {"n_configs": n_ok, "skipped": skipped, "fields_not_in_main": dict(extra_fields), "fields": {}}
for k, dv in default.items():
    vals = used.get(k, {})
    nondef = {vk: len(ps) for vk, ps in vals.items() if vk != key(dv)}
    report["fields"][k] = {"default": key(dv), "n_runs": sum(len(ps) for ps in vals.values()),
                           "non_default": nondef}
json.dump(report, open(sys.argv[3], "w"), indent=1)
never = [k for k, r in report["fields"].items() if not r["non_default"]]
print(f"configs read {n_ok}, skipped {skipped}; fields in main {len(default)}; never changed {len(never)}; "
      f"fields only in older runs {len(extra_fields)}")
