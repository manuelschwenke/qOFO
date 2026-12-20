"""Per-variant config usage: parse every <run>/<variant>/config_repr.txt (repr of MultiTSOConfig) with ast and
compare each top-level field with the default's repr. Usage: python config_usage_variants.py <repo> <list> <out.json>"""
import ast, json, sys, collections
sys.path.insert(0, sys.argv[1])
from configs.config import MultiTSOConfig

def fields_of(text):
    node = ast.parse(text.strip(), mode="eval").body
    if not isinstance(node, ast.Call):
        raise ValueError("not a call")
    return {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}

default = fields_of(repr(MultiTSOConfig()))
values = collections.defaultdict(collections.Counter)
n_ok, bad = 0, []
for p in open(sys.argv[2], encoding="utf-8").read().split("\n"):
    if not p.strip():
        continue
    try:
        f = fields_of(open(p, encoding="utf-8", errors="replace").read())
    except Exception as e:
        bad.append(p); continue
    n_ok += 1
    for k, v in f.items():
        values[k][v] += 1
out = {"n_configs": n_ok, "n_unparsable": len(bad), "unparsable_sample": bad[:5], "fields": {}}
for k, d in default.items():
    seen = values.get(k, {})
    nondef = {v: c for v, c in seen.items() if v != d}
    out["fields"][k] = {"default": d, "n_nondefault": sum(nondef.values()), "nondefault_values": dict(list(nondef.items())[:6])}
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(n_ok, "configs parsed,", len(bad), "unparsable")
