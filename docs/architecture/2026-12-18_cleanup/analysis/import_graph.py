"""Static import graph of a qOFO checkout: which tracked modules are reachable from given entry scripts.

Usage: python import_graph.py <repo_root> <entries.txt> <out.json> [extra_root ...]
Extra roots (e.g. the K3 worktree) contribute modules that main lacks; their names win only if main lacks them.
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path


def tracked_py(root):
    out = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), "ls-files", "*.py"],
                         capture_output=True, text=True, check=True).stdout.split()
    return [p for p in out if p.endswith(".py")]


def modname(rel):
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def main():
    root = Path(sys.argv[1])
    entries = [l.strip() for l in Path(sys.argv[2]).read_text().splitlines() if l.strip() and not l.startswith("#")]
    out = Path(sys.argv[3])
    extra = [Path(p) for p in sys.argv[4:]]

    files = {}  # module -> (root, rel)
    for r in extra + [root]:          # main last, so main wins
        for rel in tracked_py(r):
            files[modname(rel)] = (r, rel)
    mods = set(files)

    str_mod = re.compile(r"['\"]((?:experiments|analysis|tuning|controller|core|sensitivity|optimisation|network|pf|"
                         r"sbx_v|sbx_h|export|configs|visualisation)(?:\.[A-Za-z_][A-Za-z0-9_]*)+)['\"]")
    edges = {}
    for m, (r, rel) in files.items():
        src = (r / rel).read_text(encoding="utf-8", errors="replace")
        deps = set()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            edges[m] = sorted(deps)
            continue
        pkg = m.split(".") if rel.endswith("__init__.py") else m.split(".")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    deps.add(a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg[: len(pkg) - node.level + 1] if node.level > 1 else pkg
                    basemod = ".".join(base + ([node.module] if node.module else []))
                else:
                    basemod = node.module or ""
                deps.add(basemod)
                for a in node.names:
                    deps.add(f"{basemod}.{a.name}")
        # module names in strings: importlib, subprocess "-m", runpy
        for s in str_mod.findall(src):
            deps.add(s)
        res = set()
        for d in deps:
            parts = d.split(".")
            # resolve to the longest existing module prefix, and every package on the way
            for k in range(len(parts), 0, -1):
                cand = ".".join(parts[:k])
                if cand in mods:
                    res.add(cand)
                    for j in range(1, k):
                        p = ".".join(parts[:j])
                        if p in mods:
                            res.add(p)
                    break
        res.discard(m)
        edges[m] = sorted(res)

    reach, stack, missing = set(), [], []
    for e in entries:
        mm = modname(e) if e.endswith(".py") else e
        if mm in mods:
            stack.append(mm)
        else:
            missing.append(e)
    while stack:
        m = stack.pop()
        if m in reach:
            continue
        reach.add(m)
        stack.extend(edges.get(m, []))

    lines = {m: sum(1 for _ in open(files[m][0] / files[m][1], encoding="utf-8", errors="replace")) for m in mods}
    origin = {m: ("main" if files[m][0] == root else str(files[m][0])) for m in mods}
    json.dump({"reach": sorted(reach), "missing_entries": missing, "edges": edges, "lines": lines,
               "origin": origin, "rel": {m: files[m][1] for m in mods}}, out.open("w"), indent=1)
    print(f"modules {len(mods)}, reachable {len(reach)} ({sum(lines[m] for m in reach)} lines of "
          f"{sum(lines.values())}); missing entries: {missing}")


if __name__ == "__main__":
    main()
