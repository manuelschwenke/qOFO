"""Gate G1 (MC part): run_mc's own variant_task on chosen (seed, variant) pairs,
with the campaign's --config-set passed the way run_mc.main passes it (env), so
the per-run code is exactly the campaign's.  run_mc --also-seeds accepts only
seeds among the first screened ones, so 20261084 cannot be reached with --n 2.

    python gate_mc.py OUT PRESCREEN_SRC JOBS SEEDS VARIANTS KEY=VAL [KEY=VAL ...]
"""
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    out, src, jobs = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    seeds = [int(s) for s in sys.argv[4].split(",")]
    variants = sys.argv[5].split(",")
    import ast
    cs = {}
    for it in sys.argv[6:]:
        k, v = it.split("=", 1)
        try:
            cs[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            cs[k] = v
    from experiments.ch_11_case2_multisystem.mc import run_mc
    os.environ[run_mc.CONFIG_SET_ENV] = json.dumps(cs)
    os.environ[run_mc.CONFIG_SET_VARIANTS_ENV] = json.dumps(variants)
    d = run_mc._dirs(out)
    for k in ("pre", "runs", "logs", "scratch"):
        d[k].mkdir(parents=True, exist_ok=True)
    for s in seeds:
        shutil.copy2(src / "prescreen" / f"{s}.json", d["pre"] / f"{s}.json")
        assert json.loads((d["pre"] / f"{s}.json").read_text())["valid"], s
    print(f"config-set {cs} for {variants}; seeds {seeds}", flush=True)
    tasks = [(s, v) for v in variants for s in seeds]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(run_mc.variant_task, s, v, str(out), run_mc.HORIZON_MIN): (s, v)
                for s, v in tasks}
        for f in as_completed(futs):
            r = f.result()
            print(f"  {futs[f]} {r.get('outcome')} {r.get('wall_s', 0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
