"""Smoke test of the adopted set (2026-11-20): R2 (E2) for a few minutes, one variant.
With a reference log, reports the largest coupler-flow difference to it (regression).
    python -X utf8 docs/daily_log/11_2026/2026-11-20_adopt_smoke.py <variant> <minutes> <ref_log.pkl or -> [key=value ...]
Values are parsed as float when possible (e.g. dso_cair_mode=joint_box sts_iface_droop_mvar_per_pu=2000).
"""
import dataclasses, os, pickle, sys, time
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.getcwd())
from experiments.ch_11_case2_multisystem import variants as v
from experiments.ch_11_case2_multisystem.ref import scenarios as sc
import experiments.runners.multi_tso_dso as _mt


def _val(s):
    try:
        return float(s)
    except ValueError:
        return s


variant, minutes, ref_log = sys.argv[1], int(sys.argv[2]), sys.argv[3]
over = {k: _val(x) for k, x in (a.split("=", 1) for a in sys.argv[4:])}
cfg = v.resolved(variant, 360, sc.events("E2"), 20261027)   # full horizon (UC, profiles); stopped early
cfg = dataclasses.replace(cfg, verbose=0, result_dir=os.path.join(os.environ.get("TEMP", "."), f"smoke_{variant}"), **over)
if sc.start_time("E2") is not None:
    cfg = dataclasses.replace(cfg, start_time=sc.start_time("E2"))
state = {}
t0 = time.time()
n_steps = int(minutes * 3)


def _hook(step, lg):
    if step >= n_steps:
        state["log"] = list(lg)
        raise _mt.EarlyStop("smoke done")


_mt.STEP_HOOK = _hook
try:
    _mt.run_multi_tso_dso(cfg, pre_loop_hook=lambda st: (state.update(st), False)[1])
except _mt.EarlyStop:
    pass
log = state["log"]
print(f"{variant} {over}: {len(log)} records in {time.time() - t0:.0f} s")
dsos = state.get("dso_controllers", {})
print("  mixed-sign calls:", {d: getattr(c, "_cair_common_mixed_count", 0) for d, c in dsos.items()},
      "| joint fallbacks:", {d: getattr(c, "_joint_cair_fallbacks", 0) for d, c in dsos.items()})
r = log[-1]
keys = sorted(r.dso_trafo_q_actual_mvar)
print("  droop-effective sum setpoint per STS:", {k: round(x, 1) for k, x in r.dso_q_set_eff_mvar.items()})
for k in keys[6:9]:
    print(f"  {k}: set {r.dso_trafo_q_set_mvar[k]:7.1f} actual {r.dso_trafo_q_actual_mvar[k]:7.1f} "
          f"declared [{r.dso_trafo_q_cap_min_mvar[k]:7.1f}, {r.dso_trafo_q_cap_max_mvar[k]:7.1f}]")
if ref_log != "-":
    ref = pickle.load(open(ref_log, "rb"))
    dq = max(abs(a.dso_trafo_q_actual_mvar[k] - b.dso_trafo_q_actual_mvar[k]) for a, b in zip(log, ref) for k in keys)
    print(f"  max |dQ coupler| vs reference log over {len(log)} records: {dq:.3e} Mvar")
# C+I / zonotope runs: facets and C+I parameters at the end, TSO facet rows, solve status counts.
if getattr(r, "dso_cair_facets", None):
    for s, f in sorted(r.dso_cair_facets.items()):
        ci = f.get("ci")
        txt = (f"common [{ci['c_lo']:.1f}, {ci['c_hi']:.1f}] Mvar along g {ci['g']}, individual "
               f"lo {ci['d_lo']} hi {ci['d_hi']}") if ci else ""
        print(f"  {s}: {len(f['normals'])} facets {txt}")
    print("  TSO facet rows:", [getattr(c, "_last_cair_facet_rows", None) for c in state.get("tso_controllers", {}).values()],
          "| status counts:", {d: getattr(c, "_joint_cair_status_counts", {}) for d, c in dsos.items()})
