"""Gate for the C+I CAIR (2026-11-20): OFO+ (O3) with dso_cair_mode=common_individual against the joint box,
both with the interface droop, same commit, on R2 and R3.  Prints every criterion and PASS or FAIL.

    python -X utf8 docs/daily_log/11_2026/2026-11-20_ci_gate.py <R2 C+I run> <R2 joint run> <R3 C+I run> <R3 joint run>

Each run dir is a run_ref folder with metrics.json and O3/log.pkl.  Criteria (all must hold, R2 and R3):
  G1  the C+I declaration is present at >= 98 % of TS dispatches x STS (a failed C+I solve falls back to the
      joint box, which is safe; the laptop R2 run had 1 fallback in 484);
  G2  the dispatched OFO+ setpoints (shunt feed-forward removed) keep the declared C+I facets:
      95th percentile of the violation <= 1 Mvar and maximum <= 5 Mvar;
  G3  interface tracking per STS (median |summed error| at the last STS step before each dispatch, against
      the droop-effective summed setpoint): C+I <= joint box + 1.5 Mvar for every STS;
  G4  TS voltage error (e_v RMS over areas): C+I <= joint box + 0.05 mpu.
"""
import json, os, pickle, sys, warnings
sys.path.insert(0, os.getcwd())   # run from the checkout root: the logs unpickle qOFO classes
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")

STS = ("DSO_1", "DSO_2", "DSO_3", "DSO_4")


def load(d):
    d = Path(d)
    return pickle.load(open(d / "O3" / "log.pkl", "rb")), json.loads((d / "metrics.json").read_text())["O3"]


def keys(log, s):
    return sorted((k for k in log[0].dso_trafo_q_set_mvar if k.startswith(s + "|")), key=lambda k: int(k.split("_")[-1]))


def tracking(log):
    out = {}
    for s in STS:
        ks = keys(log, s)
        e = []
        for r in log:
            if (r.step + 1) % 9 != 0:
                continue
            target = r.dso_q_set_eff_mvar.get(s) if getattr(r, "dso_q_set_eff_mvar", None) else None
            if target is None:
                target = sum(r.dso_trafo_q_set_mvar[k] for k in ks)
            e.append(sum(r.dso_trafo_q_actual_mvar[k] for k in ks) - target)
        out[s] = float(np.median(np.abs(e)))
    return out


def facets(log):
    viol, missing, n = [], 0, 0
    for r in log:
        if not r.tso_active:
            continue
        for s in STS:
            n += 1
            f = (r.dso_cair_facets or {}).get(s)
            if not f or "ci" not in f:
                missing += 1
                continue
            ks = keys(log, s)
            q = np.array([r.dso_trafo_q_set_mvar[k] for k in ks])
            for c in r.shunt_commits or []:
                if c["dso_id"] == s:
                    q = q - np.asarray(c["delta_q_mvar"], dtype=float)
            N, lo, hi = (np.array(f[x]) for x in ("normals", "lo_abs", "hi_abs"))
            viol.append(max(0.0, float(np.max(N @ q - hi)), float(np.max(lo - N @ q))))
    return n, missing, np.array(viol) if viol else np.zeros(1)


ok_all = True
for name, a, b in (("R2", sys.argv[1], sys.argv[2]), ("R3", sys.argv[3], sys.argv[4])):
    (lc, mc), (lj, mj) = load(a), load(b)
    print(f"===== {name}: C+I {Path(a).name}  |  joint {Path(b).name}")
    n, miss, v = facets(lc)
    g1 = miss <= 0.02 * n
    g2 = float(np.percentile(v, 95)) <= 1.0 and float(v.max()) <= 5.0
    print(f"G1 C+I declared at {n - miss}/{n} dispatches x STS (fallbacks {miss}) -> {'ok' if g1 else 'FAIL'}")
    print(f"G2 facet violation [Mvar]: median {np.median(v):.3f}, 95 % {np.percentile(v, 95):.3f}, max {v.max():.3f}"
          f" -> {'ok' if g2 else 'FAIL'}")
    tc, tj = tracking(lc), tracking(lj)
    g3 = all(tc[s] <= tj[s] + 1.5 for s in STS)
    print("G3 median |summed error| [Mvar], C+I / joint: "
          + ", ".join(f"{s} {tc[s]:.1f} / {tj[s]:.1f}" for s in STS) + f" -> {'ok' if g3 else 'FAIL'}")
    ec, ej = mc["e_v_rms_areas"] * 1e3, mj["e_v_rms_areas"] * 1e3
    g4 = ec <= ej + 0.05
    print(f"G4 e_v RMS over areas [mpu], C+I / joint: {ec:.3f} / {ej:.3f} -> {'ok' if g4 else 'FAIL'}")
    ok_all &= g1 and g2 and g3 and g4
print("\nGATE:", "PASS -> run the MC with dso_cair_mode=common_individual" if ok_all
      else "FAIL -> run the MC with dso_cair_mode=joint_box")
