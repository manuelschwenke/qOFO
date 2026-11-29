"""Pre-flight for the plant OEL rerun (handover 2026-11-28): build every worker's
configuration exactly as run_ref / run_mc / k3_tert_queue do and assert that the
plant limiter is on (plant_gen_oel) and that the plant solves enforce Q limits
(enforce_q_lims_plant; without it the limiter writes limits nobody enforces).

    python _oel_rerun/oel_preflight.py            # production flag sets (expects ON)
    python _oel_rerun/oel_preflight.py --off      # gate G1 flag sets (expects OFF)

Exit code 1 on any mismatch.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.ch_11_case2_multisystem import variants as v  # noqa: E402
from experiments.ch_11_case2_multisystem.ref import scenarios as sc  # noqa: E402
from experiments.ch_11_case2_multisystem.mc import run_mc  # noqa: E402

DROOP = {"sts_iface_droop_mvar_per_pu": 2000.0, "sts_iface_droop_scale": "rating",
         "sts_iface_droop_deadband_pu": 0.01, "tso_pcc_rebase": "droop"}
CI = {"dso_cair_mode": "common_individual", **DROOP}
CIV = {**CI, "dso_cair_voltage_rows": True}

off = "--off" in sys.argv
LIM = {"plant_gen_oel": not off}
FLAGS = {"L2": {}, "S1": {}, "O2": {}, "S2": CI, "O3": CIV, "M": {}}

bad = []


def check(where: str, cfg, expect_extra: dict) -> None:
    got = {"plant_gen_oel": cfg.plant_gen_oel, "enforce_q_lims_plant": cfg.enforce_q_lims_plant}
    for k, val in expect_extra.items():
        if getattr(cfg, k) != val:
            bad.append(f"{where}: {k}={getattr(cfg, k)!r}, expected {val!r}")
    ok = (cfg.plant_gen_oel is (not off)) and cfg.enforce_q_lims_plant is True
    print(f"  {'ok ' if ok else 'BAD'} {where}: {got}")
    if not ok:
        bad.append(f"{where}: {got}")


# 1) run_ref path (_run_variant): resolved -> result_dir -> --config-set
for scen, minutes in (("E2", 360), ("P2R_B03B15_L_Q4M", 360), ("TERT_K3", 360), ("TERT_U1", 360)):
    for name, fl in FLAGS.items():
        cs = {**fl, **LIM}
        if scen.startswith("TERT"):
            cs = {"tso_g_res_sg": 300.0, **cs}
        cfg = v.resolved(name, minutes, sc.events(scen), 20261027)
        cfg = dataclasses.replace(cfg, result_dir="x", verbose=1)
        cfg = dataclasses.replace(cfg, **cs)
        check(f"run_ref {scen} {name}", cfg, fl)
    # without any --config-set: what the merged defaults give
    cfg = v.resolved("O2", minutes, sc.events(scen), 20261027)
    print(f"  (default without flag, {scen} O2: plant_gen_oel={cfg.plant_gen_oel})")

# 2) run_mc path (_config with the env main() sets), per call of the plan
calls = ([("L2,O2", {}), ("S2", CI), ("O3", CIV), ("S1", {}), ("M", {})])
for vs, fl in calls:
    names = vs.split(",")
    os.environ[run_mc.CONFIG_SET_ENV] = json.dumps({**fl, **LIM})
    os.environ[run_mc.CONFIG_SET_VARIANTS_ENV] = json.dumps(names)
    for name in names:
        cfg = run_mc._config(name, _dt.datetime(2016, 3, 1, 12, 0), [], Path("x"), 180,
                             noise_seed=20261007)
        check(f"run_mc {name}", cfg, fl)
    # the prescreen path is not touched by --config-set: report what it would use
    os.environ.pop(run_mc.CONFIG_SET_ENV)
    os.environ.pop(run_mc.CONFIG_SET_VARIANTS_ENV)
pre = run_mc.resolved("L2", 180)
print(f"  (MC prescreen config, never --config-set: plant_gen_oel={pre.plant_gen_oel}; "
      f"prescreens are copied, not recomputed)")

if bad:
    print("PREFLIGHT FAILED")
    for b in bad:
        print("   ", b)
    sys.exit(1)
print(f"PREFLIGHT OK: plant_gen_oel={'False' if off else 'True'} and enforce_q_lims_plant=True "
      f"in every worker configuration")
