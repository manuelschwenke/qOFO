"""Gate G1 summary: every limiter-OFF piece against its record run (gate_compare.py).

    python gate_g1.py [ref] [mc]
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
Z = Path(r"Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem")
NEW = HERE.parent / "results" / "ch_11_case2_multisystem" / "ref"
G = HERE / "gates"


def one(pattern):
    hits = sorted(Path(pattern).parent.glob(Path(pattern).name))
    return hits[-1] if hits else None


REF = [
    ("*_g1off_E2_60_plain", "L2", Z / "ref" / "0001_2026-11-10_155856_run_ref_v5rb_E2"),
    ("*_g1off_E2_60_plain", "S1", Z / "ref" / "0001_2026-11-10_155856_run_ref_v5rb_E2"),
    ("*_g1off_E2_60_plain", "O2", Z / "ref" / "0001_2026-11-10_155856_run_ref_v5rb_E2"),
    ("*_g1off_E2_60_S2", "S2", one(str(Z / "ref" / "0030_*_adopt_ci"))),
    ("*_g1off_E2_60_O3", "O3", one(str(Z / "ref" / "_civ_20261121" / "0003_*"))),
    ("*_g1off_E2_60_M", "M", one(str(Z / "ref" / "_cen_dip_20261122" / "0005_*"))),
    ("*_g1off_TERT_K3_60_O2", "O2", one(str(Z / "ref" / "_tert" / "0006_*"))),
]
MCREC = {"L2": "0014_2026-11-21_102532_run_mc_v5rb_adopt_civ_o3", "S1": "0014_2026-11-21_102532_run_mc_v5rb_adopt_civ_o3",
         "O2": "0014_2026-11-21_102532_run_mc_v5rb_adopt_civ_o3", "M": "0016_2026-11-22_183905_run_mc_v5rb_cen_dip",
         "S2": "0017_2026-11-24_231005_run_mc_v5rb_ifacelog_s2", "O3": "0018_2026-11-24_231113_run_mc_v5rb_ifacelog_o3"}
MCNEW = {"L2": "mc2_plain", "S1": "mc2_plain", "O2": "mc2_plain", "M": "mc2_plain", "S2": "mc2_s2", "O3": "mc2_o3"}
SEEDS = (20261007, 20261008, 20261084)

what = sys.argv[1:] or ["ref", "mc"]
res = []
if "ref" in what:
    for pat, v, rec in REF:
        new = one(str(NEW / pat))
        if new is None or not (new / v / "log.pkl").exists():
            res.append((f"ref {pat} {v}", "not finished"))
            continue
        p = subprocess.run([PY, "-X", "utf8", str(HERE / "gate_compare.py"), "ref", str(new / v), str(rec / v)],
                           capture_output=True, text=True)
        print(p.stdout.strip() or p.stderr.strip()[-800:], flush=True)
        res.append((f"ref {new.name} {v}", "PASS" if p.returncode == 0 else "FAIL"))
if "mc" in what:
    for v, recc in MCREC.items():
        for s in SEEDS:
            new = G / MCNEW[v]
            if not (new / "runs" / f"{s}_{v}.json").exists():
                res.append((f"mc {s} {v}", "not finished"))
                continue
            p = subprocess.run([PY, "-X", "utf8", str(HERE / "gate_compare.py"), "mc", str(new), str(s), v,
                                str(Z / "mc" / recc)], capture_output=True, text=True)
            print(p.stdout.strip() or p.stderr.strip()[-800:], flush=True)
            res.append((f"mc {s} {v}", "PASS" if p.returncode == 0 else "FAIL"))
print("\nG1 SUMMARY")
for k, r in res:
    print(f"  {r:13s} {k}")
