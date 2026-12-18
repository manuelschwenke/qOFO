"""
pf/relax_governors_20261127.py
==============================
Make the RMS governor limits admit the QSS operating points (PF resync,
2026-11-27, author decision D1: "Relax limits in PF").

Two discrepancies were found by the flat runs of the resync
(``docs/daily_log/11_2026/2026-11-27_pf_resync.md``):

* the QSS plant shares the slack imbalance over the machines by rating
  (distributed slack) without turbine limits; with merit-order dispatch at
  P_n = 0.85 S_n this loads them up to 1.47 % above P_n (W1-W6), while every
  IEEEG1/G3 governor limits at ``Pmax = 1.0`` pu of P_n;
* the network equivalent G1 exports in W6 (load flow -457 MW), but its
  governor ``GOV 01`` has ``Pmin = 0``.

This script sets ``Pmax = 1.03`` on every ``gov_IEEEG*`` block and
``Pmin = -1.0`` on ``GOV 01``.  With these values every window's flat run
holds to <= 1e-8 pu (attribution tests of 2026-11-27).  The prior values are
written to a restore file.

Usage::

    python -m pf.relax_governors_20261127 --project "qOFO\\IEEE39_qOFO_resync_20261127"
    python -m pf.relax_governors_20261127 --project ... --restore <file.json>

Author: Manuel Schwenke / Claude Code (2026-11-27)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pf.session import connect, get_all  # noqa: E402

PMAX_PU = 1.03
EQUIVALENT_GOV = "GOV 01"
EQUIVALENT_PMIN_PU = -1.0
RESTORE_DIR = Path(__file__).resolve().parents[1] / "results" / "pf_governor_restore"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--study-case", default="02_RMS_CoSim")
    ap.add_argument("--restore", type=Path, default=None)
    args = ap.parse_args(argv)

    app = connect(args.project, study_case=args.study_case)
    govs = {d.GetFullName(): d for d in get_all(app, "ElmDsl")
            if getattr(d.GetAttribute("typ_id"), "loc_name", "").startswith("gov_IEEEG")}
    if not govs:
        raise SystemExit("no gov_IEEEG* blocks found")

    if args.restore:
        prior = json.loads(args.restore.read_text(encoding="utf-8"))
        for name, vals in prior.items():
            govs[name].SetAttribute("Pmax", vals["Pmax"])
            govs[name].SetAttribute("Pmin", vals["Pmin"])
        target = prior
    else:
        prior = {n: {"Pmax": float(g.GetAttribute("Pmax")), "Pmin": float(g.GetAttribute("Pmin")),
                     "loc_name": g.loc_name} for n, g in govs.items()}
        RESTORE_DIR.mkdir(parents=True, exist_ok=True)
        rfile = RESTORE_DIR / f"governors_{datetime.now():%Y%m%d-%H%M%S}.json"
        rfile.write_text(json.dumps(prior, indent=1), encoding="utf-8")
        print(f"prior values -> {rfile}")
        target = {}
        for n, g in govs.items():
            pmin = EQUIVALENT_PMIN_PU if g.loc_name == EQUIVALENT_GOV else prior[n]["Pmin"]
            g.SetAttribute("Pmax", PMAX_PU)
            g.SetAttribute("Pmin", pmin)
            target[n] = {"Pmax": PMAX_PU, "Pmin": pmin, "loc_name": g.loc_name}

    bad = [(n, float(g.GetAttribute("Pmax")), float(g.GetAttribute("Pmin")))
           for n, g in govs.items()
           if abs(float(g.GetAttribute("Pmax")) - target[n]["Pmax"]) > 1e-12
           or abs(float(g.GetAttribute("Pmin")) - target[n]["Pmin"]) > 1e-12]
    for n, g in sorted(govs.items(), key=lambda kv: kv[1].loc_name):
        print(f"  {g.loc_name}: Pmax={float(g.GetAttribute('Pmax'))} Pmin={float(g.GetAttribute('Pmin'))}")
    print("verified" if not bad else f"MISMATCH: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
