"""
pf/resync_structure_20261127.py
===============================
One-off structural update of a PowerFactory copy of IEEE39_qOFO from the
September network (snapshots of 2026-09) to the north+reserved study network
with merit-order unit commitment (runner snapshots of 2026-11-27).

What changed in the static-generator inventory (checked offline with
``pf.naming.build_name_map`` on both snapshots):

* TSO parks: ``WP_TSO_s0_b18`` stays; ``WP_TSO_s1_b21``, ``WP_TSO_s2_b24`` and
  ``WP_TSO_s3_b5`` are not built in the north layout; ``WP_TSO_s1_b25`` (the
  1500 MW park at IEEE bus 26) is new and is created by ``pf_sync``.
* The 40 DSO parks keep DSO, bus, role, rating and type, but their sgen index
  drops by exactly 2, so every ``DER_*``/``WPC_*`` name changes.

``pf_sync`` would create 40 new parks without dynamic models and delete the
old ones as rename orphans.  This script instead renames each old park, its
station controller ``CTRL_<park>`` and its WECC composite ``WECC_<park>`` to
the new name (two passes via a temporary suffix, so no name collides), which
keeps the validated September dynamic models.  The three removed TSO parks,
their controllers and composites are set out of service, not deleted.

Changes are recorded in the ``full`` variation, as in ``pf_sync --phase full``.

Usage::

    python -m pf.resync_structure_20261127 --project "qOFO\\IEEE39_qOFO_resync_20261127" [--dry-run]

Author: Manuel Schwenke / Claude Code (2026-11-27)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pf.naming import build_name_map  # noqa: E402
from pf.pf_sync import FULL_MODEL_VARIATION, WIND_REPLACE_VARIATION  # noqa: E402
from pf.session import (  # noqa: E402
    connect, deactivate_variations_except, ensure_variation, set_variation_active,
)

OLD_SNAPSHOT = "export/snapshots/full_t0_20160105-0800_dso3x2.json"
NEW_SNAPSHOT = "export/snapshots_2026-11-27/full_W1_20160105-0800_runner.json"
TMP = "_tmpR"


def _sgen_names(path: str) -> Dict[int, str]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return {i: n for (t, i), n in build_name_map(doc).items() if t == "sgen"}, doc


def plan() -> Tuple[List[Tuple[str, str]], List[str]]:
    """(renames old->new for the DSO parks, TSO parks to take out of service)."""
    so, dold = _sgen_names(OLD_SNAPSHOT)
    sn, dnew = _sgen_names(NEW_SNAPSHOT)
    renames: List[Tuple[str, str]] = []
    for i_new, n_new in sorted(sn.items()):
        if n_new.startswith("WP_TSO"):
            continue
        i_old = i_new + 2
        n_old = so[i_old]
        r_old = dold["model"]["sgen"][str(i_old)]
        r_new = dnew["model"]["sgen"][str(i_new)]
        same = (n_old.split("_s")[0] == n_new.split("_s")[0]
                and int(r_old["bus"]) == int(r_new["bus"])
                and abs(float(r_old["sn_mva"]) - float(r_new["sn_mva"])) < 1e-9)
        if not same:
            raise RuntimeError(f"no clean match for {n_new}: old {n_old}")
        renames.append((n_old, n_new))
    tso_new = {n for n in sn.values() if n.startswith("WP_TSO")}
    tso_off = sorted(n for n in so.values() if n.startswith("WP_TSO") and n not in tso_new)
    return renames, tso_off


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--study-case", default="02_RMS_CoSim")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    renames, tso_off = plan()
    print(f"planned: {len(renames)} DSO park renames, TSO parks out of service: {tso_off}")

    app = connect(args.project, study_case=args.study_case)
    if not args.dry_run:
        deactivate_variations_except(app, keep=None)
        ensure_variation(app, WIND_REPLACE_VARIATION)
        set_variation_active(app, WIND_REPLACE_VARIATION, True)
        ensure_variation(app, FULL_MODEL_VARIATION)
        set_variation_active(app, FULL_MODEL_VARIATION, True)
    netdat = app.GetProjectFolder("netdat")
    if not args.dry_run:
        # The DSO grids hold the parks; they must be calculation-relevant.
        for g in netdat.GetContents("*.ElmNet"):
            if g.loc_name.startswith("DSO_") and not g.IsCalcRelevant():
                g.Activate()

    def index(cls: str) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for o in netdat.GetContents(f"*.{cls}", True):
            if o.loc_name in out:
                raise RuntimeError(f"duplicate {cls} name {o.loc_name!r}")
            out[o.loc_name] = o
        return out

    gens, ctrls, comps = index("ElmGenstat"), index("ElmStactrl"), index("ElmComp")
    n_changes = 0

    # Pass 1: old -> old+TMP, pass 2: old+TMP -> new (no transient collision).
    for stage in (1, 2):
        for n_old, n_new in renames:
            for table, prefix in ((gens, ""), (ctrls, "CTRL_"), (comps, "WECC_")):
                src = prefix + n_old + (TMP if stage == 2 else "")
                dst = prefix + (n_old + TMP if stage == 1 else n_new)
                obj = table.get(src)
                if obj is None:
                    if stage == 1 and prefix == "":
                        raise RuntimeError(f"park {src!r} not found in PF")
                    if stage == 1:
                        print(f"  note: {src} not present")
                    continue
                if args.dry_run:
                    if stage == 1:
                        print(f"  rename {src} -> {prefix + n_new}")
                    continue
                obj.loc_name = dst
                if obj.loc_name != dst:
                    raise RuntimeError(f"PF decorated the name {dst!r} -> {obj.loc_name!r}")
                table[dst] = table.pop(src)
                n_changes += 1

    for n in tso_off:
        for table, prefix in ((gens, ""), (ctrls, "CTRL_"), (comps, "WECC_")):
            obj = table.get(prefix + n)
            if obj is None:
                print(f"  note: {prefix + n} not present")
                continue
            print(f"  outserv {prefix + n} (was {obj.GetAttribute('outserv')})")
            if not args.dry_run:
                obj.SetAttribute("outserv", 1)
                n_changes += 1
                if prefix == "WECC_":
                    for dsl in obj.GetContents("*.ElmDsl", True):
                        dsl.SetAttribute("outserv", 1)
                        n_changes += 1

    print(f"{'(dry run) ' if args.dry_run else ''}changes applied: {n_changes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
